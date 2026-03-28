import os
import sys
import argparse

import numpy as np
from sklearn.neighbors import radius_neighbors_graph
from scipy.io import mmread
import anndata
from sklearn.cluster import DBSCAN
import gc
import time
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
if __name__ == '__main__':
    from training import *
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = 'cuda'
    for trial in range(10):
        os.makedirs(f'../res/{trial}', exist_ok=True)
        gc.collect()
        torch.cuda.empty_cache()
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        os.makedirs(f'../res/{trial}', exist_ok=True)
        parser = argparse.ArgumentParser()

        parser.add_argument('--feat_hidden1', type=int, default=256, help='Dim of DNN hidden 1-layer.')
        parser.add_argument('--feat_hidden2', type=int, default=64, help='Dim of DNN hidden 2-layer.')
        parser.add_argument('--seed', type=int, default=42, help='seed.')
        parser.add_argument('--epochs_sc', type=int, default=1000, help='epochs.')
        parser.add_argument('--epochs_st', type=int, default=1000, help='epochs.')
        parser.add_argument('--epochs_adv', type=int, default=500, help='epochs.')
        parser.add_argument('--epochs_map', type=int, default=300, help='epochs.')

        parser.add_argument('--w_re1', type=int, default=10, help='Reconstruct weight 1.')
        parser.add_argument('--w_re2', type=int, default=1, help='Reconstruct weight 2.')
        parser.add_argument('--w_gcn', type=int, default=1, help='gcn weight.')
        parser.add_argument('--w_kld', type=int, default=0.01, help='kld weight.')
        parser.add_argument('--w_adv1', type=int, default=1, help='Discriminator z weight 1.')
        parser.add_argument('--w_adv2', type=int, default=0.01, help='Discriminator z weight 2.')
        parser.add_argument('--w_nce', type=int, default=0.1, help='Regularization weight.')

        parser.add_argument('--rp', type=int, default=0.05, help='retain_percent.')

        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        print('===== Using device: ' + device)
        params = parser.parse_args()
        params.device = device
        parse = argparse.ArgumentParser()
        savepath = f'../temp_file/{trial}/'
        params.savepath = savepath
        if not os.path.exists(savepath):
            os.makedirs(savepath, exist_ok=True)

        sc_counts = pd.read_csv('../../../Data/MERFISH/raw_somatosensory_sc_exp.txt', sep='\t', index_col=0).T
        sc_gene_names = sc_counts.columns
        sc_labels = pd.read_csv('../../../Data/MERFISH/somatosensory_sc_labels.txt', header=None)
        sc_labels.columns = ['cell_type']
        type_names = np.unique(sc_labels['cell_type'].values)
        sc_adata = anndata.AnnData(sc_counts)
        sc_adata.obs = sc_labels
        sc.pp.normalize_total(sc_adata)
        sc.pp.log1p(sc_adata)
        del sc_counts
        st_gene_names = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_gene_names.csv').values.flatten()
        cm_genes, st_g_idx, sc_g_idx = np.intersect1d(st_gene_names, sc_gene_names, return_indices=True)
        sc_adata = sc_adata[:, cm_genes]

        st_coo_df = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_spot_coo.csv', index_col=0)
        eps = 100
        min_samples = 5
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(st_coo_df.values)
        labels = clustering.labels_
        st_coo_df['cluster'] = labels
        st_fea = mmread("../../../Data/MERFISH/simMERFISH_20_counts.mtx").toarray()
        st_fea = st_fea[:, st_g_idx]
        all_prd = []
        for i in range(6):
            st_use_idx = st_coo_df['cluster'] == i
            st_coo_df_i = st_coo_df[st_use_idx]
            st_adata = anndata.AnnData(st_fea[st_use_idx, :])
            st_adata.obs_names = st_coo_df_i.index
            st_adata.var_names = cm_genes
            coo = st_coo_df_i.values
            coo /= np.max(coo)
            st_adata.obsm['spatial'] = coo

            radius = 0.007
            graph = radius_neighbors_graph(coo, radius, mode='connectivity', include_self=True)

            # 将稀疏邻接矩阵转换为邻接表 dict 形式（每个节点 -> 邻居列表）
            graph_dict = {}
            for i in range(graph.shape[0]):
                start = graph.indptr[i]
                end = graph.indptr[i + 1]
                neighbors = graph.indices[start:end].tolist()
                graph_dict[i] = neighbors

            # 确保所有节点都在图中（即使没有邻居）
            nodesize = st_adata.X.shape[0]
            for i in range(nodesize):
                if i not in graph_dict:
                    graph_dict[i] = []

            # Step 1: 构造 edge_index (PyG 图结构标准输入)
            rows, cols = [], []
            for node, neighbors in graph_dict.items():
                for neighbor in neighbors:
                    rows.append(node)
                    cols.append(neighbor)

            row = torch.from_numpy(np.array(rows, dtype=np.int64)).to(torch.long)
            col = torch.from_numpy(np.array(cols, dtype=np.int64)).to(torch.long)
            edge_index = torch.stack([row, col], dim=0)

            # Step 2: 构造 adj_label（包含自环）
            G = nx.from_dict_of_lists(graph_dict)
            adj_m1 = nx.adjacency_matrix(G)  # 邻接矩阵（scipy.sparse.csr_matrix）
            adj_m1 = adj_m1 - sp.diags(adj_m1.diagonal())  # 去除自环
            adj_m1.eliminate_zeros()  # 清理零元素
            adj_label_m1 = adj_m1 + sp.eye(adj_m1.shape[0])  # 再次加上自环
            adj_label_m1 = torch.FloatTensor(adj_label_m1.toarray())  # 转为 PyTorch 张量

            # Step 3: 构造 norm_value（用于损失函数中的归一化）
            num_nonzero = adj_m1.nnz  # 实际边数
            total_num = adj_m1.shape[0] * adj_m1.shape[0]  # 总可能边数
            norm_m1 = total_num / float((total_num - num_nonzero) * 2)  # 平衡稀疏图影响

            # Step 4: 构造最终的 graph_dict
            graph_dict = {
                "edge_index": edge_index,
                "adj_label": adj_label_m1,
                "norm_value": norm_m1
            }

            fix_seed(params.seed)
            train_sc(feat_sc=sc_adata.X, nfeat=sc_adata.X.shape[1], params=params)
            sc_x = np.load(params.savepath + "sc_X.npy")
            torch.cuda.empty_cache()
            train_st(st_data=st_adata.X, sc_data=sc_x, graph_dict=graph_dict, params=params)

            map_probs = np.load(params.savepath + "Map.npy")
            st_adata.obsm['map_matrix'] = map_probs.T
            project_cell_to_spot(st_adata, sc_adata, retain_percent=params.rp)
            prd = st_adata.obs[type_names]
            all_prd.append(prd)
        prd = pd.concat(all_prd, axis=0)
        prd.to_csv(f'../res/{trial}/prd.csv')

        end_time = time.time()
        run_time = round(end_time - start_time)
        gpu_mem = torch.cuda.max_memory_allocated(device) / 1024 / 1024 / 1024
        gpu_mem = round(gpu_mem, 2)

        with open(f'../res/{trial}/run_time.txt', 'w') as f:
            f.write(f"{run_time}\n")
        with open(f'../res/{trial}/gpu_mem.txt', 'w') as f:
            f.write(f"{gpu_mem}\n")
