import os
import sys
import argparse
from sklearn.neighbors import radius_neighbors_graph
import scipy
import gc
import time
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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
        all_prd = []
        for sp in ['151507', '151508', '151509', '151510']:
            sc_adata = sc.read_h5ad("../../../Data/DLPFC/pped/sc_ad.h5ad")
            gene_names = sc_adata.obs['cluster_label'].cat.categories
            st_adata = sc.read_h5ad(f"../../../Data/DLPFC/pped/{sp}.h5ad")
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
            parser.add_argument('--rp', type=int, default=0.05, help='retain_percent.')  # 0.05
            device = 'cuda:0'
            params = parser.parse_args()
            params.device = device
            parse = argparse.ArgumentParser()

            savepath = f'../temp_file/{trial}/'
            params.savepath = savepath
            if not os.path.exists(savepath):
                os.makedirs(savepath, exist_ok=True)

            sc_adata.X = sc_adata.X.toarray()
            st_adata.X = st_adata.X.toarray()
            coo = st_adata.obsm['spatial']
            radius = 150
            graph = radius_neighbors_graph(coo, radius, mode='connectivity', include_self=True)
            graph_dict = {}
            for i in range(graph.shape[0]):
                start = graph.indptr[i]
                end = graph.indptr[i + 1]
                neighbors = graph.indices[start:end].tolist()
                graph_dict[i] = neighbors

            nodesize = st_adata.X.shape[0]
            for i in range(nodesize):
                if i not in graph_dict:
                    graph_dict[i] = []

            rows, cols = [], []
            for node, neighbors in graph_dict.items():
                for neighbor in neighbors:
                    rows.append(node)
                    cols.append(neighbor)

            row = torch.from_numpy(np.array(rows, dtype=np.int64)).to(torch.long)
            col = torch.from_numpy(np.array(cols, dtype=np.int64)).to(torch.long)
            edge_index = torch.stack([row, col], dim=0)

            G = nx.from_dict_of_lists(graph_dict)
            adj_m1 = nx.adjacency_matrix(G)
            adj_m1 = adj_m1 - scipy.sparse.diags(adj_m1.diagonal())
            adj_m1.eliminate_zeros()
            adj_label_m1 = adj_m1 + scipy.sparse.eye(adj_m1.shape[0])
            adj_label_m1 = torch.FloatTensor(adj_label_m1.toarray())

            num_nonzero = adj_m1.nnz
            total_num = adj_m1.shape[0] * adj_m1.shape[0]
            norm_m1 = total_num / float((total_num - num_nonzero) * 2)

            graph_dict = {
                "edge_index": edge_index,
                "adj_label": adj_label_m1,
                "norm_value": norm_m1
            }

            fix_seed(params.seed)

            train_sc(feat_sc=sc_adata.X, nfeat=sc_adata.X.shape[1], params=params)
            sc_x = np.load(params.savepath + "sc_X.npy")
            train_st(st_data=st_adata.X, sc_data=sc_x, graph_dict=graph_dict, params=params)

            map_probs = np.load(params.savepath + "Map.npy")
            st_adata.obsm['map_matrix'] = map_probs.T
            project_cell_to_spot(st_adata, sc_adata, retain_percent=params.rp)
            prd = st_adata.obs[gene_names]
            prd.index = prd.index + f'_{sp}'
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
