import os
import sys
# os.environ['R_HOME'] = '/home_nfs/xianjun.ma/miniconda3/envs/rdecov/lib/R'
# os.environ['R_HOME'] = 'C:/Users/19852/anaconda3/envs/st/Lib/R'

script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import numpy as np
import pandas as pd
from STID_package.model_utils import train_gae, train_decov, train_model_single_slice
from STID_package.utils import build_pos_neg_pairs, calculate_T, build_edges_from_T_matrix, set_seeds
import torch
import umap.umap_ as umap
from sklearn.preprocessing import minmax_scale
from sklearn.neighbors import radius_neighbors_graph
import scanpy as sc
from scipy.io import mmread
import anndata
from sklearn.cluster import DBSCAN
import gc
import time
import psutil


def load_data():
    st_fea_list = []
    st_edge_list = []
    st_meta_list = []

    st_gene_names = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_gene_names.csv').values.flatten()
    st_fea = mmread("../../../Data/MERFISH/simMERFISH_20_counts.mtx").toarray()
    # st_fea = np.log1p(st_fea)

    sc_counts = pd.read_csv('../../../Data/MERFISH/raw_somatosensory_sc_exp.txt', sep='\t', index_col=0).T
    sc_label = pd.read_csv('../../../Data/MERFISH/somatosensory_sc_labels.txt', header=None)
    sc_label.columns = ['cell_type']
    sc_adata = anndata.AnnData(sc_counts)
    sc.pp.normalize_total(sc_adata)
    sc.pp.log1p(sc_adata)

    cm_genes, sc_g_idx, st_g_idx = np.intersect1d(sc_adata.var_names, st_gene_names, return_indices=True)

    st_meta = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_spot_coo.csv', index_col=0)
    st_coo = st_meta.values
    eps = 100
    min_samples = 5
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(st_coo)
    labels = clustering.labels_
    st_meta['cluster'] = labels

    st_coo /= np.max(st_coo)
    # st_graph = radius_neighbors_graph(st_coo, 0.007, include_self=False)
    # st_edge = np.asarray(st_graph.nonzero())
    st_edge = torch.empty(2, 0, dtype=torch.long)

    random_edge_tensor = torch.empty(2, 0, dtype=torch.long)

    st_fea = st_fea[:, st_g_idx]
    st_fea = minmax_scale(st_fea, axis=1)
    st_fea = np.clip(st_fea, 0, 1)
    st_fea = torch.tensor(st_fea, dtype=torch.float)

    st_meta['celltype'] = sc_label['cell_type']
    st_fea_list.append(st_fea)
    st_edge_list.append(st_edge)
    st_meta_list.append(st_meta)

    sc_adata = sc_adata[:, cm_genes].copy()
    sc_fea = sc_adata.X
    sc_fea = minmax_scale(sc_fea, axis=1)
    sc_fea = np.clip(sc_fea, 0, 1)
    sc_fea = torch.tensor(sc_fea, dtype=torch.float)

    df = pd.DataFrame({'label': sc_label.values.flatten(), 'node_id': range(len(sc_label))})
    sc_edge = set()
    for _, group in df.groupby('label'):
        nodes = group['node_id'].tolist()
        for node in nodes:
            sc_edge.add((node, node))
            other_nodes = [n for n in nodes if n != node]
            neighbors = np.random.choice(
                other_nodes,
                size=min(4, len(other_nodes)),
                replace=False
            )
            for neighbor in neighbors:
                sc_edge.add((node, neighbor))
    sc_edge = list(sc_edge)
    sc_edge = np.array(sc_edge).T
    sc_edge = torch.tensor(sc_edge, dtype=torch.long)

    st_data = {'fea_list':st_fea_list,
               'edge_list':st_edge_list,
               'meta_list':st_meta_list,
               'ram_edge':random_edge_tensor}
    sc_data = {'fea':sc_fea,
               'label':sc_label,
               'edge':sc_edge}
    return st_data, sc_data


def main():
    NUM_TRIALS = 10
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("../res", exist_ok=True)

    time_usage = []
    mem_usage = []
    gpu_mem_usage = []

    for trial in range(NUM_TRIALS):
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        set_seeds(42)
        process = psutil.Process(os.getpid())
        start_time = time.time()
        os.makedirs(f"../res/{trial}", exist_ok=True)
        st_data, sc_data = load_data()
        in_dim = st_data['fea_list'][0].shape[1]
        pn_pairs_embeddings_list = train_gae(
            features_list=st_data['fea_list'],
            edge_index_list=st_data['edge_list'],
            device=DEVICE,
            in_dim=in_dim,
            hidden_dim=512,
            out_dim=32,
            num_layers=2,
            lr=1e-3,
            epochs=20,
            save_loss_path=None
        )
        spatial_coords_list = [meta[['X', 'Y']].values for meta in st_data['meta_list']]
        pos_pairs_list, neg_pairs_list = build_pos_neg_pairs(
            spatial_coords_list=spatial_coords_list,
            embeddings_list=pn_pairs_embeddings_list,
            device=DEVICE,
            num_pairs=20,
            pos_dist_thr=0.025,
            neg_dist_thr=0.4,
            if_clust=True,
        )
        st_emb, sc_emb = train_model_single_slice(
            features=st_data['fea_list'][0],
            edge_index=st_data['edge_list'][0],
            pos_pairs=pos_pairs_list[0],
            neg_pairs=neg_pairs_list[0],
            device=DEVICE,
            out_dim=128,
            epochs=100,
            lr=1e-4,
            save_loss_path=None,
            sc_data=[sc_data['fea'], sc_data['edge']]
        )

        st_coo = spatial_coords_list[0]
        st_names = st_data['meta_list'][0].index.values

        st_use_idx = st_data['meta_list'][0]['cluster'] == 1

        umap_coo_st = umap.UMAP().fit_transform(st_emb[st_use_idx])
        umap_coo_sc = umap.UMAP().fit_transform(sc_emb)

        T = calculate_T(
            st_emb[st_use_idx],
            sc_emb,
            umap_coo_st,
            umap_coo_sc,
            device=DEVICE,
        )
        sc_edge = build_edges_from_T_matrix(T, st_coo[st_use_idx], top_k=5)
        sc_edge = sc_edge.T

        sc_edge = torch.tensor(sc_edge, dtype=torch.long)
        sc_label_df = sc_data['label']['cell_type'].astype('category')
        sc_label = torch.tensor(sc_label_df.cat.codes.values, dtype=torch.long)
        celltype_names = sc_label_df.cat.categories.tolist()

        st_data_decov = {'fea': st_data['fea_list'][0], 'edge': st_data['ram_edge']}
        sc_data_decov = {'fea': sc_data['fea'], 'edge': sc_edge, 'label': sc_label}
        prd = train_decov(
            st_data=st_data_decov,
            sc_data=sc_data_decov,
            device=DEVICE,
            type_num=len(celltype_names),
            in_dim=132,
            en_out_dim=128,
            en_hid_dim=128,
            prd_hid_dim=64,
            epochs=1000,
            overparam_dims=7,
            save_loss_path=None
        )
        prd = pd.DataFrame(prd, index=st_names, columns=celltype_names)
        prd.to_csv(f"../res/{trial}/prd.csv")

        elapsed_time = time.time() - start_time
        cpu_mem_peak = process.memory_info().rss / (1024 ** 3)
        if DEVICE == "cuda":
            gpu_mem_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        else:
            gpu_mem_peak = 0.0

        time_usage.append(elapsed_time)
        mem_usage.append(cpu_mem_peak)
        gpu_mem_usage.append(gpu_mem_peak)

        print(f"Trial {trial} finished")

    usage_df = pd.DataFrame({
        'trial': list(range(NUM_TRIALS)),
        'time_sec': time_usage,
        'cpu_mem_gb': mem_usage,
        'gpu_mem_gb': gpu_mem_usage
    })
    usage_df.to_csv('../res/res_usage.csv', index=False)


if __name__ == "__main__":
    main()