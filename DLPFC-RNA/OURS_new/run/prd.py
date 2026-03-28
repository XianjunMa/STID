import os
import sys
# os.environ['R_HOME'] = '/home_nfs/xianjun.ma/miniconda3/envs/rdecov/lib/R'
# os.environ['R_HOME'] = 'C:/Users/19852/anaconda3/envs/st/Lib/R'
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import numpy as np
import pandas as pd
from STID_package.model_utils import train_gae, train_model_full_batch, train_decov
from STID_package.utils import build_pos_neg_pairs, build_edges_per_group, set_seeds
import torch
from scipy.sparse import issparse
from sklearn.preprocessing import minmax_scale
from sklearn.neighbors import radius_neighbors_graph
import scanpy as sc
from pathlib import Path
import gc
import time
import psutil


def load_data(st_data_dir, spatial_key, sc_data_path, celltype_key):
    st_fea_list = []
    st_edge_list = []
    st_meta_list = []
    st_adata_list = []
    gene_sets = []
    for i, sample in enumerate(['151507', '151508', '151509', '151510']):
        st_adata = sc.read_visium(
        path=f"../../../Data/DLPFC/origin/{sample}",
        count_file="filtered_feature_bc_matrix.h5"
        )
        st_adata.var_names_make_unique()
        st_adata.obs_names = st_adata.obs_names + '-' + sample
        st_adata.obs['batch'] = i
        sc.pp.filter_genes(st_adata, min_cells=1)
        st_adata_list.append(st_adata)
        gene_sets.append(set(st_adata.var_names))
    st_genes = set.intersection(*gene_sets)

    sc_adata = sc.read_h5ad('../../../Data/DLPFC/rna/human_mtg_snrna_norm_by_exon.h5ad')
    sc.pp.filter_genes(sc_adata, min_cells=1)
    ad_norm = sc.pp.normalize_total(sc_adata, inplace=False, target_sum=1e4)
    ad_norm = sc.pp.log1p(ad_norm['X'])
    sc_adata.layers['norm'] = ad_norm
    overlaped_genes = np.intersect1d(sc_adata.var_names, list(st_genes))
    sc_adata = sc_adata[:, overlaped_genes].copy()
    cache_file = 'all_marker_genes.csv'
    if os.path.exists(cache_file):
        print('Load marker genes from cache file...')
        all_marker_genes = pd.read_csv(cache_file, header=None).iloc[:, 0].values
    else:
        sc.tl.rank_genes_groups(sc_adata, groupby=celltype_key, pts=True, layer='norm', use_raw=False, method='t-test')
        marker_genes_dfs = []
        for c in np.unique(sc_adata.obs[celltype_key]):
            tmp_marker_gene_df = sc.get.rank_genes_groups_df(
                sc_adata,
                group=c,
                pval_cutoff=0.01,
                log2fc_min=0.5
            )
            tmp_marker_gene_df.index = tmp_marker_gene_df.names
            tmp_marker_gene_df.loc[:, celltype_key] = c
            tmp_marker_gene_df = tmp_marker_gene_df[tmp_marker_gene_df['pct_nz_group'] > 0.1]
            tmp_marker_gene_df = tmp_marker_gene_df.sort_values('logfoldchanges', ascending=False)
            tmp_marker_gene_df = tmp_marker_gene_df.iloc[:200, :]
            marker_genes_dfs.append(tmp_marker_gene_df)

        marker_gene_df = pd.concat(marker_genes_dfs, axis=0)
        all_marker_genes = np.unique(marker_gene_df.names)
        pd.DataFrame(all_marker_genes).to_csv(cache_file, index=False, header=False)

    for st_adata in st_adata_list:
        st_adata = st_adata[:, all_marker_genes].copy()
        sc.pp.normalize_total(st_adata)
        sc.pp.log1p(st_adata)
        st_coo = st_adata.obsm[spatial_key]
        st_adata.obs[['x', 'y']] = st_coo
        st_graph = radius_neighbors_graph(st_coo, radius=150, include_self=True)
        st_edge = np.asarray(st_graph.nonzero())
        st_edge = torch.tensor(st_edge, dtype=torch.long)
        st_fea = st_adata.X
        if issparse(st_fea):
            st_fea = st_fea.toarray()
        st_fea = minmax_scale(st_fea, axis=1)
        st_fea = torch.tensor(st_fea, dtype=torch.float)
        st_fea = torch.clamp(st_fea, 0, 1)
        st_meta = st_adata.obs[['batch', 'x', 'y']]
        st_fea_list.append(st_fea)
        st_edge_list.append(st_edge)
        st_meta_list.append(st_meta)
    sc_adata = sc_adata[:, all_marker_genes].copy()
    sc.pp.normalize_total(sc_adata)
    sc.pp.log1p(sc_adata)
    sc_fea = sc_adata.X
    if issparse(sc_fea):
        sc_fea = sc_fea.toarray()
    sc_fea = minmax_scale(sc_fea, axis=1)
    sc_fea = torch.tensor(sc_fea, dtype=torch.float)
    sc_fea = torch.clamp(sc_fea, 0, 1)

    sc_label = sc_adata.obs[celltype_key]
    df = pd.DataFrame({'label': sc_label, 'node_id': range(len(sc_label))})
    sc_edge = set()
    for _, group in df.groupby('label'):
        nodes = group['node_id'].tolist()
        for node in nodes:
            sc_edge.add((node, node))
            other_nodes = [n for n in nodes if n != node]
            neighbors = np.random.choice(
                other_nodes,
                size=min(5, len(other_nodes)),
                replace=False
            )
            for neighbor in neighbors:
                sc_edge.add((node, neighbor))
    sc_edge = list(sc_edge)
    sc_edge = np.array(sc_edge).T
    sc_edge = torch.tensor(sc_edge, dtype=torch.long)
    st_data = {'fea_list':st_fea_list,
               'edge_list':st_edge_list,
               'meta_list':st_meta_list}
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

        st_data, sc_data = load_data(st_data_dir='',
                                     spatial_key='spatial',
                                     sc_data_path='',
                                     celltype_key='cluster_label')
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
        spatial_coords_list = [meta[['x', 'y']].values for meta in st_data['meta_list']]
        pos_pairs_list, neg_pairs_list = build_pos_neg_pairs(
            spatial_coords_list=spatial_coords_list,
            embeddings_list=pn_pairs_embeddings_list,
            num_pairs=100,
            pos_dist_thr=0.05,
            neg_dist_thr=0.3,
            if_clust=True,
            device=DEVICE
        )

        st_emb, sc_emb = train_model_full_batch(
            features_list=st_data['fea_list'],
            edge_index_list=st_data['edge_list'],
            pos_pairs_list=pos_pairs_list,
            neg_pairs_list=neg_pairs_list,
            device=DEVICE,
            out_dim=128,
            epochs=100,
            lr=1e-4,
            rv_lambda=0.05,
            save_loss_path=None,
            sc_data=[sc_data['fea'], sc_data['edge']]
        )
        offsets = torch.cumsum(torch.tensor([0] + [f.shape[0] for f in st_data['fea_list'][:-1]]), dim=0)
        st_edge = torch.cat([
            edges + offset for edges, offset in zip(st_data['edge_list'], offsets)
        ], dim=1)
        st_coo = np.concatenate(spatial_coords_list, axis=0)
        st_names = np.concatenate([meta.index.values for meta in st_data['meta_list']], axis=0)

        sc_edge = build_edges_per_group(st_emb, sc_emb, st_coo, device=DEVICE, n_groups=10, top_k=5)
        sc_edge = torch.tensor(sc_edge, dtype=torch.long)

        sc_label_df = sc_data['label'].astype('category')
        sc_label = torch.tensor(sc_label_df.cat.codes.values, dtype=torch.long)
        celltype_names = sc_label_df.cat.categories.tolist()
        st_emb = minmax_scale(st_emb, axis=1)
        st_emb = torch.tensor(st_emb, dtype=torch.float)
        st_emb = torch.clamp(st_emb, min=0, max=1)
        sc_emb = minmax_scale(sc_emb, axis=1)
        sc_emb = torch.tensor(sc_emb, dtype=torch.float)
        sc_emb = torch.clamp(sc_emb, min=0, max=1)
        st_data_decov = {'fea': st_emb, 'edge': st_edge}
        sc_data_decov = {'fea': sc_emb, 'edge': sc_edge, 'label': sc_label}
        prd = train_decov(
            st_data=st_data_decov,
            sc_data=sc_data_decov,
            device=DEVICE,
            type_num=len(celltype_names),
            in_dim=128,
            en_out_dim=128,
            en_hid_dim=256,
            prd_hid_dim=256,
            epochs=1000,
            overparam_dims=0,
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