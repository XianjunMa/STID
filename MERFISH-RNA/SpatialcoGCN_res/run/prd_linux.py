import os
import sys
import matplotlib
matplotlib.use('Agg')
import numpy as np
import scanpy as sc
import pandas as pd
import anndata
from scipy.io import mmread
from sklearn.cluster import DBSCAN
import torch
import random
import warnings
import gc
import time
warnings.filterwarnings("ignore")
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
root_dir = project_root + '/SpcoGCN'
sys.path.append(root_dir)
if __name__ == '__main__':
    from SpcoGCN.tool import train
    from SpcoGCN.tool.data import preprocessing
    from SpcoGCN.tool.data import mapping_adj2matrix,adata_to_cluster_expression
    from SpcoGCN.tool.calculate_adj import another_cal_adj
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

        sc_counts = pd.read_csv('../../../Data/MERFISH/raw_somatosensory_sc_exp.txt', sep='\t', index_col=0).T
        sc_gene_names = sc_counts.columns
        sc_labels = pd.read_csv('../../../Data/MERFISH/somatosensory_sc_labels.txt', header=None)
        sc_labels.columns = ['celltype']
        sc_adata = anndata.AnnData(sc_counts)
        sc_adata.obs = sc_labels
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
            os.makedirs(f'../tmp/{trial}/{i}/', exist_ok=True)
            st_use_idx = st_coo_df['cluster'] == i
            st_coo_df_i = st_coo_df[st_use_idx]
            st_adata = anndata.AnnData(st_fea[st_use_idx, :])
            st_adata.obs_names = st_coo_df_i.index
            st_adata.var_names = cm_genes
            coo = st_coo_df_i.values
            coo /= np.max(coo)
            st_adata.obsm['spatial'] = coo
            RNA_data_adata = sc_adata
            Spatial_data_adata = st_adata

            RNA_ret_adata=RNA_data_adata.copy()
            sc.pp.normalize_total(RNA_ret_adata)
            RNA_ret_adata=adata_to_cluster_expression(RNA_ret_adata)

            adj_df=another_cal_adj(RNA_ret_adata,Spatial_data_adata,f'../tmp/{trial}/{i}/')
            concat_st_sc=preprocessing(RNA_data_adata,Spatial_data_adata)
            adj_matrix=mapping_adj2matrix(adj_df,concat_st_sc)
            ad_map=train.start(concat_st_sc,adj_matrix,GCN_method="coGCN")
            ad_map.obs=ad_map.obs.dropna(axis=1, how='all')
            ad_map.var=ad_map.var.dropna(axis=1, how='all')

            prd = pd.DataFrame(ad_map.X,  index=ad_map.obs_names, columns=ad_map.var_names)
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
