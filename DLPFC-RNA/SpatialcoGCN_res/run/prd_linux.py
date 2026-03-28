import os
import sys
import matplotlib
matplotlib.use('Agg')
import numpy as np
import scanpy as sc
import pandas as pd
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
    for trial in range(1):
        os.makedirs(f'../res/{trial}', exist_ok=True)
        gc.collect()
        torch.cuda.empty_cache()
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        all_prd = []
        for sp in ['151507', '151508', '151509', '151510']:
            RNA_data_adata = sc.read_h5ad("../../../Data/DLPFC/pped/sc_ad.h5ad")
            Spatial_data_adata = sc.read_h5ad(f"../../../Data/DLPFC/pped/{sp}.h5ad")
            RNA_data_adata.obs['celltype']=RNA_data_adata.obs['cluster_label']
            RNA_ret_adata=RNA_data_adata.copy()
            sc.pp.normalize_total(RNA_ret_adata)
            RNA_ret_adata=adata_to_cluster_expression(RNA_ret_adata)

            adj_df=another_cal_adj(RNA_ret_adata,Spatial_data_adata,f'../log/{trial}/{sp}')
            concat_st_sc=preprocessing(RNA_data_adata,Spatial_data_adata)
            adj_matrix=mapping_adj2matrix(adj_df,concat_st_sc)
            ad_map=train.start(concat_st_sc,adj_matrix,GCN_method="coGCN")
            ad_map.obs=ad_map.obs.dropna(axis=1, how='all')
            ad_map.var=ad_map.var.dropna(axis=1, how='all')
            prd = pd.DataFrame(ad_map.X,  index=ad_map.obs_names + f'_{sp}', columns=ad_map.var_names)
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
