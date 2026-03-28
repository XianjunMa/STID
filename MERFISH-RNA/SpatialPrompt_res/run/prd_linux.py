import os
import sys
import scanpy as sc
import numpy as np
import pandas as pd
import torch
import anndata
from scipy.io import mmread
import random
import gc
import time
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
if __name__ == '__main__':
    import spatialprompt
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
        sc_labels = pd.read_csv('../../../Data/MERFISH/somatosensory_sc_labels.txt', header=None)
        sc_labels.columns = ['cell_type']
        ad_sc = anndata.AnnData(sc_counts)
        ad_sc.obs = sc_labels
        del sc_counts
        st_fea = mmread("../../../Data/MERFISH/simMERFISH_20_counts.mtx").toarray()
        st_coo_df = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_spot_coo.csv', index_col=0)
        st_gene_names = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_gene_names.csv').values.flatten()
        ad_st = anndata.AnnData(st_fea)
        ad_st.obs_names = st_coo_df.index
        ad_st.obsm['spatial'] = st_coo_df.values
        ad_st.var_names = st_gene_names

        sc_data = ad_sc
        st_data = ad_st

        sc_df = sc_data.X
        sc_genes = sc_data.var_names
        sc_labels = sc_data.obs.loc[:,"cell_type"]
        st_df = st_data.X
        st_genes = st_data.var_names
        st_X = st_data.obsm['spatial'][:,0]
        st_Y = st_data.obsm['spatial'][:,1]

        deconvolution_model = spatialprompt.SpatialDeconvolution()
        cortex_predict = deconvolution_model.predict_cell_prop(sc_array = sc_df,
                                                               st_array = st_df,
                                                               sc_genes = sc_genes,
                                                              st_genes = st_genes,
                                                               sc_labels = sc_labels,
                                                               x_cord = st_X,
                                                               y_cord = st_Y,
                                                               spot_ratio= [0,0,1])
        cortex_predict.index = st_data.obs_names
        cortex_predict.to_csv(f'../res/{trial}/prd.csv')

        end_time = time.time()
        run_time = round(end_time - start_time)
        gpu_mem = torch.cuda.max_memory_allocated(device) / 1024 / 1024 / 1024
        gpu_mem = round(gpu_mem, 2)

        with open(f'../res/{trial}/run_time.txt', 'w') as f:
            f.write(f"{run_time}\n")
        with open(f'../res/{trial}/gpu_mem.txt', 'w') as f:
            f.write(f"{gpu_mem}\n")
