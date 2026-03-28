import pandas as pd
import os
import numpy as np
import random
import torch
import anndata
from scipy.io import mmread
import gc
import time
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['R_HOME'] = '/home_nfs/xianjun.ma/miniconda3/envs/rdecov/lib/R'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
if  __name__ == '__main__':
    from KanCell import KanCell_l
    from KanCell.setting import set_environ_seed
    set_environ_seed(42)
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
        os.makedirs(f'../res/{trial}/', exist_ok=True)
        sc_counts = pd.read_csv('../../../Data/MERFISH/raw_somatosensory_sc_exp.txt', sep='\t', index_col=0).T
        sc_labels = pd.read_csv('../../../Data/MERFISH/somatosensory_sc_labels.txt', header=None)
        sc_labels.columns = ['cell_type']
        scadata = anndata.AnnData(sc_counts)
        scadata.obs = sc_labels
        del sc_counts
        st_fea = mmread("../../../Data/MERFISH/simMERFISH_20_counts.mtx").toarray()
        st_coo_df = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_spot_coo.csv', index_col=0)
        st_gene_names = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_gene_names.csv').values.flatten()
        adata = anndata.AnnData(st_fea)
        adata.obs_names = st_coo_df.index
        adata.obsm['spatial'] = st_coo_df.values
        adata.var_names = st_gene_names
        KanCell_l_model = KanCell_l.init_model(scadata,adata,celltype_key='cell_type',sm_size=500000,use_gpu=True,n_threads=16)
        KanCell_l_model.train(max_steps=5000, batch_size=1024)
        pre = KanCell_l_model.deconv_spatial()
        pre.to_csv(f'../res/{trial}/prd.csv')

        end_time = time.time()
        run_time = round(end_time - start_time)
        gpu_mem = torch.cuda.max_memory_allocated(device) / 1024 / 1024 / 1024
        gpu_mem = round(gpu_mem, 2)

        with open(f'../res/{trial}/run_time.txt', 'w') as f:
            f.write(f"{run_time}\n")
        with open(f'../res/{trial}/gpu_mem.txt', 'w') as f:
            f.write(f"{gpu_mem}\n")
