import os
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
from stCluster.train import train
import scanpy as sc
import anndata
import pandas as pd
import numpy as np
import torch
import random
import psutil
import time
import gc
time_usage = []
mem_usage = []
gpu_mem_usage = []
device = 'cuda'
adata = []

samples = ['151507', '151508', '151509', '151510']
for sp in samples:
    adata_i = sc.read_h5ad(f'../../../Data/DLPFC/stC/DLPFC_{sp}.h5ad')
    adata_i.obs.index = adata_i.obs.index + f'_{sp}'
    adata_i.var_names_make_unique()
    adata.append(adata_i)
adata = anndata.concat(adata)
adata.var_names_make_unique()
sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=3000)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.obs['cluster'] = adata.obs['cluster'].astype(str)
for trial in range(10):
    gc.collect()
    start_cpu_time = time.process_time()
    process = psutil.Process(os.getpid())
    os.makedirs(f'../res/{trial}', exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    adata, g = train(adata, radius=150, ae_rate=0.8, adj_rate=0.2, pred_rate=0.3, seed=42)
    emb = adata.obsm['embedding']
    emb = pd.DataFrame(emb, index=adata.obs_names)
    emb.to_csv(f'../res/{trial}/emb.csv')
    time_usage.append(time.process_time() - start_cpu_time)
    mem_usage.append(process.memory_info().rss / 1024 / 1024 / 1024)
    max_memory_allocated = torch.cuda.max_memory_allocated(device) / 1024 / 1024 / 1024
    gpu_mem_usage.append(max_memory_allocated)
pd.DataFrame({'time': time_usage, 'mem': mem_usage, 'gpu_mem': gpu_mem_usage}).to_csv(f'../res/res_usage.csv')

