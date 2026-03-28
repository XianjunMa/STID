import os
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import torch
import numpy as np
import pandas as pd
import scanpy as sc
import anndata
from GraphST import GraphST
from sklearn.decomposition import PCA

adata_list = []
count = pd.read_csv('../../../Data/Mouse OB/origin/mouse_OB_BGI_raw_counts.csv', index_col=0)
coo = pd.read_csv('../../../Data/Mouse OB/origin/mouse_OB_BGI_coordinates.csv', index_col=0)
adata = anndata.AnnData(count.values.astype('float64').T)
adata.obs_names = count.columns.values
adata.var_names = count.index.values
adata.obsm['spatial'] = coo[['row', 'col']].values
adata_list.append(adata)
count = pd.read_csv('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_raw_counts.csv', index_col=0)
coo = pd.read_csv('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_coordinates.csv', index_col=0)
adata = anndata.AnnData(count.values.astype('float64').T)
adata.obs_names = count.columns.values
adata.var_names = count.index.values
adata.obsm['spatial'] = coo[['x', 'y']].values
adata_list.append(adata)

adata = anndata.concat(adata_list, join='inner', label='sample_name', keys=['bgi','slide'])
import random
import psutil
import time
import gc
time_usage = []
mem_usage = []
gpu_mem_usage = []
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
    model = GraphST.GraphST(adata, device='cuda', random_seed=42)
    adata = model.train()
    pca = PCA(n_components=20, random_state=42)
    embedding = pca.fit_transform(adata.obsm['emb'].copy())
    embedding = pd.DataFrame(embedding, index=adata.obs_names)
    embedding.to_csv(f'../res/{trial}/emb.csv')
    time_usage.append(time.process_time()-start_cpu_time)
    mem_usage.append(process.memory_info().rss/ 1024 / 1024 / 1024)
    max_memory_allocated = torch.cuda.max_memory_allocated('cuda')/ 1024 / 1024 / 1024
    gpu_mem_usage.append(max_memory_allocated)
pd.DataFrame({'time':time_usage,'mem':mem_usage,'gpu_mem':gpu_mem_usage}).to_csv(f'../res/res_usage.csv')

