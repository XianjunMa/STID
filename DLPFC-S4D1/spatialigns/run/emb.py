import os
import sys
import pandas as pd
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import torch
from spatialign import Spatialign
import random
import numpy as np
import psutil
import time
import gc
time_usage = []
mem_usage = []
gpu_mem_usage = []
samples = ['151507', '151508', '151509', '151510']
data_path = [f'../../../Data/DLPFC/h5ad/{sp}.h5ad' for sp in samples]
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
    model = Spatialign(*data_path,
                       min_genes=20,
                       min_cells=20,
                       batch_key='batch',
                       is_norm_log=True,
                       is_scale=False,
                       is_hvg=False,
                       is_reduce=False,
                       n_pcs=100,
                       n_hvg=2000,
                       n_neigh=15,
                       is_undirected=True,
                       latent_dims=100,
                       gpu=0,
                       save_path=f'../res/{trial}')

    model.train()
    model.alignment()
    time_usage.append(time.process_time()-start_cpu_time)
    mem_usage.append(process.memory_info().rss/ 1024 / 1024 / 1024)
    max_memory_allocated = torch.cuda.max_memory_allocated('cuda')/ 1024 / 1024 / 1024
    gpu_mem_usage.append(max_memory_allocated)
pd.DataFrame({'time':time_usage,'mem':mem_usage,'gpu_mem':gpu_mem_usage}).to_csv(f'../res/res_usage.csv')

