import pandas as pd
import scanpy as sc
import os
import sys
import numpy as np
import random
import torch
import gc
import time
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
    for trial in range(8, 10):
        os.makedirs(f'../res/{trial}', exist_ok=True)
        gc.collect()
        torch.cuda.empty_cache()
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        all_prd = []
        for sp in ['151507', '151508', '151509', '151510']:
            scadata = sc.read_h5ad("../../../Data/DLPFC/pped/sc_ad.h5ad")
            adata = sc.read_h5ad(f"../../../Data/DLPFC/pped/{sp}.h5ad")
            KanCell_l_model = KanCell_l.init_model(scadata,adata,
                                                   celltype_key='cluster_label',
                                                   sm_size=500000,
                                                   use_gpu=True,
                                                   n_threads=8)
            KanCell_l_model.train(max_steps=5000,
                                  batch_size=1024)
            prd = KanCell_l_model.deconv_spatial()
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
