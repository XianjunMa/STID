import os
import sys
import scanpy as sc
import pandas as pd
import torch
import random
import numpy as np
import gc
import time
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
if __name__ == '__main__':
    from DLSDecov.preprocess import Preprocess
    from DLSDecov.deconv import Deconv
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    celltype_key = 'cluster_label'
    device = 'cuda'
    for trial in range(1,10):
        os.makedirs(f'../res/{trial}', exist_ok=True)
        gc.collect()
        torch.cuda.empty_cache()
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        all_prd = []
        for sp in ['151507', '151508', '151509', '151510']:
            ad_sc = sc.read_h5ad("../../../Data/DLPFC/pped/sc_ad.h5ad")
            ad_st = sc.read_h5ad(f"../../../Data/DLPFC/pped/{sp}.h5ad")
            ad_st, ad_sc = Preprocess(ad_st, ad_sc, celltype_key=celltype_key).preprocess()
            res, time_res, head_res = Deconv(ad_sc, ad_st,  celltype_key=celltype_key).SLS()
            res = res.cpu().numpy()
            prd = pd.DataFrame(res, index=ad_st.obs.index + f'_{sp}', columns=head_res)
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
