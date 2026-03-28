import os
import sys
import scanpy as sc
import numpy as np
import pandas as pd
import torch
import random
import gc
import time
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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
    for trial in range(1, 10):
        os.makedirs(f'../res/{trial}', exist_ok=True)
        gc.collect()
        torch.cuda.empty_cache()
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        all_prd = []
        for sp in ['151507', '151508', '151509', '151510']:
            sc_data = sc.read_h5ad("../../../Data/DLPFC/pped/sc_ad.h5ad")
            st_data = sc.read_h5ad(f"../../../Data/DLPFC/pped/{sp}.h5ad")
            sc_df = sc_data.X.toarray()
            sc_genes = sc_data.var_names
            sc_labels = sc_data.obs.loc[:,"cluster_label"]
            st_df = st_data.X.toarray()
            st_genes = st_data.var_names
            st_X = st_data.obs.array_row
            st_Y = st_data.obs.array_col
            deconvolution_model = spatialprompt.SpatialDeconvolution()
            cortex_predict = deconvolution_model.predict_cell_prop(sc_array = sc_df,
                                                                   st_array = st_df,
                                                                   sc_genes = sc_genes,
                                                                  st_genes = st_genes,
                                                                   sc_labels = sc_labels,
                                                                   x_cord = st_X,
                                                                   y_cord = st_Y,
                                                                   spot_ratio= [0,0,1])
            cortex_predict.index = st_data.obs.index + f'_{sp}'
            all_prd.append(cortex_predict)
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
