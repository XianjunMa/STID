import os
import sys
import scanpy as sc
import pandas as pd
import random
import torch.nn.functional as F
import numpy as np
import torch
import gc
import time
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
class setting(object):
    pass
if __name__ == '__main__':
    from STEM.model import SOmodel
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = 'cuda'
    for trial in range(1, 10):
        os.makedirs(f'../res/{trial}', exist_ok=True)
        os.makedirs(f'../log/{trial}', exist_ok=True)
        gc.collect()
        torch.cuda.empty_cache()
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(device)
        all_prd = []
        for sp in ['151507', '151508', '151509', '151510']:
            sc_ad = sc.read_h5ad("../../../Data/DLPFC/pped/sc_ad.h5ad")
            st_ad = sc.read_h5ad(f"../../../Data/DLPFC/pped/{sp}.h5ad")
            dp = 0
            scdata = pd.DataFrame(sc_ad.X.toarray(),
                                  index=sc_ad.obs_names,
                                  columns=sc_ad.var_names)
            stdata_all = pd.DataFrame(st_ad.X.toarray(),
                                  index=st_ad.obs_names,
                                  columns=st_ad.var_names)
            batch_label = np.random.randint(0, 3, size=stdata_all.shape[0])
            for batch in range(3):
                use_batch = batch_label == batch
                stdata = stdata_all[use_batch]
                labels = sc_ad.obs['cluster_label']
                coo = st_ad.obsm['spatial'][use_batch]
                opt= setting()
                setattr(opt, 'device', 'cuda')
                setattr(opt, 'outf', f'../log/{trial}')
                setattr(opt, 'n_genes', scdata.shape[1])
                setattr(opt, 'no_bn', False)
                setattr(opt, 'lr', 0.002)
                setattr(opt, 'sigma', 85)
                setattr(opt, 'alpha', 0.8)
                setattr(opt, 'verbose', True)
                setattr(opt, 'mmdbatch', 1000)
                setattr(opt, 'dp', dp)

                testmodel = SOmodel(opt)
                testmodel.togpu()
                loss_curve = testmodel.train_wholedata(800,
                                                       torch.tensor(scdata.values).float(),
                                                       torch.tensor(stdata.values).float(),
                                                       torch.tensor(coo).float())
                testmodel.modeleval()
                scembedding = testmodel.netE(torch.tensor(scdata.values,dtype=torch.float32).cuda())
                stembedding = testmodel.netE(torch.tensor(stdata.values,dtype=torch.float32).cuda())
                netst2sc = F.softmax(stembedding.mm(scembedding.t()),dim=1).detach().cpu().numpy()
                netsc2st = F.softmax(scembedding.mm(stembedding.t()),dim=1).detach().cpu().numpy()

                map_res = pd.DataFrame(netst2sc,index=stdata.index+f'_{sp}')

                labels_series = pd.Series(labels.values, index=map_res.columns)
                prd = map_res.groupby(labels_series, axis=1).sum()
                prd = prd.div(prd.sum(axis=1), axis=0)
                print(prd)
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
