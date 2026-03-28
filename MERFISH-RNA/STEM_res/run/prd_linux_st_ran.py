import os
import sys
import scanpy as sc
import pandas as pd
import random
import torch.nn.functional as F
import numpy as np
from scipy.io import mmread
import anndata
from sklearn.cluster import DBSCAN
import torch
import gc
import time
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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
    for trial in range(10):
        os.makedirs(f'../res/{trial}', exist_ok=True)
        os.makedirs(f'../log/{trial}', exist_ok=True)
        gc.collect()
        torch.cuda.empty_cache()
        start_time = time.time()
        torch.cuda.reset_peak_memory_stats(device)

        sc_counts = pd.read_csv('../../../Data/MERFISH/raw_somatosensory_sc_exp.txt', sep='\t', index_col=0).T
        sc_gene_names = sc_counts.columns
        sc_labels = pd.read_csv('../../../Data/MERFISH/somatosensory_sc_labels.txt', header=None)
        sc_labels.columns = ['cell_type']
        adata = anndata.AnnData(sc_counts)
        adata.obs = sc_labels
        sc.pp.normalize_total(adata)
        sc.pp.log1p(adata)
        del sc_counts
        st_gene_names = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_gene_names.csv').values.flatten()
        cm_genes, st_g_idx, sc_g_idx = np.intersect1d(st_gene_names,
                                                      sc_gene_names,
                                                      return_indices=True)
        adata = adata[:, cm_genes]

        st_coo_df = pd.read_csv('../../../Data/MERFISH/simMERFISH_20_spot_coo.csv', index_col=0)
        eps = 100
        min_samples = 5
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(st_coo_df.values)
        labels = clustering.labels_
        st_coo_df['cluster'] = labels
        st_coo_df['batch'] = np.random.randint(0, 4, size=st_coo_df.shape[0])
        st_fea = mmread("../../../Data/MERFISH/simMERFISH_20_counts.mtx").toarray()
        st_fea = st_fea[:, st_g_idx]
        os.makedirs('log', exist_ok=True)
        run_num = 0
        all_prd = []
        for i in range(6):
            for j in range(4):
                st_use_idx = (st_coo_df['cluster'] == i) & (st_coo_df['batch'] == j)
                dp = 0
                scdata = pd.DataFrame(adata.X.toarray(),index=adata.obs_names,columns=adata.var_names)
                stdata = pd.DataFrame(st_fea[st_use_idx, :],index=st_coo_df.index[st_use_idx],columns=cm_genes)
                class setting( object ):
                    pass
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
                                                       torch.tensor(st_coo_df[['X', 'Y']].values[st_use_idx]).float())
                testmodel.modeleval()
                scembedding = testmodel.netE(torch.tensor(scdata.values,dtype=torch.float32).cuda())
                stembedding = testmodel.netE(torch.tensor(stdata.values,dtype=torch.float32).cuda())
                netst2sc = F.softmax(stembedding.mm(scembedding.t()),dim=1).detach().cpu().numpy()
                netsc2st = F.softmax(scembedding.mm(stembedding.t()),dim=1).detach().cpu().numpy()

                map_res = pd.DataFrame(netst2sc, index=stdata.index)

                prd = map_res.groupby(sc_labels['cell_type'], axis=1).sum()
                prd = prd.div(prd.sum(axis=1), axis=0)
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


