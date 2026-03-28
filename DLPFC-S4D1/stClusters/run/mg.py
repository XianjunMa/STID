import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import pandas as pd
import torch
import scanpy as sc
import numpy as np
import umap.umap_ as umap
samples = ['151507', '151508', '151509', '151510']
meta_file = pd.DataFrame()
for sp in samples:
    adata_i = sc.read_h5ad(f'../../../Data/DLPFC/stC/DLPFC_{sp}.h5ad')
    coo_i = adata_i.obsm['spatial']
    meta_i = pd.DataFrame()
    meta_i['celltype'] = adata_i.obs['cluster']
    meta_i['batch'] = sp
    meta_i.loc[:, ['x', 'y']] = coo_i
    meta_i.index = meta_i.index + '-' + sp
    meta_file = pd.concat([meta_file, meta_i])
meta_file.to_csv('../res/meta_file_raw.csv')
new_idx = meta_file.index.values
meta_file = meta_file[meta_file['celltype'] != 'nan']
idx_nona = meta_file.index.values
meta_file.to_csv('../res/meta_file.csv')
for trial in range(10):
    emb = pd.read_csv(f'../res/{trial}/emb.csv', index_col=0)
    emb.index = new_idx
    emb.to_csv(f'../res/{trial}/emb_raw.csv')
    emb = emb.loc[idx_nona]
    emb_col = [f'emb_{j}' for j in range(emb.shape[1])]
    emb.columns = emb_col
    emb.to_csv(f'../res/{trial}/emb.csv')
    umap_coo = umap.UMAP().fit_transform(emb)
    pd.DataFrame(umap_coo, index=meta_file.index, columns=['x', 'y']).to_csv(f'../res/{trial}/umap_coo.csv')
