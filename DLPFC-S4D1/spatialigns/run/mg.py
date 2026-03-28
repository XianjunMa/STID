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
from sklearn.decomposition import PCA
samples = ['151507', '151508', '151509', '151510']
meta_file = pd.DataFrame()
for i in range(4):
    adata_i = sc.read_h5ad(f'../res/0/res/correct_data{i}.h5ad')
    coo_i = adata_i.obsm['spatial']
    meta_i = adata_i.obs[['batch', 'layer']]
    meta_i.columns = ['batch', 'celltype']
    meta_i.loc[:, ['x', 'y']] = coo_i
    meta_i.index = meta_i.index
    meta_file = pd.concat([meta_file, meta_i])
idx = meta_file.index
meta_file.dropna(inplace=True)
idx_nona = meta_file.index
meta_file.to_csv('../res/meta_file.csv')
for trial in range(10):
    emb = []
    for i in range(4):
        adata_i = sc.read_h5ad(f'../res/0/res/correct_data{i}.h5ad')
        emb_i = adata_i.obsm['correct']
        emb.append(emb_i)
        # pca = PCA(n_components=20)
        # emb_i_20 = pca.fit_transform(emb_i)
        # emb_20.append(emb_i_20)
    emb = np.concatenate(emb)
    emb_col = [f'emb_{i}' for i in range(emb.shape[1])]
    emb = pd.DataFrame(emb, index=idx, columns=emb_col)
    emb = emb.loc[idx_nona]
    emb.to_csv(f'../res/{trial}/emb.csv')
    umap_coo = umap.UMAP().fit_transform(emb)
    pd.DataFrame(umap_coo, index=meta_file.index, columns=['x', 'y']).to_csv(f'../res/{trial}/umap_coo.csv')
    # emb_20 = np.concatenate(emb_20)
    # pd.DataFrame(emb_20, index=meta_file.index).to_csv(f'../res/{trial}/emb_20.csv')
