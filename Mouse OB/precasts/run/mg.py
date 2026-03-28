import pandas as pd
import scanpy as sc
import umap.umap_ as umap
import numpy as np
emb = pd.read_csv(f'../res/0/emb.csv', index_col=0)
print(emb.shape)
meta_file = []
coo_bgi = pd.read_csv('../../../Data/Mouse OB/origin/mouse_OB_BGI_coordinates.csv', index_col=0)
meta_bgi = pd.read_csv('../../../Data/Mouse OB/origin/mouse_OB_BGI_meta_data.csv', index_col=0)
meta_bgi[['x', 'y']] = coo_bgi[['row', 'col']].values / np.max(coo_bgi[['row', 'col']].values)
meta_bgi.rename(columns={'annotation': 'celltype'}, inplace=True)
meta_bgi['batch'] = 'bgi'
meta_bgi = meta_bgi[['celltype', 'batch', 'x', 'y']]
meta_file.append(meta_bgi)
coo_slide = pd.read_csv('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_coordinates.csv', index_col=0)
meta_slide = pd.read_csv('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_meta_data.csv', index_col=0)
meta_slide[['x', 'y'] ]= coo_slide[['x', 'y']].values / np.max(coo_slide[['x', 'y']].values)
meta_slide.rename(columns={'annotation': 'celltype'}, inplace=True)
meta_slide['batch'] = 'slide'
meta_slide = meta_slide[['celltype', 'batch', 'x', 'y']]
meta_file.append(meta_slide)
meta_file = pd.concat(meta_file)
print(meta_file.shape)
emb_idx = emb.index.values
meta_file = meta_file.loc[emb_idx]
meta_file.to_csv('../res/meta_file.csv')
for trial in range(10):
    emb = pd.read_csv(f'../res/{trial}/emb.csv', index_col=0)
    umap_coo = umap.UMAP().fit_transform(emb.values)
    pd.DataFrame(umap_coo, index=emb.index, columns=['x', 'y']).to_csv(f'../res/{trial}/umap_coo.csv')

