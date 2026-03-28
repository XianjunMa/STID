import pandas as pd
import scanpy as sc
import umap.umap_ as umap
import numpy as np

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
new_idx = meta_file.index.values

meta_file.to_csv('../res/meta_file.csv')
for trial in range(10):
    emb = pd.read_csv(f'../res/{trial}/gtt_output/emb.csv', index_col=0)
    emb = emb.iloc[:, 4:]
    emb.index = new_idx
    emb_col = [f'emb_{j}' for j in range(emb.shape[1])]
    emb.columns = emb_col
    emb.to_csv(f'../res/{trial}/emb.csv')
    umap_coo = umap.UMAP().fit_transform(emb.values)
    pd.DataFrame(umap_coo, index=emb.index, columns=['x', 'y']).to_csv(f'../res/{trial}/umap_coo.csv')

