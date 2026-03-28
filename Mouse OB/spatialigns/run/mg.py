import pandas as pd
import scanpy as sc
import umap.umap_ as umap
import numpy as np
meta = []
adata_i = sc.read_h5ad(f'../res/0/res/correct_data0.h5ad')
meta.append(adata_i.obs)
adata_i = sc.read_h5ad(f'../res/1/res/correct_data1.h5ad')
meta.append(adata_i.obs)
idx = pd.concat(meta).index.values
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
meta_file = meta_file.loc[idx]
meta_file.to_csv('../res/meta_file.csv')
for trial in range(10):
    emb = []
    meta = []
    for i in range(2):
        adata_i = sc.read_h5ad(f'../res/0/res/correct_data{i}.h5ad')
        emb_i = adata_i.obsm['correct']
        emb.append(emb_i)
        meta.append(adata_i.obs)
        # pca = PCA(n_components=20)
        # emb_i_20 = pca.fit_transform(emb_i)
        # emb_20.append(emb_i_20)
    meta = pd.concat(meta)
    emb = np.concatenate(emb)
    emb_col = [f'emb_{i}' for i in range(emb.shape[1])]
    emb = pd.DataFrame(emb, index=meta.index.values, columns=emb_col)
    emb.to_csv(f'../res/{trial}/emb.csv')
    umap_coo = umap.UMAP().fit_transform(emb)
    pd.DataFrame(umap_coo, index=meta_file.index, columns=['x', 'y']).to_csv(f'../res/{trial}/umap_coo.csv')
    # emb_20 = np.concatenate(emb_20)
    # pd.DataFrame(emb_20, index=meta_file.index).to_csv(f'../res/{trial}/emb_20.csv')
