import pandas as pd
import scanpy as sc
import umap.umap_ as umap
sample_list = ['151507', '151508', '151509', '151510']
labels = [
    pd.read_csv(
        f'../../../Data/DLPFC//origin/{sample}/{sample}_truth.txt',
        sep='\t',
        index_col=0,
        header=None,
        names=['layer']
    )
    for sample in sample_list
]
adatas = [
    sc.read_visium(
        path=f"../../../Data/DLPFC//origin/{sample}",
        count_file="filtered_feature_bc_matrix.h5"
    )
    for sample in sample_list
]
meta_file = []
for adata, label, name in zip(adatas, labels, sample_list):
    adata.var_names_make_unique()
    label = label.reindex(adata.obs.index)
    adata.obs = adata.obs.join(label, how='left')
    adata.obs['batch'] = name
    meta_i = adata.obs[['batch', 'layer']]
    meta_i.columns = ['batch', 'celltype']
    coo_i = adata.obsm['spatial']
    meta_i.loc[:, ['x', 'y']] = coo_i
    meta_i.index = meta_i.index + '-' + name
    meta_file.append(meta_i)
meta_file = pd.concat(meta_file)
bnl = meta_file['batch'].values
meta_file.dropna(inplace=True)
idx_nona = meta_file.index.values
meta_file.to_csv('../res/meta_file.csv')
for trial in range(10):
    emb = pd.read_csv(f'../res/{trial}/emb.csv', index_col=0)
    emb.index = emb.index.to_series().str.split('-', expand=True).apply(lambda x: '-'.join(x[0:2]), axis=1) + '-' + bnl
    emb = emb.loc[idx_nona]
    emb_col = [f'emb_{j}' for j in range(emb.shape[1])]
    emb.columns = emb_col
    emb.to_csv(f'../res/{trial}/emb.csv')
    umap_coo = umap.UMAP().fit_transform(emb.values)
    pd.DataFrame(umap_coo, index=emb.index, columns=['x', 'y']).to_csv(f'../res/{trial}/umap_coo.csv')

