import pandas as pd
import umap.umap_ as umap
df = pd.read_csv('../res/meta_file.csv', index_col=0)
df.to_csv('../res/meta_file_raw.csv')
df.reset_index(inplace=True)

df['batch'] = df['batch'].astype(str)
new_idx = df['V1'].str.split('-', expand=True).apply(lambda x: '-'.join(x[0:2]), axis=1) + '-' + df['batch']
df['V1'] = new_idx
df.dropna(inplace=True)
idx_nona = df['V1']
df.to_csv('../res/meta_file.csv', index=False)

for i in range(10):
    emb = pd.read_csv(f'../res/{i}/emb.csv', index_col=0)
    emb.to_csv(f'../res/{i}/emb_raw.csv')
    emb.index = new_idx
    emb = emb.loc[idx_nona]
    emb_col = [f'GTT_{j}' for j in range(emb.shape[1])]
    emb.columns = emb_col
    emb.to_csv(f'../res/{i}/emb.csv')
    umap_coo = umap.UMAP().fit_transform(emb.values)
    pd.DataFrame(umap_coo, index=emb.index, columns=['x', 'y']).to_csv(f'../res/{i}/umap_coo.csv')
