import pandas as pd
import umap.umap_ as umap
df = pd.read_csv('../res/meta_file_raw.csv', index_col=0)
df.to_csv('../res/meta_file_raw.csv')
df.rename(columns={
    "imagerow": "y",
    "imagecol": "x",
    "sample_name": "batch",
    "layer_guess_reordered": "celltype"
}, inplace=True)
print(df)
df.reset_index(inplace=True)
df['batch'] = df['batch'].astype(str)
new_idx = df['V1'].str[:-1] + '-' + df['batch']
df['V1'] = new_idx
df.dropna(inplace=True)
idx_nona = df['V1']
df.to_csv('../res/meta_file.csv', index=False)
print(df)
for i in range(10):
    emb = pd.read_csv(f'../res/{i}/emb_raw.csv', index_col=0)
    emb.to_csv(f'../res/{i}/emb_raw.csv')
    emb.index = new_idx
    emb = emb.loc[idx_nona]
    emb.to_csv(f'../res/{i}/emb.csv')
    umap_coo = umap.UMAP().fit_transform(emb.values)
    pd.DataFrame(umap_coo, index=emb.index, columns=['x', 'y']).to_csv(f'../res/{i}/umap_coo.csv')
