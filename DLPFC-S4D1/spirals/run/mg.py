import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import pandas as pd
import torch
import umap.umap_ as umap

meta_all = []
for sp in ['151507', '151508', '151509', '151510']:
    meta = pd.read_csv(f'../gtt_input_scanpy/151507-151508-151509-151510_{sp}_label-1.txt', index_col=0)
    coo = pd.read_csv(f'../gtt_input_scanpy/151507-151508-151509-151510_{sp}_positions-1.txt', index_col=0)
    meta = pd.concat([meta, coo], axis=1)
    meta_all.append(meta)

meta = pd.concat(meta_all)
meta.to_csv(f'../res/meta_file.csv')

for trial in range(10):
    emb = pd.read_csv(f'../res/{trial}/gtt_output/emb.csv', index_col=0)
    umap_coo = umap.UMAP().fit_transform(emb.values[:, 4:])
    pd.DataFrame(emb.values[:, 4:], index=emb.index).to_csv(f'../res/{trial}/emb_28.csv')
    pd.DataFrame(umap_coo, index=emb.index).to_csv(f'../res/{trial}/umap_coo.csv')
