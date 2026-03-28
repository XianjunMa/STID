import numpy as np
import pandas as pd
import scanpy as sc
map_res = []
for i in range(4):
    map_i = pd.read_csv(f'../res/0/map_{i}.csv', index_col=0)
    print(map_i.shape)
    map_res.append(map_i)
map_res  = pd.concat(map_res, axis=0)
labels = pd.read_csv('../../../Data/DLPFC/pped/sc_obs.csv', index_col=0)['cluster_label']
labels_series = pd.Series(labels.values, index=map_res.columns)
result = map_res.groupby(labels_series, axis=1).sum()
result = result.div(result.sum(axis=1), axis=0)
print(result)
result.to_csv('../res/0/prd.csv')