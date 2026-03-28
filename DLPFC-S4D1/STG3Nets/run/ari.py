from sklearn.metrics import adjusted_rand_score
import pandas as pd
type_map = {'Layer_1':0, 'Layer_2':1, 'Layer_3':2, 'Layer_4':3, 'Layer_5':4, 'Layer_6':5, 'WM':6}
meta = pd.read_csv('../res/meta_file.csv', index_col=0)
meta.dropna(inplace=True)
ari_all = []
for trial in range(10):
    ari = adjusted_rand_score(meta['celltype'].map(type_map), meta[f'trial_{trial}'].values)
    print(ari)
