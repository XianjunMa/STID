import numpy as np
import pandas as pd

sc = pd.read_csv('raw_somatosensory_sc_exp.txt', index_col=0,sep='\t')
st = pd.read_csv('simMERFISH_20_gene_names.csv', index_col=0)
print(len(np.intersect1d(sc.index.values, st.index.values)))

