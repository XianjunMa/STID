import pandas as pd
import numpy as np
import scanpy as sc
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

os.makedirs("../gtt_input_scanpy/", exist_ok=True)
dirs = "../../../Data/DLPFC/origin/"
sample_name = [151507, 151508, 151509, 151510, 151669, 151670, 151671, 151672, 151673, 151674, 151675, 151676]
IDX = np.arange(0, 4)
VF = []
MAT = []
flags = str(sample_name[IDX[0]])
for i in np.arange(1, len(IDX)):
    flags = flags + '-' + str(sample_name[IDX[i]])
flags = flags + "_"
for k in np.arange(len(IDX)):
    adata = sc.read_visium(path=dirs + str(sample_name[IDX[k]]) + "/",
                           count_file="filtered_feature_bc_matrix.h5")
    adata.var_names_make_unique()
    Ann_df = pd.read_csv(dirs + str(sample_name[IDX[k]]) + f"/{sample_name[IDX[k]]}_truth.txt", sep='\t', header=None, index_col=0)
    Ann_df.columns = ['Ground Truth']
    Ann_df['Sample'] = str(sample_name[IDX[k]])
    # Ann_df.index = [i.split('-')[1] + '-' + i.split('-')[2] for i in Ann_df.index]
    adata = adata[Ann_df.index, :]
    adata.obs['Ground Truth'] = Ann_df.loc[:, 'Ground Truth']
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=1000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.obs['batch'] = str(sample_name[IDX[k]])
    cells = [str(sample_name[IDX[k]]) + '-' + i for i in adata.obs_names]
    mat1 = pd.DataFrame(adata.X.toarray(), columns=adata.var_names, index=cells)
    coord1 = pd.DataFrame(adata.obsm['spatial'], columns=['x', 'y'], index=cells)
    meta1 = adata.obs[['Ground Truth', 'batch']]
    meta1.columns = ['celltype', 'batch']
    meta1.index = cells
    meta1.to_csv("../gtt_input_scanpy/" + flags + str(sample_name[IDX[k]]) + "_label-1.txt")
    coord1.to_csv("../gtt_input_scanpy/" + flags + str(sample_name[IDX[k]]) + "_positions-1.txt")
    MAT.append(mat1)
    VF = np.union1d(VF, adata.var_names[adata.var['highly_variable']])

for i in np.arange(len(IDX)):
    mat = MAT[i]
    mat = mat.loc[:, VF]
    mat.to_csv("../gtt_input_scanpy/" + flags + str(sample_name[IDX[i]]) + "_features-1.txt")
