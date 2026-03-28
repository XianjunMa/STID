import os
import sys
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import warnings
warnings.filterwarnings("ignore")
import torch

import pandas as pd
import numpy as np
import scanpy as sc

import umap.umap_ as umap
from pathlib import Path
from tqdm import tqdm


os.environ["CUDA_VISIBLE_DEVICES"] = '1'
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.decomposition import PCA

# import STG3Net as MODEL

def mapping2int(string_array):
    mapping = {}
    result = []
    for string in string_array:
        if string not in mapping:
            mapping[string] = len(mapping)
        result.append(mapping[string])
    return result, mapping

def get_data(proj_list, config):
    global graph_dict
    data_root = Path('../../../Data/DLPFC/origin')
    result, mapping = mapping2int(proj_list)
    for proj_name in tqdm(proj_list):
        adata_tmp = sc.read_visium(f'{data_root}/{proj_name}', count_file="filtered_feature_bc_matrix.h5")
        adata_tmp.var_names_make_unique()

        adata_tmp.obs['batch_name'] = proj_name
        adata_tmp.obs['slice_id'] = mapping[proj_name]

        ##### Load layer_guess label, if have
        truth_path = "../../../Data/DLPFC/origin/" + proj_name + '/' + proj_name + '_truth.txt'
        Ann_df = pd.read_csv(truth_path, sep='\t', header=None, index_col=0)
        Ann_df.columns = ['Ground Truth']
        adata_tmp.obs['layer_guess'] = Ann_df.loc[adata_tmp.obs_names, 'Ground Truth']
        adata_tmp = adata_tmp[~pd.isnull(adata_tmp.obs['layer_guess'])]

        if proj_name == proj_list[0]:
            adata = adata_tmp

            name = proj_name
            adata.obs['proj_name'] = proj_name
        else:
            var_names = adata.var_names.intersection(adata_tmp.var_names)
            adata = adata[:, var_names]
            adata_tmp = adata_tmp[:, var_names]
            adata_tmp.obs['proj_name'] = proj_name

            adata = adata.concatenate(adata_tmp)

            name = name + '_' + proj_name

    adata.layers['count'] = adata.X.toarray()
    sc.pp.filter_genes(adata, min_cells=50)
    sc.pp.filter_genes(adata, min_counts=10)
    sc.pp.normalize_total(adata, target_sum=1e6)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", layer='count', n_top_genes=config['top_genes'])
    adata = adata[:, adata.var['highly_variable'] == True]
    sc.pp.scale(adata)

    adata_X = PCA(n_components=200, random_state=42).fit_transform(adata.X)
    adata.obsm['X_pca'] = adata_X
    return adata

# with open('../Config/Config_DLPFC.yaml', 'r', encoding='utf-8') as f:
#     config = yaml.load(f.read(), Loader=yaml.FullLoader)

config = {
    'dataset': 'DLPFC',
    'k_cutoff': 12,
    'top_genes': 2000
}


proj_list = ['151507', '151508', '151509', '151510']
num_cluster = 7

adata = get_data(proj_list, config)
meta = pd.DataFrame(adata.obs)
meta[['x', 'y']] = adata.obsm['spatial']

meta = meta[["batch_name","layer_guess","x","y"]]
meta.columns = ["batch","celltype","x","y"]
meta.to_csv(f'../res/meta_file.csv')

for trial in range(10):
    emb = pd.read_csv(f'../res/{trial}/emb.csv', index_col=0)
    umap_coo = umap.UMAP().fit_transform(emb)
    pd.DataFrame(umap_coo, index=meta.index).to_csv(f'../res/{trial}/umap_coo.csv')
