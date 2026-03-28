import os
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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
from sklearn.metrics import adjusted_rand_score as ari_score
from sklearn.decomposition import PCA

import STG3Net as MODEL
import yaml
from pathlib import Path
from tqdm import tqdm
import random
import psutil
import time
import gc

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
    data_root = {'bgi': {'count': '../../../Data/Mouse OB/origin/mouse_OB_BGI_raw_counts.csv',
                         'coord': '../../../Data/Mouse OB/origin/mouse_OB_BGI_coordinates.csv'},
                 'slide': {'count': '../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_raw_counts.csv',
                           'coord': '../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_coordinates.csv'}}
    result, mapping = mapping2int(proj_list)
    for proj_name in tqdm(proj_list):
        counts = pd.read_csv(data_root[proj_name]['count'], index_col=0)
        coo = pd.read_csv(data_root[proj_name]['coord'], index_col=0)
        adata_tmp = sc.AnnData(counts.T)
        adata_tmp.obs_names = counts.columns
        adata_tmp.var_names = counts.index
        adata_tmp.var_names_make_unique()
        try:
            adata_tmp.obsm['spatial'] = coo[['row', 'col']].values
        except KeyError:
            adata_tmp.obsm['spatial'] = coo[['x', 'y']].values

        adata_tmp.obs['batch_name'] = proj_name
        adata_tmp.obs['slice_id'] = mapping[proj_name]

        graph_dict_tmp = MODEL.graph_construction(adata_tmp, config['k_cutoff'])
        if proj_name == proj_list[0]:
            adata = adata_tmp
            graph_dict = graph_dict_tmp
            name = proj_name
            adata.obs['proj_name'] = proj_name
        else:
            var_names = adata.var_names.intersection(adata_tmp.var_names)
            adata = adata[:, var_names]
            adata_tmp = adata_tmp[:, var_names]
            adata_tmp.obs['proj_name'] = proj_name

            adata = adata.concatenate(adata_tmp)
            graph_dict = MODEL.combine_graph_dict(graph_dict, graph_dict_tmp)
            name = name + '_' + proj_name

    adata.layers['count'] = adata.X
    sc.pp.filter_genes(adata, min_cells=50)
    sc.pp.filter_genes(adata, min_counts=10)
    sc.pp.normalize_total(adata, target_sum=1e6)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", layer='count', n_top_genes=config['top_genes'])
    adata = adata[:, adata.var['highly_variable'] == True]
    sc.pp.scale(adata)

    adata_X = PCA(n_components=200, random_state=42).fit_transform(adata.X)
    adata.obsm['X_pca'] = adata_X
    return adata, graph_dict

with open('../Config/Config_MB.yaml', 'r', encoding='utf-8') as f:
    config = yaml.load(f.read(), Loader=yaml.FullLoader)

proj_list = ['bgi', 'slide']
num_cluster = 7

time_usage = []
mem_usage = []
gpu_mem_usage = []

for trial in range(10):
    gc.collect()
    start_cpu_time = time.process_time()
    process = psutil.Process(os.getpid())
    os.makedirs(f'../res/{trial}', exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    adata, graph_dict = get_data(proj_list, config['data'])
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    net = MODEL.G3net(adata, graph_dict=graph_dict, device=device, config=config, num_cluster=num_cluster)
    net.train(verbose=1)
    enc_rep, recon = net.process()
    enc_rep = enc_rep.data.cpu().numpy()
    recon = recon.data.cpu().numpy()
    emb = pd.DataFrame(enc_rep, index=adata.obs_names)
    emb.to_csv(f'../res/{trial}/emb.csv')
    time_usage.append(time.process_time() - start_cpu_time)
    mem_usage.append(process.memory_info().rss / 1024 / 1024 / 1024)
    max_memory_allocated = torch.cuda.max_memory_allocated(device) / 1024 / 1024 / 1024
    gpu_mem_usage.append(max_memory_allocated)
pd.DataFrame({'time': time_usage, 'mem': mem_usage, 'gpu_mem': gpu_mem_usage}).to_csv(f'../res/res_usage.csv')



