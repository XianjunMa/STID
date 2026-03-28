import os
import sys
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import pandas as pd
import numpy as np
import scanpy as sc
import warnings
from SpaGCN.calculate_adj import calculate_adj_matrix
warnings.filterwarnings("ignore")
from SpaGCN.SpaGCN import multiSpaGCN
from scipy.optimize import bisect
import random
import psutil
import time
import gc
import torch

def calculate_p(adj, l):
    # 计算高斯核函数
    adj_exp = np.exp(-1 * (adj**2) / (2 * (l**2)))
    # 对每一行求和，计算均值，并减去 1
    return np.mean(np.sum(adj_exp, axis=1)) - 1

def search_l(p, adj, start=0.01, end=1000, tol=0.01, max_run=100):
    # 定义目标函数
    def objective(l):
        return calculate_p(adj, l) - p

    try:
        # 使用 bisect 查找根
        l_opt = bisect(objective, start, end, xtol=tol, maxiter=max_run)
        print("recommended l = ", l_opt)
        return l_opt
    except ValueError as e:
        print("l not found:", e)
        return None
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


# def linear_scale_spatial_coords(adata):
#     spatial_data = adata.obsm['spatial']
#     # 计算每列的最大绝对值
#     max_abs_val = np.max(np.abs(spatial_data), axis=0)
#     # 防止除以零
#     max_abs_val[max_abs_val == 0] = 1
#     # 进行线性缩放
#     scaled_spatial_data = spatial_data / max_abs_val
#     # 更新 AnnData 对象中的 spatial 数据
#     adata.obsm['spatial'] = scaled_spatial_data
#
#
# # 应用缩放到每个 AnnData 对象
# for adata in adatas:
#     linear_scale_spatial_coords(adata)

s = 1
b = 49
adata0 = adatas[0]
adj0 = calculate_adj_matrix(x_pixel=adata0.obs['array_row'], y_pixel=adata0.obs['array_col'],
                                x=adata0.obsm['spatial'][:, 0], y=adata0.obsm['spatial'][:, 1],
                                image=adatas[0].uns['spatial']['151507']['images']['hires'], beta=b, alpha=s,
                                histology=True)
adata0.var_names_make_unique()
adata0.raw = adata0
sc.pp.normalize_per_cell(adata0, min_counts=0)
sc.pp.log1p(adata0)

adata1 = adatas[1]
adj1 = calculate_adj_matrix(x_pixel=adata1.obs['array_row'], y_pixel=adata1.obs['array_col'],
                                x=adata1.obsm['spatial'][:, 0], y=adata1.obsm['spatial'][:, 1],
                                image=adatas[1].uns['spatial']['151508']['images']['hires'], beta=b, alpha=s,
                                histology=True)
adata1.var_names_make_unique()
adata1.raw = adata1
sc.pp.normalize_per_cell(adata1, min_counts=0)
sc.pp.log1p(adata1)

adata2 = adatas[2]
adj2 = calculate_adj_matrix(x_pixel=adata2.obs['array_row'], y_pixel=adata2.obs['array_col'],
                                x=adata2.obsm['spatial'][:, 0], y=adata2.obsm['spatial'][:, 1],
                                image=adatas[2].uns['spatial']['151509']['images']['hires'], beta=b, alpha=s,
                                histology=True)
adata2.var_names_make_unique()
adata2.raw = adata2
sc.pp.normalize_per_cell(adata2, min_counts=0)
sc.pp.log1p(adata2)

adata3 = adatas[3]
adj3 = calculate_adj_matrix(x_pixel=adata3.obs['array_row'], y_pixel=adata3.obs['array_col'],
                                x=adata3.obsm['spatial'][:, 0], y=adata3.obsm['spatial'][:, 1],
                                image=adatas[3].uns['spatial']['151510']['images']['hires'], beta=b, alpha=s,
                                histology=True)
adata3.var_names_make_unique()
adata3.raw = adata3
sc.pp.normalize_per_cell(adata3, min_counts=0)
sc.pp.log1p(adata3)

p = 0.5
l0 = search_l(p, adj0, start=0.01, end=1000, tol=0.01, max_run=100)
l1 = search_l(p, adj1, start=0.01, end=1000, tol=0.01, max_run=100)
l2 = search_l(p, adj2, start=0.01, end=1000, tol=0.01, max_run=100)
l3 = search_l(p, adj3, start=0.01, end=1000, tol=0.01, max_run=100)
l_list = [l0, l1, l2, l3]
res = 0.2
adata_list = adatas
adj_list = [adj0, adj1, adj2, adj3]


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

    clf = multiSpaGCN()
    clf.train(adata_list, adj_list, l_list, init_spa=True, init="louvain", res=res, tol=5e-3, lr=0.05, max_epochs=200)

    z, q = clf.model.predict(clf.embed, clf.adj_exp)
    emb = pd.DataFrame(z.detach().numpy())
    emb.to_csv(f'../res/{trial}/emb.csv')
    time_usage.append(time.process_time() - start_cpu_time)
    mem_usage.append(process.memory_info().rss / 1024 / 1024 / 1024)
    max_memory_allocated = torch.cuda.max_memory_allocated('cuda') / 1024 / 1024 / 1024
    gpu_mem_usage.append(max_memory_allocated)
pd.DataFrame({'time': time_usage, 'mem': mem_usage, 'gpu_mem': gpu_mem_usage}).to_csv(f'../res/res_usage.csv')

