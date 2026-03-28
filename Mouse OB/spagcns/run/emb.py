import os
import sys
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import pandas as pd
import numpy as np
import scanpy as sc
import anndata
import warnings
from SpaGCN.calculate_adj import calculate_adj_matrix
warnings.filterwarnings("ignore")
from SpaGCN.SpaGCN import multiSpaGCN
from scipy.optimize import bisect
from PIL import Image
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

s = 1
b = 49

bgi_mat = pd.read_csv('../../../Data/Mouse OB/origin/mouse_OB_BGI_raw_counts.csv', index_col=0)
bgi_coo = pd.read_csv('../../../Data/Mouse OB/origin/mouse_OB_BGI_coordinates.csv', index_col=0)
adata0 = anndata.AnnData(bgi_mat.values.astype('float64').T)
adata0.obs_names = bgi_mat.columns.values
adata0.var_names = bgi_mat.index.values
adata0.var_names_make_unique()
adata0.raw = adata0
sc.pp.normalize_per_cell(adata0, min_counts=0)
sc.pp.log1p(adata0)
image_data = Image.open("../../../Data/Mouse OB/origin/mouse_OB_BGI_image.png").convert("L")
image_data = np.array(image_data)
image_data = np.stack([image_data] * 3, axis=-1)
adj0 = calculate_adj_matrix(x=bgi_coo["row"].values, y=bgi_coo["col"].values,
                            x_pixel=bgi_coo['imagerow'].values,
                            y_pixel=bgi_coo['imagecol'].values,
                            image=image_data,
                            beta=b, alpha=s, histology=True)

slide_mat = pd.read_csv('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_raw_counts.csv', index_col=0)
slide_coo = pd.read_csv('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_coordinates.csv', index_col=0)
slide_coo = slide_coo[["x","y"]].values
adata1 = anndata.AnnData(slide_mat.values.astype('float64').T)
adata1.obs_names = slide_mat.columns.values
adata1.var_names = slide_mat.index.values
adata1.var_names_make_unique()
adata1.raw = adata1
sc.pp.normalize_per_cell(adata1, min_counts=0)
sc.pp.log1p(adata1)
adj1 = calculate_adj_matrix(x=slide_coo[:, 0], y=slide_coo[:, 1], beta=b, alpha=s, histology=None)


p = 0.5
l0 = search_l(p, adj0, start=0.01, end=1000, tol=0.01, max_run=100)
l1 = search_l(p, adj1, start=0.01, end=1000, tol=0.01, max_run=100)
l_list = [l0, l1]
res = 0.2
adata_list = [adata0, adata1]
adj_list = [adj0, adj1]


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

