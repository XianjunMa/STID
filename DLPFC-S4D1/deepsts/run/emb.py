import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
pid = os.getpid()
os.sched_setaffinity(pid, {8,9,10,11,12,13,14,15})
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
from deepst.DeepST import run
import matplotlib.pyplot as plt
from pathlib import Path
import scanpy as sc
import pandas as pd
import numpy as np
import torch
import random
import psutil
import time
import gc
time_usage = []
mem_usage = []
gpu_mem_usage = []

data_path = "../../../Data/DLPFC/origin"
data_name_list = ['151507', '151508', '151509', '151510']

n_domains = 7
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
	save_path = f'../res/{trial}'
	deepen = run(save_path = save_path,
		task = "Integration",
		pre_epochs = 800,
		epochs = 1000,
		use_gpu = True,
		)

	###### Generate an augmented list of multiple datasets
	augement_data_list = []
	graph_list = []
	for i in range(len(data_name_list)):
		adata = deepen._get_adata(platform="Visium", data_path=data_path, data_name=data_name_list[i])
		adata = deepen._get_image_crop(adata, data_name=data_name_list[i])
		adata = deepen._get_augment(adata, spatial_type="LinearRegress")
		graph_dict = deepen._get_graph(adata.obsm["spatial"], distType = "KDTree")
		augement_data_list.append(adata)
		graph_list.append(graph_dict)

	######## Synthetic Datasets and Graphs
	multiple_adata, multiple_graph = deepen._get_multiple_adata(adata_list = augement_data_list, data_name_list = data_name_list, graph_list = graph_list)

	###### Enhanced data preprocessing
	data = deepen._data_process(multiple_adata, pca_n_comps = 200)

	deepst_embed = deepen._fit(
			data = data,
			graph_dict = multiple_graph,
			domains = multiple_adata.obs["batch"].values,  ##### Input to Domain Adversarial Model
			n_domains = len(data_name_list))
	emb_df = pd.DataFrame(deepst_embed, index=multiple_adata.obs.index)
	emb_df.to_csv(f'../res/{trial}/emb.csv')
	time_usage.append(time.process_time() - start_cpu_time)
	mem_usage.append(process.memory_info().rss / 1024 / 1024 / 1024)
	max_memory_allocated = torch.cuda.max_memory_allocated('cuda') / 1024 / 1024 / 1024
	gpu_mem_usage.append(max_memory_allocated)
pd.DataFrame({'time': time_usage, 'mem': mem_usage, 'gpu_mem': gpu_mem_usage}).to_csv(f'../res/res_usage.csv')
# multiple_adata.obsm["DeepST_embed"] = deepst_embed
# multiple_adata = deepen._get_cluster_data(multiple_adata, n_domains=n_domains, priori = True)
#
# sc.pp.neighbors(multiple_adata, use_rep='DeepST_embed')
# sc.tl.umap(multiple_adata)
# sc.pl.umap(multiple_adata, color=["DeepST_refine_domain","batch_name"])
# plt.savefig(os.path.join(save_path, f'{"_".join(data_name_list)}_umap.pdf'), bbox_inches='tight', dpi=300)
#
# for data_name in data_name_list:
# 	adata = multiple_adata[multiple_adata.obs["batch_name"]==data_name]
# 	sc.pl.spatial(adata, color='DeepST_refine_domain', frameon = False, spot_size=150)
# 	plt.savefig(os.path.join(save_path, f'{data_name}_domains.pdf'), bbox_inches='tight', dpi=300)