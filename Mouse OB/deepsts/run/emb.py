import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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
import anndata
import pandas as pd
from PIL import Image
import numpy as np
import torch
import random
import psutil
import time
import gc
time_usage = []
mem_usage = []
gpu_mem_usage = []

data_name_list = ['bgi', 'slide']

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
	count_bgi = pd.read_csv('../../../Data/Mouse OB/origin/mouse_OB_BGI_raw_counts.csv', index_col=0)
	count_slide = pd.read_csv('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_raw_counts.csv', index_col=0)

	index_both = np.intersect1d(count_bgi.index.values, count_slide.index.values)

	count_bgi = count_bgi.loc[index_both]
	count_slide = count_slide.loc[index_both]

	coo = pd.read_csv('../../../Data/Mouse OB/origin/mouse_OB_BGI_coordinates.csv', index_col=0)
	adata = anndata.AnnData(count_bgi.values.astype('float64').T)
	adata.obs_names = count_bgi.columns.values
	adata.var_names = count_bgi.index.values
	adata.obs["index"] = count_bgi.columns.values

	max_coor = np.max(coo[["row", "col"]].values)
	scale = 2000 / max_coor
	quality = "hires"
	spot_diameter_fullres = 50
	adata.obs["imagecol"] = coo["row"].values * scale
	adata.obs["imagerow"] = coo["col"].values * scale
	adata.obs['array_row'] = coo["row"].values
	adata.obs['array_col'] = coo["col"].values

	image = Image.open("../../../Data/Mouse OB/origin/mouse_OB_BGI_image.png")
	imgarr = np.array(image)
	imgarr = np.stack([imgarr] * 3, axis=-1)
	library_id = "Slide-seq"
	adata.uns["spatial"] = {}
	adata.uns["spatial"][library_id] = {}
	adata.uns["spatial"][library_id]["images"] = {}
	adata.uns["spatial"][library_id]["images"][quality] = imgarr
	adata.uns["spatial"][library_id]["use_quality"] = quality
	adata.uns["spatial"][library_id]["scalefactors"] = {}
	adata.uns["spatial"][library_id]["scalefactors"][
		"tissue_" + quality + "_scalef"] = scale

	adata.uns["spatial"][library_id]["scalefactors"][
		"spot_diameter_fullres"
	] = spot_diameter_fullres
	adata.obsm["spatial"] = coo[["row", "col"]].values

	adata = deepen._get_image_crop(adata, data_name='bgi')
	adata = deepen._get_augment(adata, spatial_type="LinearRegress")
	graph_dict = deepen._get_graph(adata.obsm["spatial"], distType = "KDTree")
	augement_data_list.append(adata)
	graph_list.append(graph_dict)


	coo = pd.read_csv('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB_coordinates.csv', index_col=0)
	adata = anndata.AnnData(count_slide.values.astype('float64').T)
	adata.obs_names = count_slide.columns.values
	adata.var_names = count_slide.index.values
	adata.obs["index"] = count_slide.columns.values

	max_coor = np.max(coo[["x", "y"]].values)
	scale = 2000 / max_coor
	quality = "hires"
	spot_diameter_fullres = 50
	adata.obs["imagecol"] = coo["x"].values * scale
	adata.obs["imagerow"] = coo["y"].values * scale
	adata.obs['array_row'] = coo["x"].values
	adata.obs['array_col'] = coo["y"].values

	max_size = np.max([adata.obs["imagecol"].max(), adata.obs["imagerow"].max()])
	max_size = int(max_size + 0.1 * max_size)

	image = Image.new("RGB", (max_size, max_size), (255, 255, 255))
	imgarr = np.array(image)
	library_id = "Slide-seq"
	adata.uns["spatial"] = {}
	adata.uns["spatial"][library_id] = {}
	adata.uns["spatial"][library_id]["images"] = {}
	adata.uns["spatial"][library_id]["images"][quality] = imgarr
	adata.uns["spatial"][library_id]["use_quality"] = quality
	adata.uns["spatial"][library_id]["scalefactors"] = {}
	adata.uns["spatial"][library_id]["scalefactors"][
		"tissue_" + quality + "_scalef"] = scale

	adata.uns["spatial"][library_id]["scalefactors"][
		"spot_diameter_fullres"
	] = spot_diameter_fullres
	adata.obsm["spatial"] = coo[["x", "y"]].values

	adata = deepen._get_image_crop(adata, data_name='slide')
	adata = deepen._get_augment(adata, spatial_type="LinearRegress")
	graph_dict = deepen._get_graph(adata.obsm["spatial"], distType = "KDTree")
	augement_data_list.append(adata)
	graph_list.append(graph_dict)

	######## Synthetic Datasets and Graphs
	multiple_adata, multiple_graph = deepen._get_multiple_adata(adata_list = augement_data_list, data_name_list = data_name_list, graph_list = graph_list)

	###### Enhanced data preprocessing
	data = deepen._data_process(multiple_adata, pca_n_comps = 200)

	torch.cuda.empty_cache()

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