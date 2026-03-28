import os
import sys
# os.environ['R_HOME'] = '/home_nfs/xianjun.ma/miniconda3/envs/rdecov/lib/R'
# os.environ['R_HOME'] = 'C:/Users/19852/anaconda3/envs/st/Lib/R'
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
sys.path.append(project_root)
import gc
import time
import numpy as np
import pandas as pd
import torch
import psutil
from sklearn.preprocessing import minmax_scale
from sklearn.neighbors import radius_neighbors_graph
import scanpy as sc
import umap.umap_ as umap
from STID_package.model_utils import train_gae, train_model_per_slice_batch
from STID_package.utils import set_seeds, build_pos_neg_pairs


def load_slice_data(slice_ids, data_dir):
    adata_list = []
    features_list = []
    edge_index_list = []
    spatial_coords_list = []
    sample_names_list = []
    slice_meta_list = []

    for sid in slice_ids:
        adata = sc.read_visium(
            path=f'{data_dir}/{sid}',
            count_file="filtered_feature_bc_matrix.h5"
        )
        label_df = pd.read_csv(
            f'{data_dir}/{sid}/{sid}_truth.txt',
            sep='\t',
            index_col=0,
            header=None,
            names=['layer']
        )
        adata.obs = adata.obs.join(label_df, how='left')
        adata.var_names_make_unique()
        adata.obs_names = adata.obs_names + '-' + sid
        adata.obs['batch'] = sid
        adata_list.append(adata)

    all_adata = sc.concat(adata_list)
    sc.pp.filter_genes(all_adata, min_cells=200)
    sc.pp.highly_variable_genes(all_adata, flavor="seurat_v3", n_top_genes=3000)
    hvg_genes = all_adata.var[all_adata.var['highly_variable']].index.values

    expr_freq = (all_adata.X.toarray() > 0).sum(axis=0)
    widespread_genes = all_adata.var_names.values[expr_freq >= 10000]
    widespread_to_add = np.setdiff1d(widespread_genes, hvg_genes)
    final_genes = np.concatenate([hvg_genes, widespread_to_add])
    mask_np = np.array([gene in widespread_to_add for gene in final_genes])
    mask = torch.BoolTensor(mask_np)
    for adata in adata_list:
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        adata = adata[:, final_genes]
        coords = adata.obsm["spatial"]
        graph = radius_neighbors_graph(coords, radius=150, include_self=False)
        edge_index = torch.LongTensor(np.asarray(graph.nonzero()))

        features = adata.X.toarray()
        features = minmax_scale(features, axis=1)
        features = np.clip(features, 0, 1)
        features = torch.FloatTensor(features)

        slice_meta = adata.obs[['batch', 'layer']]
        slice_meta.columns = ['batch', 'celltype']
        slice_meta.loc[:, ['x', 'y']] = np.array(coords)

        features_list.append(features)
        edge_index_list.append(edge_index)
        spatial_coords_list.append(coords)
        sample_names_list.append(adata.var_names)
        slice_meta_list.append(slice_meta)

    return features_list, edge_index_list, spatial_coords_list, sample_names_list, slice_meta_list, mask, final_genes


def main():
    SLICE_IDS = ['151507', '151508', '151509', '151510']
    DATA_DIR = "../../../Data/DLPFC/origin"
    NUM_TRIALS = 10
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("../res", exist_ok=True)

    time_usage = []
    mem_usage = []
    gpu_mem_usage = []

    for trial in range(NUM_TRIALS):
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        set_seeds(42)

        (features_list,
         edge_index_list,
         spatial_coords_list,
         sample_names_list,
         slice_meta_list,
         mask,
         gene_names) = load_slice_data(SLICE_IDS, DATA_DIR)
        slices_meta = pd.concat(slice_meta_list)
        if trial == 0:
            slices_meta.to_csv("../res/meta_file.csv", index=True)

        process = psutil.Process(os.getpid())
        start_time = time.time()
        os.makedirs(f"../res/{trial}", exist_ok=True)

        in_dim = features_list[0].shape[1]
        pn_pairs_embeddings_list = train_gae(
            features_list=features_list,
            edge_index_list=edge_index_list,
            device=DEVICE,
            in_dim=in_dim,
            epochs=20,
            save_loss_path=None
        )

        pos_pairs_list, neg_pairs_list = build_pos_neg_pairs(
            spatial_coords_list=spatial_coords_list,
            embeddings_list=pn_pairs_embeddings_list,
            device=DEVICE,
            pos_dist_thr=0.05,
            neg_dist_thr=0.3,
            if_clust=True,
            num_pairs=40
        )

        final_embeddings, xbar_list = train_model_per_slice_batch(
            features_list=features_list,
            edge_index_list=edge_index_list,
            pos_pairs_list=pos_pairs_list,
            neg_pairs_list=neg_pairs_list,
            slice_num=4,
            device=DEVICE,
            out_dim=40,
            epochs=40,
            lr=1e-4,
            rv_lambda=0.1,
            save_loss_path=f'../res/{trial}/loss.csv',
            mask=mask,
            return_xbar=True
        )

        emb_col = [f'emb_{i}' for i in range(final_embeddings.shape[1])]
        pd.DataFrame(final_embeddings, index=slices_meta.index, columns=emb_col).to_csv(f'../res/{trial}/emb.csv')

        elapsed_time = time.time() - start_time
        cpu_mem_peak = process.memory_info().rss / (1024 ** 3)
        if DEVICE == "cuda":
            gpu_mem_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        else:
            gpu_mem_peak = 0.0

        time_usage.append(elapsed_time)
        mem_usage.append(cpu_mem_peak)
        gpu_mem_usage.append(gpu_mem_peak)

        umap_coo = umap.UMAP().fit_transform(final_embeddings)
        pd.DataFrame(umap_coo, index=slices_meta.index, columns=['x', 'y']).to_csv(f'../res/{trial}/umap_coo.csv')

        for meta_df, xbar, slice_name in zip(slice_meta_list, xbar_list, SLICE_IDS):
            xbar_df = pd.DataFrame(xbar, index=meta_df.index, columns=gene_names)
            xbar_df.to_csv(f'../res/{trial}/xbar_{slice_name}.csv')

        print(f"Trial {trial} finished")

    usage_df = pd.DataFrame({
        'trial': list(range(NUM_TRIALS)),
        'time_sec': time_usage,
        'cpu_mem_gb': mem_usage,
        'gpu_mem_gb': gpu_mem_usage
    })
    usage_df.to_csv('../res/res_usage.csv', index=False)


if __name__ == "__main__":
    main()