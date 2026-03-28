import os
import sys
# os.environ['R_HOME'] = '/home_nfs/xianjun.ma/miniconda3/envs/rdecov/lib/R'
# os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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
import umap.umap_ as umap
from STID_package.model_utils import train_gae, train_model_mini_batch
from STID_package.utils import set_seeds, build_pos_neg_pairs


def load_mouse_ob_data(data_dir, radius=0.01):

    slide_expression = pd.read_csv(os.path.join(data_dir, 'SlideV2_mat.csv'), index_col=0).values
    slide_expression = minmax_scale(slide_expression, axis=1)
    expressed_cells_per_gene = np.sum(slide_expression > 0, axis=0)
    n = 6000
    mask_slide = expressed_cells_per_gene > n
    slide_nonzero_ratio = np.count_nonzero(slide_expression) / slide_expression.size
    slide_coords = pd.read_csv(os.path.join(data_dir, 'SlideV2_coord.csv'), index_col=0).values
    slide_metadata = pd.read_csv(os.path.join(data_dir, 'SlideV2_meta.csv'), index_col=0)
    slide_metadata[['x', 'y']] = slide_coords
    slide_coords = slide_coords / np.max(slide_coords)
    slide_adjacency = radius_neighbors_graph(slide_coords, radius=radius, include_self=False)
    slide_edge_index = torch.LongTensor(np.asarray(slide_adjacency.nonzero()))

    bgi_expression = pd.read_csv(os.path.join(data_dir, 'BGI_mat.csv'), index_col=0).values
    bgi_nonzero_ratio = np.count_nonzero(bgi_expression) / bgi_expression.size
    sparsify_ratio = 1.0 - slide_nonzero_ratio / bgi_nonzero_ratio
    for i in range(bgi_expression.shape[0]):
        row = bgi_expression[i]
        nonzero_indices = np.nonzero(row)[0]
        if len(nonzero_indices) > 0:
            sorted_indices = nonzero_indices[np.argsort(row[nonzero_indices])]
            num_to_zero_out = round(len(sorted_indices) * sparsify_ratio)
            num_to_zero_out = min(num_to_zero_out, len(sorted_indices))
            if num_to_zero_out > 0:
                row[sorted_indices[:num_to_zero_out]] = 0
    bgi_expression = minmax_scale(bgi_expression, axis=1)
    expressed_cells_per_gene = np.sum(bgi_expression > 0, axis=0)
    n = 3000
    mask_bgi = expressed_cells_per_gene > n
    bgi_coords = pd.read_csv(os.path.join(data_dir, 'BGI_coord.csv'), index_col=0).values
    bgi_metadata = pd.read_csv(os.path.join(data_dir, 'BGI_meta.csv'), index_col=0)
    bgi_metadata[['x', 'y']] = bgi_coords
    bgi_coords = bgi_coords / np.max(bgi_coords)
    bgi_adjacency = radius_neighbors_graph(bgi_coords, radius=radius, include_self=False)
    bgi_edge_index = torch.LongTensor(np.asarray(bgi_adjacency.nonzero()))

    features_list = [torch.FloatTensor(slide_expression),torch.FloatTensor(bgi_expression)]
    edge_index_list = [slide_edge_index, bgi_edge_index]
    spatial_coords_list = [slide_coords, bgi_coords]
    slice_meta_list = [slide_metadata, bgi_metadata]

    mask = np.logical_or(mask_slide, mask_bgi)
    mask = torch.BoolTensor(mask)
    print(mask.sum())

    return features_list, edge_index_list, spatial_coords_list, slice_meta_list, mask


def main():

    NUM_TRIALS = 1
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
         slice_meta_list,
         mask) = load_mouse_ob_data(data_dir="../../../Data/Mouse OB/35um")
        slices_meta = pd.concat(slice_meta_list)
        if trial == 0:
            slices_meta.to_csv("../res/meta_file.csv", index=True)

        process = psutil.Process(os.getpid())
        start_time = time.time()
        os.makedirs(f"../res/{trial}", exist_ok=True)

        in_dim = features_list[0].shape[1]
        init_embeddings_list = train_gae(
            features_list=features_list,
            edge_index_list=edge_index_list,
            device=DEVICE,
            in_dim=in_dim,
            epochs=20,
            save_loss_path=f'../res/{trial}/loss_pre.csv'
        )

        pos_pairs_list, neg_pairs_list = build_pos_neg_pairs(
            spatial_coords_list=spatial_coords_list,
            embeddings_list=init_embeddings_list,
            device='cpu',
            num_pairs=20,
            pos_dist_thr=0.025,
            neg_dist_thr=0.25,
            if_clust=True
        )

        final_embeddings = train_model_mini_batch(
            features_list=features_list,
            edge_index_list=edge_index_list,
            pos_pairs_list=pos_pairs_list,
            neg_pairs_list=neg_pairs_list,
            device=DEVICE,
            mask=mask,
            out_dim=40,
            epochs=40,
            lr=1e-5,
            rv_lambda=0.1,
            batch_size=1024,
            save_loss_path=f'../res/{trial}/loss.csv'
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

    usage_dict = {
        'trial': list(range(NUM_TRIALS)),
        'time_sec': time_usage,
        'cpu_mem_gb': mem_usage,
        'gpu_mem_gb': gpu_mem_usage
    }
    usage_df = pd.DataFrame({key: pd.Series(value) for key, value in usage_dict.items()})
    usage_df.to_csv('../res/res_usage.csv', index=False)

if __name__ == "__main__":
    main()
