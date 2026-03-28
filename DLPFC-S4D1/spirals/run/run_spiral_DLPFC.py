if __name__ == '__main__':
    import sys
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    pid = os.getpid()
    os.sched_setaffinity(pid, {8,9,10,11,12,13,14,15})
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    project_root = os.path.abspath(os.path.join(script_dir, '../../..'))
    sys.path.append(project_root)
    import numpy as np
    import argparse

    import pandas as pd
    from sklearn.decomposition import PCA
    from operator import itemgetter
    import random
    import matplotlib.pyplot as plt
    import umap.umap_ as umap
    import time
    import torch
    import psutil
    import gc

    from spiral.main import SPIRAL_integration
    from spiral.layers import *
    from spiral.utils import *
    from spiral.CoordAlignment import CoordAlignment

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    sample_name = np.array(
        [151507, 151508, 151509, 151510, 151669, 151670, 151671, 151672, 151673, 151674, 151675, 151676])
    samples = sample_name[0:4]
    SEP = ','
    net_cate = '_KNN_'
    rad = 150
    knn = 6

    N_WALKS = knn
    WALK_LEN = 1
    N_WALK_LEN = knn
    NUM_NEG = knn

    feat_file = []
    edge_file = []
    meta_file = []
    coord_file = []
    flags = ''
    flags1 = str(samples[0])
    for i in range(1, len(samples)):
        flags1 = flags1 + '-' + str(samples[i])
    for i in range(len(samples)):
        feat_file.append("../gtt_input_scanpy/" + flags1 + '_' + str(samples[i]) + "_features-1.txt")
        edge_file.append("../gtt_input_scanpy/" + flags1 + '_' + str(samples[i]) + "_edge_KNN_" + str(knn) + ".csv")
        meta_file.append("../gtt_input_scanpy/" + flags1 + '_' + str(samples[i]) + "_label-1.txt")
        coord_file.append("../gtt_input_scanpy/" + flags1 + '_' + str(samples[i]) + "_positions-1.txt")
        flags = flags + '_' + str(samples[i])
    N = pd.read_csv(feat_file[0], header=0, index_col=0).shape[1]
    if (len(samples) == 2):
        M = 1
    else:
        M = len(samples)

    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=42, help='The seed of initialization.')
    parser.add_argument('--AEdims', type=list, default=[N, [512], 32], help='Dim of encoder.')
    parser.add_argument('--AEdimsR', type=list, default=[32, [512], N], help='Dim of decoder.')
    parser.add_argument('--GSdims', type=list, default=[512, 32], help='Dim of GraphSAGE.')
    parser.add_argument('--zdim', type=int, default=32, help='Dim of embedding.')
    parser.add_argument('--znoise_dim', type=int, default=4, help='Dim of noise embedding.')
    parser.add_argument('--CLdims', type=list, default=[4, [], M], help='Dim of classifier.')
    parser.add_argument('--DIdims', type=list, default=[28, [32, 16], M], help='Dim of discriminator.')
    parser.add_argument('--beta', type=float, default=1.0, help='weight of GraphSAGE.')
    parser.add_argument('--agg_class', type=str, default=MeanAggregator, help='Function of aggregator.')
    parser.add_argument('--num_samples', type=str, default=knn, help='number of neighbors to sample.')

    parser.add_argument('--N_WALKS', type=int, default=N_WALKS,
                        help='number of walks of random work for postive pairs.')
    parser.add_argument('--WALK_LEN', type=int, default=WALK_LEN, help='walk length of random work for postive pairs.')
    parser.add_argument('--N_WALK_LEN', type=int, default=N_WALK_LEN,
                        help='number of walks of random work for negative pairs.')
    parser.add_argument('--NUM_NEG', type=int, default=NUM_NEG, help='number of negative pairs.')

    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs to train.')
    parser.add_argument('--batch_size', type=int, default=512,
                        help='Size of batches to train.')  ####512 for withon donor;1024 for across donor###
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate.')
    parser.add_argument('--weight_decay', type=float, default=5e-4, help='Weight decay.')
    parser.add_argument('--alpha1', type=float, default=N, help='Weight of decoder loss.')
    parser.add_argument('--alpha2', type=float, default=1, help='Weight of GraphSAGE loss.')
    parser.add_argument('--alpha3', type=float, default=1, help='Weight of classifier loss.')
    parser.add_argument('--alpha4', type=float, default=1, help='Weight of discriminator loss.')
    parser.add_argument('--lamda', type=float, default=1, help='Weight of GRL.')
    parser.add_argument('--Q', type=float, default=10, help='Weight negative loss for sage losss.')

    params, unknown = parser.parse_known_args()

    time_usage = []
    mem_usage = []
    gpu_mem_usage = []
    for trail in range(10):
        gc.collect()
        start_cpu_time = time.process_time()
        process = psutil.Process(os.getpid())
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        os.makedirs(f'../res/{trail}/gtt_output', exist_ok=True)

        SPII = SPIRAL_integration(params, feat_file, edge_file, meta_file)
        SPII.train()
        torch.save(SPII.model.state_dict(),f'../res/{trail}/gtt_output/state_dict.pt')

        SPII.model.eval()
        all_idx = np.arange(SPII.feat.shape[0])
        all_layer, all_mapping = layer_map(all_idx.tolist(), SPII.adj, len(SPII.params.GSdims))
        all_rows = SPII.adj.tolil().rows[all_layer[0]]
        all_feature = torch.Tensor(SPII.feat.iloc[all_layer[0], :].values).float().cuda()
        all_embed, ae_out, clas_out, disc_out = SPII.model(all_feature, all_layer, all_mapping, all_rows, SPII.params.lamda,
                                                           SPII.de_act, SPII.cl_act)
        [ae_embed, gs_embed, embed] = all_embed
        [x_bar, x] = ae_out
        embed = embed.cpu().detach()
        names = ['GTT_' + str(i) for i in range(embed.shape[1])]
        embed1 = pd.DataFrame(np.array(embed), index=SPII.feat.index, columns=names)

        embed_file = f'../res/{trail}/gtt_output/emb.csv'
        embed1.to_csv(embed_file)

        time_usage.append(time.process_time() - start_cpu_time)
        mem_usage.append(process.memory_info().rss / 1024 / 1024 / 1024)
        max_memory_allocated = torch.cuda.max_memory_allocated('cuda') / 1024 / 1024 / 1024
        gpu_mem_usage.append(max_memory_allocated)

        meta = SPII.meta.values

        embed_new = torch.cat(
            (torch.zeros((embed.shape[0], SPII.params.znoise_dim)), embed[:, SPII.params.znoise_dim:]),
            dim=1)
        xbar_new = np.array(SPII.model.agc.ae.de(embed_new.cuda(), nn.Sigmoid())[1].cpu().detach())
        xbar_new1 = pd.DataFrame(xbar_new, index=SPII.feat.index, columns=SPII.feat.columns)
        os.makedirs(f'../xbar/{trail}/', exist_ok=True)
        # xbar_new1.to_csv(f'../res/{trail}/gtt_output/mat_correct.csv')
        xbar_new1.to_csv(f'../xbar/{trail}/mat_correct.csv')


        # meta = SPII.meta.values
        #
        # import anndata
        # import scanpy as sc
        #
        # ann = anndata.AnnData(SPII.feat)
        # ann.obsm['spiral'] = embed1.iloc[:, SPII.params.znoise_dim:].values
        # sc.pp.neighbors(ann, use_rep='spiral')
        #
        # n_clust = 7
        #
        # ann = mclust_R(ann, used_obsm='spiral', num_cluster=n_clust)
        #
        # ann.obs['batch'] = SPII.meta.loc[:, 'batch'].values
        # ub = np.unique(ann.obs['batch'])
        # sc.tl.umap(ann)
        # coord = pd.read_csv(coord_file[0], header=0, index_col=0)
        # for i in np.arange(1, len(samples)):
        #     coord = pd.concat((coord, pd.read_csv(coord_file[i], header=0, index_col=0)))
        #
        # coord.columns = ['y', 'x']
        # ann.obsm['spatial'] = coord.loc[ann.obs_names, :].values
        # cluster_file = f'../res/{trail}/gtt_output/mclust.csv'
        # pd.DataFrame(ann.obs['mclust']).to_csv(cluster_file)
        #
        # from spiral.utils import refine
        # from sklearn.metrics.pairwise import euclidean_distances
        #
        # ann.obs['SPIRAL'] = ann.obs['mclust']
        # ann.obs['SPIRAL_refine'] = ann.obs['SPIRAL']
        # ub = np.unique(ann.obs['batch'])
        # for i in range(len(ub)):
        #     idx = np.where(ann.obs['batch'] == ub[i])[0]
        #     ann1 = ann[idx, :]
        #     sample_id = ann1.obs_names
        #     pred = ann1.obs['SPIRAL']
        #     dis = euclidean_distances(ann1.obsm['spatial'], ann1.obsm['spatial'])
        #     refined_pred = refine(sample_id, pred, dis, num_nbs=knn)
        #     ann.obs.iloc[idx, ann.obs.columns.get_loc('SPIRAL_refine')] = refined_pred
        #
        # cluster_file_save = f'../res/{trail}/gtt_output/mclust_modify.csv'
        # pd.DataFrame(ann.obs['SPIRAL_refine']).to_csv(cluster_file_save)
        #
        # clust_cate = 'louvain'
        # input_file = [meta_file, coord_file, embed_file, cluster_file]
        # os.makedirs(f'../res/{trail}/gtt_output/SPIRAL_alignment', exist_ok=True)
        # ub = samples
        #
        # alpha = 0.5
        # types = "weighted_mean"
        # R_dirs = None
        # os.makedirs(f'../res/{trail}/gtt_output/SPIRAL_alignment/temp', exist_ok=True)
        # output_dirs = f'../res/{trail}/gtt_output/SPIRAL_alignment/temp'
        # CA = CoordAlignment(input_file=input_file, output_dirs=output_dirs, ub=ub, flags=flags, clust_cate=clust_cate,
        #                     R_dirs=R_dirs, alpha=alpha, types=types)
        # New_Coord = CA.New_Coord
        # New_Coord.to_csv(f'../res/{trail}/gtt_output/SPIRAL_alignment/coo_modify.csv')
    pd.DataFrame({'time': time_usage, 'mem': mem_usage, 'gpu_mem': gpu_mem_usage}).to_csv(f'../res/res_usage.csv')




