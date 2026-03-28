from scipy.spatial.distance import cdist
import numpy as np
import random
import torch
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import normalize
import ot
import umap.umap_ as umap


def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def perform_mclust_clustering(data, model_type='EEE', random_seed=42):
    import rpy2.robjects as robjects
    robjects.r.library("mclust")
    from rpy2.robjects import numpy2ri
    numpy2ri.activate()
    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    rmclust = robjects.r['Mclust']
    res = rmclust(numpy2ri.numpy2rpy(data), n=10, modelNames=model_type)
    cluster_labels = np.array(res[-2], dtype=int)
    numpy2ri.deactivate()
    return cluster_labels


def build_pos_neg_pairs(spatial_coords_list,
                        embeddings_list,
                        device,
                        num_pairs=20,
                        pos_dist_thr=0.025,
                        neg_dist_thr=0.4,
                        if_clust=True,
                        pos_sim_thr=0.1,
                        neg_sim_thr=0.4):
    pos_pairs_list = []
    neg_pairs_list = []

    # 添加统计变量
    total_pos_candidates = 0
    total_neg_candidates = 0
    total_nodes = 0
    pos_zero_count = 0  # 正候选为0的节点数
    neg_zero_count = 0  # 负候选为0的节点数

    if if_clust:
        label_list = []
        for init_embeddings in embeddings_list:
            label_list.append(perform_mclust_clustering(init_embeddings))

        for idx, (coords, labels) in enumerate(zip(spatial_coords_list, label_list)):
            coord_dist = cdist(coords, coords, metric='euclidean')
            coord_dist = coord_dist / np.max(coord_dist)
            label_match = labels[:, None] == labels[None, :]
            close_mask = (coord_dist < pos_dist_thr) & label_match
            np.fill_diagonal(close_mask, False)
            far_mask = (coord_dist > neg_dist_thr) & (~label_match)

            n_nodes = coords.shape[0]
            pos_pairs = np.full((n_nodes, num_pairs), -1, dtype=int)
            neg_pairs = np.full((n_nodes, num_pairs), -1, dtype=int)

            # 当前图的统计
            graph_pos_candidates = 0
            graph_neg_candidates = 0
            graph_pos_zero = 0
            graph_neg_zero = 0

            for i in range(n_nodes):
                pos_candidates = np.argwhere(close_mask[i]).flatten()
                neg_candidates = np.argwhere(far_mask[i]).flatten()

                # 统计候选数
                graph_pos_candidates += len(pos_candidates)
                graph_neg_candidates += len(neg_candidates)

                # 统计候选为0的情况
                if len(pos_candidates) == 0:
                    graph_pos_zero += 1
                if len(neg_candidates) == 0:
                    graph_neg_zero += 1

                if len(pos_candidates) == 0:
                    pos_selected = np.full(num_pairs, i)
                elif len(pos_candidates) < num_pairs:
                    pos_selected = np.random.choice(pos_candidates, size=num_pairs, replace=True)
                else:
                    pos_selected = np.random.choice(pos_candidates, size=num_pairs, replace=False)
                pos_pairs[i] = pos_selected

                if len(neg_candidates) < num_pairs:
                    neg_selected = np.random.choice(neg_candidates, size=num_pairs, replace=True)
                else:
                    neg_selected = np.random.choice(neg_candidates, size=num_pairs, replace=False)
                neg_pairs[i] = neg_selected

            # 累加到总统计
            total_pos_candidates += graph_pos_candidates
            total_neg_candidates += graph_neg_candidates
            total_nodes += n_nodes
            pos_zero_count += graph_pos_zero
            neg_zero_count += graph_neg_zero

            # 打印当前图的统计信息
            avg_pos_per_node_graph = graph_pos_candidates / n_nodes if n_nodes > 0 else 0
            avg_neg_per_node_graph = graph_neg_candidates / n_nodes if n_nodes > 0 else 0
            print(f"图{idx + 1}(聚类模式): {n_nodes}个节点")
            print(f"  平均每个节点: {avg_pos_per_node_graph:.2f} 个正候选，{avg_neg_per_node_graph:.2f} 个负候选")
            print(f"  正候选为0的节点: {graph_pos_zero}个 ({graph_pos_zero / n_nodes * 100:.1f}%)")
            print(f"  负候选为0的节点: {graph_neg_zero}个 ({graph_neg_zero / n_nodes * 100:.1f}%)")

            pos_pairs = torch.tensor(pos_pairs, device=device, dtype=torch.long)
            neg_pairs = torch.tensor(neg_pairs, device=device, dtype=torch.long)
            pos_pairs_list.append(pos_pairs)
            neg_pairs_list.append(neg_pairs)

    else:
        for idx, (coords, emb) in enumerate(zip(spatial_coords_list, embeddings_list)):
            coord_dist = cdist(coords, coords, metric='euclidean')
            coord_dist = coord_dist / np.max(coord_dist)
            embed_dist = cdist(emb, emb, metric='euclidean')
            embed_dist = embed_dist / np.max(embed_dist)

            close_mask = (coord_dist < pos_dist_thr) & (embed_dist < pos_sim_thr)
            np.fill_diagonal(close_mask, False)
            far_mask = (coord_dist > neg_dist_thr) & (embed_dist > neg_sim_thr)

            n_nodes = coords.shape[0]
            pos_pairs = np.full((n_nodes, num_pairs), -1, dtype=int)
            neg_pairs = np.full((n_nodes, num_pairs), -1, dtype=int)

            # 当前图的统计
            graph_pos_candidates = 0
            graph_neg_candidates = 0
            graph_pos_zero = 0
            graph_neg_zero = 0

            for i in range(n_nodes):
                pos_candidates = np.argwhere(close_mask[i]).flatten()
                neg_candidates = np.argwhere(far_mask[i]).flatten()

                # 统计候选数
                graph_pos_candidates += len(pos_candidates)
                graph_neg_candidates += len(neg_candidates)

                # 统计候选为0的情况
                if len(pos_candidates) == 0:
                    graph_pos_zero += 1
                if len(neg_candidates) == 0:
                    graph_neg_zero += 1

                if len(pos_candidates) == 0:
                    pos_selected = np.full(num_pairs, i)
                elif len(pos_candidates) < num_pairs:
                    pos_selected = np.random.choice(pos_candidates, size=num_pairs, replace=True)
                else:
                    pos_selected = np.random.choice(pos_candidates, size=num_pairs, replace=False)
                pos_pairs[i] = pos_selected

                if len(neg_candidates) < num_pairs:
                    neg_selected = np.random.choice(neg_candidates, size=num_pairs, replace=True)
                else:
                    neg_selected = np.random.choice(neg_candidates, size=num_pairs, replace=False)
                neg_pairs[i] = neg_selected

            # 累加到总统计
            total_pos_candidates += graph_pos_candidates
            total_neg_candidates += graph_neg_candidates
            total_nodes += n_nodes
            pos_zero_count += graph_pos_zero
            neg_zero_count += graph_neg_zero

            # 打印当前图的统计信息
            avg_pos_per_node_graph = graph_pos_candidates / n_nodes if n_nodes > 0 else 0
            avg_neg_per_node_graph = graph_neg_candidates / n_nodes if n_nodes > 0 else 0
            print(f"图{idx + 1}(距离模式): {n_nodes}个节点")
            print(f"  平均每个节点: {avg_pos_per_node_graph:.2f} 个正候选，{avg_neg_per_node_graph:.2f} 个负候选")
            print(f"  正候选为0的节点: {graph_pos_zero}个 ({graph_pos_zero / n_nodes * 100:.1f}%)")
            print(f"  负候选为0的节点: {graph_neg_zero}个 ({graph_neg_zero / n_nodes * 100:.1f}%)")

            pos_pairs = torch.tensor(pos_pairs, device=device, dtype=torch.long)
            neg_pairs = torch.tensor(neg_pairs, device=device, dtype=torch.long)
            pos_pairs_list.append(pos_pairs)
            neg_pairs_list.append(neg_pairs)

    return pos_pairs_list, neg_pairs_list


def calculate_T(X_st, X_sc, D_st, D_sc, device):
    C1 = pairwise_distances(D_sc, metric='sqeuclidean')
    C2 = pairwise_distances(D_st, metric='sqeuclidean')
    M = pairwise_distances(X_sc, X_st, metric='cosine')
    C1 = C1 / np.max(C1)
    C2 = C2 / np.max(C2)
    M = torch.FloatTensor(M).to(device)
    C1 = torch.FloatTensor(C1).to(device)
    C2 = torch.FloatTensor(C2).to(device)
    T, log_output = ot.gromov.BAPG_fused_gromov_wasserstein(M=M, C1=C1, C2=C2, log=True)
    T = T.cpu().numpy()
    T = normalize(T, norm='l1', axis=1)
    row_max = T.max(axis=1)
    thresholds = row_max * 0.1
    for i in range(T.shape[0]):
        mask = T[i] < thresholds[i]
        T[i, mask] = 0
    T = normalize(T, norm='l1', axis=1)
    return T


def build_edges_from_T_matrix(T, known_points, top_k=5, exclude_self=True):
    N = T.shape[0]
    D_known = cdist(known_points, known_points, metric='euclidean')
    # E[i,k] = sum_j sum_l T[i,j] * D_known[j,l] * T[k,l]
    expected_distances = T @ D_known @ T.T
    edges = set()
    for i in range(N):
        distances = expected_distances[i].copy()
        if exclude_self:
            distances[i] = np.inf
        nearest_indices = np.argpartition(distances, top_k)[:top_k]
        for neighbor in nearest_indices:
            edges.add((i, neighbor))
    return np.array(list(edges))


def build_edges_per_group(st_emb, sc_emb, st_coo, device, n_groups=10, top_k=5):
    umap_coo_st = umap.UMAP().fit_transform(st_emb)
    umap_coo_sc = umap.UMAP().fit_transform(sc_emb)
    st_len = st_emb.shape[0]
    sc_len = sc_emb.shape[0]
    st_idx = np.arange(st_len)
    sc_idx = np.arange(sc_len)
    np.random.shuffle(st_idx)
    np.random.shuffle(sc_idx)
    st_idx_list = np.array_split(st_idx, n_groups)
    sc_idx_list = np.array_split(sc_idx, n_groups)

    all_edge_indices = []
    for i, (st_use_idx, sc_use_idx) in enumerate(zip(st_idx_list, sc_idx_list)):
        print(f"Processing group {i + 1}/{n_groups}")
        T = calculate_T(
            st_emb[st_use_idx],
            sc_emb[sc_use_idx],
            umap_coo_st[st_use_idx],
            umap_coo_sc[sc_use_idx],
            device=device,
        )
        sc_edges_i = build_edges_from_T_matrix(T, st_coo[st_use_idx], top_k=top_k)
        u_global = sc_use_idx[sc_edges_i[:, 0]]
        v_global = sc_use_idx[sc_edges_i[:, 1]]
        sc_edges_i = np.stack([u_global, v_global], axis=0)
        all_edge_indices.append(sc_edges_i)
    sc_edge = np.concatenate(all_edge_indices, axis=1)
    return sc_edge


def build_pos_neg_pairs_abl(spatial_coords_list, device, num_pairs=20, pos_dist_thr=0.025, neg_dist_thr=0.4):
    pos_pairs_list = []
    neg_pairs_list = []

    # 添加统计变量
    total_pos_candidates = 0
    total_neg_candidates = 0
    total_nodes = 0
    pos_zero_count = 0  # 正候选为0的节点数
    neg_zero_count = 0  # 负候选为0的节点数

    for idx, coords in enumerate(spatial_coords_list):
        coord_dist = cdist(coords, coords, metric='euclidean')
        coord_dist = coord_dist / np.max(coord_dist)

        close_mask = (coord_dist < pos_dist_thr)
        np.fill_diagonal(close_mask, False)
        far_mask = (coord_dist > neg_dist_thr)

        n_nodes = coords.shape[0]
        pos_pairs = np.full((n_nodes, num_pairs), -1, dtype=int)
        neg_pairs = np.full((n_nodes, num_pairs), -1, dtype=int)

        # 当前图的统计
        graph_pos_candidates = 0
        graph_neg_candidates = 0
        graph_pos_zero = 0
        graph_neg_zero = 0

        for i in range(n_nodes):
            pos_candidates = np.argwhere(close_mask[i]).flatten()
            neg_candidates = np.argwhere(far_mask[i]).flatten()

            # 统计候选数
            graph_pos_candidates += len(pos_candidates)
            graph_neg_candidates += len(neg_candidates)

            # 统计候选为0的情况
            if len(pos_candidates) == 0:
                graph_pos_zero += 1
            if len(neg_candidates) == 0:
                graph_neg_zero += 1

            if len(pos_candidates) == 0:
                pos_selected = np.full(num_pairs, i)
            elif len(pos_candidates) < num_pairs:
                pos_selected = np.random.choice(pos_candidates, size=num_pairs, replace=True)
            else:
                pos_selected = np.random.choice(pos_candidates, size=num_pairs, replace=False)
            pos_pairs[i] = pos_selected

            if len(neg_candidates) < num_pairs:
                neg_selected = np.random.choice(neg_candidates, size=num_pairs, replace=True)
            else:
                neg_selected = np.random.choice(neg_candidates, size=num_pairs, replace=False)
            neg_pairs[i] = neg_selected

        # 累加到总统计
        total_pos_candidates += graph_pos_candidates
        total_neg_candidates += graph_neg_candidates
        total_nodes += n_nodes
        pos_zero_count += graph_pos_zero
        neg_zero_count += graph_neg_zero

        # 打印当前图的统计信息
        avg_pos_per_node_graph = graph_pos_candidates / n_nodes if n_nodes > 0 else 0
        avg_neg_per_node_graph = graph_neg_candidates / n_nodes if n_nodes > 0 else 0
        print(f"图{idx + 1}(距离模式): {n_nodes}个节点")
        print(f"  平均每个节点: {avg_pos_per_node_graph:.2f} 个正候选，{avg_neg_per_node_graph:.2f} 个负候选")
        print(f"  正候选为0的节点: {graph_pos_zero}个 ({graph_pos_zero / n_nodes * 100:.1f}%)")
        print(f"  负候选为0的节点: {graph_neg_zero}个 ({graph_neg_zero / n_nodes * 100:.1f}%)")

        pos_pairs = torch.tensor(pos_pairs, device=device, dtype=torch.long)
        neg_pairs = torch.tensor(neg_pairs, device=device, dtype=torch.long)
        pos_pairs_list.append(pos_pairs)
        neg_pairs_list.append(neg_pairs)

    return pos_pairs_list, neg_pairs_list
