import numpy as np
import pandas as pd
import random
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.nn.models import GAT
from torch_geometric.loader import NeighborLoader
from STID_package.models import Decoder, SAGEModel, Classifier, ReverseLayerF, PredictionModel, GCNModel, DualChannelSAGEEncoder, GATv2Model
import gc


def train_gae(
    features_list,
    edge_index_list,
    device,
    in_dim,
    hidden_dim=512,
    out_dim=32,
    num_layers=2,
    lr=1e-3,
    epochs=20,
    save_loss_path=None,
):
    encoder = GAT(
        in_channels=in_dim,
        hidden_channels=hidden_dim,
        out_channels=out_dim,
        num_layers=num_layers,
    ).to(device)
    decoder = Decoder(input_dim=out_dim, hidden_dim=hidden_dim, output_dim=in_dim).to(device)
    en_opt = Adam(encoder.parameters(), lr=lr)
    de_opt = Adam(decoder.parameters(), lr=lr)
    loss_his = {'bce':[]}
    embeddings_list = []
    for epoch in range(epochs):
        epoch_losses = []
        for features, edge_index in zip(features_list, edge_index_list):
            data = Data(x=features, edge_index=edge_index).to(device)
            emb = encoder(data.x, data.edge_index)
            recon = torch.sigmoid(decoder(emb))
            loss = F.binary_cross_entropy(recon, data.x)
            en_opt.zero_grad()
            de_opt.zero_grad()
            loss.backward()
            en_opt.step()
            de_opt.step()
            epoch_losses.append(loss.item())
            if epoch == epochs - 1:
                with torch.no_grad():
                    emb = encoder(data.x, data.edge_index)
                    embeddings_list.append(emb.cpu().numpy())
        avg_loss = np.mean(epoch_losses)
        loss_his['bce'].append(avg_loss)
    if save_loss_path:
        loss_df = pd.DataFrame({key: pd.Series(value) for key, value in loss_his.items()})
        loss_df.to_csv(save_loss_path)
    print("Pre embeddings finished")

    vars_to_clean = [var_name for var_name in locals().keys()
                     if var_name != 'embeddings_list']
    for var_name in vars_to_clean:
        del locals()[var_name]
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return embeddings_list


def train_model_per_slice_batch(
    features_list,
    edge_index_list,
    pos_pairs_list,
    neg_pairs_list,
    slice_num,
    device,
    mask,
    out_dim=40,
    epochs=40,
    lr=1e-4,
    rv_lambda=0.05,
    gcn_model='gcn',
    save_loss_path=None,
    sc_data=None,
    return_xbar=False
):
    in_dim = features_list[0].shape[1]
    batch_labels_list = [torch.full((x.size(0),), i, dtype=torch.long) for i, x in enumerate(features_list)]
    loss_his = {'bce': [],'kl': [],'ct': [],'gan1': []}
    co_en = DualChannelSAGEEncoder(in_channels=in_dim, hidden_channels=512, out_channels=out_dim, mask=mask, use_gcn=gcn_model, h_out=4).to(device)
    co_de = SAGEModel(in_channels=out_dim, hidden_channels=512, out_channels=in_dim).to(device)
    co_en_opt = Adam(co_en.parameters(), lr=lr)
    co_de_opt = Adam(co_de.parameters(), lr=lr)
    cla = Classifier(input_dim=out_dim, hidden_dim1=32, hidden_dim2=16, output_dim=slice_num).to(device)
    cla_opt = Adam(cla.parameters(), lr=1e-3)
    embeddings_list = []
    xbar_list = []

    for ep in range(epochs):
        print(f'train epoch {ep + 1}')
        for slice_idx in range(slice_num):
            x = features_list[slice_idx].to(device)
            edge_index = edge_index_list[slice_idx].to(device)
            batch_label = batch_labels_list[slice_idx].to(device)
            pair_col = ep % pos_pairs_list[slice_idx].shape[1]
            pos_idx = pos_pairs_list[slice_idx][:, pair_col]
            neg_idx = neg_pairs_list[slice_idx][:, pair_col]
            emb = co_en(x, edge_index)
            de_res = co_de(emb, edge_index)
            xbar = torch.sigmoid(de_res)
            bce_loss = F.binary_cross_entropy(xbar, x)

            q = F.softmax(x, dim=1)
            log_p = F.log_softmax(de_res, dim=1)
            kl_loss = F.kl_div(log_p, q, reduction='batchmean')

            cla_in = emb.detach()
            for _ in range(10):
                bl_res = cla(cla_in)
                loss_cla = F.cross_entropy(bl_res, batch_label)
                cla_opt.zero_grad()
                loss_cla.backward()
                if loss_cla.item() < 0.4:
                    break
                cla_opt.step()
            emb_rv = ReverseLayerF.apply(emb, rv_lambda)
            bl_res_rv = cla(emb_rv)
            gan1_loss = F.cross_entropy(bl_res_rv, batch_label)

            pos_sim = F.cosine_similarity(emb, emb[pos_idx], dim=1)
            neg_sim = F.cosine_similarity(emb, emb[neg_idx], dim=1)
            ct_loss = -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + torch.exp(neg_sim))).mean()

            total_loss = bce_loss + kl_loss + 4*ct_loss + gan1_loss
            co_en_opt.zero_grad()
            co_de_opt.zero_grad()
            total_loss.backward()
            co_en_opt.step()
            co_de_opt.step()
            loss_his['bce'].append(bce_loss.item())
            loss_his['kl'].append(kl_loss.item())
            loss_his['ct'].append(ct_loss.item())
            loss_his['gan1'].append(gan1_loss.item())

            if ep == epochs - 1:
                with torch.no_grad():
                    emb = co_en(x, edge_index)
                    embeddings_list.append(emb.cpu().numpy())
                    if return_xbar:
                        xbar = torch.sigmoid(co_de(emb, edge_index))
                        xbar_list.append(xbar.cpu().numpy())
    embeddings = np.concatenate(embeddings_list, axis=0)
    if save_loss_path:
        loss_df = pd.DataFrame({key: pd.Series(value) for key, value in loss_his.items()})
        loss_df.to_csv(save_loss_path)
    if sc_data:
        sc_fea = sc_data[0].to(device)
        sc_edge = sc_data[1].to(device)
        sc_emb = co_en(sc_fea, sc_edge).detach().cpu().numpy()
        st_emb = embeddings
        return st_emb, sc_emb
    else:
        if return_xbar:
            return embeddings, xbar_list
        else:
            return embeddings


def train_model_mini_batch(
    features_list,
    edge_index_list,
    pos_pairs_list,
    neg_pairs_list,
    device,
    mask,
    out_dim=40,
    epochs=40,
    lr=1e-4,
    rv_lambda=0.05,
    batch_size=1024,
    save_loss_path=None,
    sc_data=None,
):
    slice_num = len(features_list)
    in_dim = features_list[0].shape[1]
    batch_labels_list = [torch.full((x.size(0),), i, dtype=torch.long) for i, x in enumerate(features_list)]
    batch_labels = torch.cat(batch_labels_list, dim=0)
    offsets = torch.cumsum(torch.tensor([0] + [f.shape[0] for f in features_list[:-1]]), dim=0)
    all_features = torch.cat(features_list, dim=0)
    all_edge_index = torch.cat([
        edge_index + offset for edge_index, offset in zip(edge_index_list, offsets)
    ], dim=1)
    all_pos = torch.cat([
        pos_pairs + offset for pos_pairs, offset in zip(pos_pairs_list, offsets)
    ], dim=0)
    all_neg = torch.cat([
        neg_pairs + offset for neg_pairs, offset in zip(neg_pairs_list, offsets)
    ])
    loss_his = {'cla': [],'bce': [],'kl': [],'ct': [],'gan1': []}
    co_en = DualChannelSAGEEncoder(in_channels=in_dim, hidden_channels=512, out_channels=out_dim+10, mask=mask, ratio_times=3).to(device)
    co_de = SAGEModel(in_channels=out_dim+10, hidden_channels=512, out_channels=in_dim).to(device)
    co_en_opt = Adam(co_en.parameters(), lr=lr)
    co_de_opt = Adam(co_de.parameters(), lr=lr)
    cla = Classifier(input_dim=out_dim, hidden_dim1=32, hidden_dim2=16, output_dim=slice_num).to(device)
    cla_opt = Adam(cla.parameters(), lr=1e-3)
    data = Data(x=all_features, edge_index=all_edge_index)
    data.Blabel = batch_labels
    for epoch in range(epochs):
        print(f"Training epoch {epoch + 1}/{epochs}")

        pair_col = epoch % all_pos.shape[1]
        pos_idx = all_pos[:, pair_col]
        neg_idx = all_neg[:, pair_col]

        total_nodes = all_features.shape[0]
        node_indices = list(range(total_nodes))
        random.shuffle(node_indices)
        batche_idx_list = [
            node_indices[i:i + batch_size]
            for i in range(0, len(node_indices), batch_size)
        ]
        for batch_idx in batche_idx_list:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            batch_idx = torch.LongTensor(batch_idx)
            batch_length = len(batch_idx)
            pos_nodes = pos_idx[batch_idx]
            neg_nodes = neg_idx[batch_idx]
            triplet_nodes = torch.cat([batch_idx, pos_nodes, neg_nodes])
            neighbor_loader = NeighborLoader(
                data=data,
                num_neighbors=[4, 4],
                input_nodes=triplet_nodes,
                batch_size=len(triplet_nodes),
                shuffle=False
            )
            subgraph = next(iter(neighbor_loader)).to(device)

            for _ in range(1):
                emb = co_en(subgraph.x, subgraph.edge_index)
                de_res = co_de(emb, subgraph.edge_index)
                xbar = torch.sigmoid(de_res)
                bce_loss = F.binary_cross_entropy(xbar, subgraph.x)

                q = F.softmax(subgraph.x, dim=1)
                log_p = F.log_softmax(de_res, dim=1)
                kl_loss = F.kl_div(log_p, q, reduction='batchmean')

                target_emb = emb[:batch_length, :-10]
                pos_emb = emb[batch_length:2 * batch_length, :-10]
                neg_emb = emb[2 * batch_length:3 * batch_length, :-10]
                pos_sim = F.cosine_similarity(target_emb, pos_emb, dim=1)
                neg_sim = F.cosine_similarity(target_emb, neg_emb, dim=1)
                ct_loss = -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + torch.exp(neg_sim))).mean()

                total_loss = bce_loss + kl_loss + ct_loss

                co_en_opt.zero_grad()
                co_de_opt.zero_grad()
                total_loss.backward()
                co_en_opt.step()
                co_de_opt.step()

            co_en.eval()
            with torch.no_grad():
                all_emb = co_en(subgraph.x, subgraph.edge_index)
                cla_input = all_emb[:, :-10].detach()
            cla.train()
            for _ in range(50):
                bl_res = cla(cla_input)
                loss_cla = F.cross_entropy(bl_res, subgraph.Blabel)
                loss_his['cla'].append(loss_cla.item())
                if loss_cla.item() < 0.4:
                    break
                cla_opt.zero_grad()
                loss_cla.backward()
                cla_opt.step()
            co_en.train()

            for _ in range(1):
                emb = co_en(subgraph.x, subgraph.edge_index)
                emb_rv = ReverseLayerF.apply(emb[:, :-10], rv_lambda)
                bl_res_rv = cla(emb_rv)
                gan1_loss = F.cross_entropy(bl_res_rv, subgraph.Blabel)

                total_loss = gan1_loss

                co_en_opt.zero_grad()
                co_de_opt.zero_grad()
                total_loss.backward()
                co_en_opt.step()
                co_de_opt.step()
                loss_his['gan1'].append(gan1_loss.item())

            for _ in range(1):
                emb = co_en(subgraph.x, subgraph.edge_index)
                de_res = co_de(emb, subgraph.edge_index)
                xbar = torch.sigmoid(de_res)
                bce_loss = F.binary_cross_entropy(xbar, subgraph.x)

                q = F.softmax(subgraph.x, dim=1)
                log_p = F.log_softmax(de_res, dim=1)
                kl_loss = F.kl_div(log_p, q, reduction='batchmean')

                target_emb = emb[:batch_length, :-10]
                pos_emb = emb[batch_length:2 * batch_length, :-10]
                neg_emb = emb[2 * batch_length:3 * batch_length, :-10]
                pos_sim = F.cosine_similarity(target_emb, pos_emb, dim=1)
                neg_sim = F.cosine_similarity(target_emb, neg_emb, dim=1)
                ct_loss = -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + torch.exp(neg_sim))).mean()

                total_loss = bce_loss + kl_loss + ct_loss
                co_en_opt.zero_grad()
                co_de_opt.zero_grad()
                total_loss.backward()
                co_en_opt.step()
                co_de_opt.step()

    with torch.no_grad():
        co_en.eval()
        co_en.cpu()
        embeddings = co_en(data.x, data.edge_index).detach().numpy()[:, :-10]

    if save_loss_path:
        loss_df = pd.DataFrame({key: pd.Series(value) for key, value in loss_his.items()})
        loss_df.to_csv(save_loss_path)
    if sc_data:
        sc_fea = sc_data[0]
        sc_edge = sc_data[1]
        sc_emb = co_en(sc_fea, sc_edge).detach().numpy()
        st_emb = embeddings
        return st_emb, sc_emb
    else:
        return embeddings


def train_model_full_batch(
    features_list,
    edge_index_list,
    pos_pairs_list,
    neg_pairs_list,
    device,
    out_dim=128,
    epochs=100,
    lr=1e-4,
    rv_lambda=0.05,
    save_loss_path=None,
    sc_data=None
):
    slice_num = len(features_list)
    in_dim = features_list[0].shape[1]
    batch_labels_list = [torch.full((x.size(0),), i, dtype=torch.long) for i, x in enumerate(features_list)]
    batch_labels = torch.cat(batch_labels_list, dim=0).to(device)
    offsets = torch.cumsum(torch.tensor([0] + [f.shape[0] for f in features_list[:-1]]), dim=0)
    all_features = torch.cat(features_list, dim=0)
    all_edge_index = torch.cat([
        edge_index + offset for edge_index, offset in zip(edge_index_list, offsets)
    ], dim=1)
    all_pos = torch.cat([
        pos_pairs + offset for pos_pairs, offset in zip(pos_pairs_list, offsets)
    ], dim=0)
    all_neg = torch.cat([
        neg_pairs + offset for neg_pairs, offset in zip(neg_pairs_list, offsets)
    ])

    loss_his = {'bce': [],'kl': [],'ct': [],'gan1': []}
    co_en = SAGEModel(in_channels=in_dim, hidden_channels=512, out_channels=out_dim).to(device)
    co_de = SAGEModel(in_channels=out_dim, hidden_channels=512, out_channels=in_dim).to(device)
    co_en_opt = Adam(co_en.parameters(), lr=lr)
    co_de_opt = Adam(co_de.parameters(), lr=lr)
    cla = Classifier(input_dim=out_dim, hidden_dim1=32, hidden_dim2=16, output_dim=slice_num).to(device)
    cla_opt = Adam(cla.parameters(), lr=1e-3)
    data = Data(x=all_features, edge_index=all_edge_index).to(device)
    data.Blabel = batch_labels
    for epoch in range(epochs):
        print(f"Training epoch {epoch + 1}/{epochs}")
        pair_col = epoch % all_pos.shape[1]
        pos_idx = all_pos[:, pair_col]
        neg_idx = all_neg[:, pair_col]

        emb = co_en(data.x, data.edge_index)
        de_res = co_de(emb, data.edge_index)
        xbar = torch.sigmoid(de_res)
        bce_loss = F.binary_cross_entropy(xbar, data.x)

        q = F.softmax(data.x, dim=1)
        log_p = F.log_softmax(de_res, dim=1)
        kl_loss = F.kl_div(log_p, q, reduction='batchmean')
        cla_in = emb.detach()
        for _ in range(10):
            cla_out = cla(cla_in)
            loss_cla = F.cross_entropy(cla_out, data.Blabel)
            cla_opt.zero_grad()
            loss_cla.backward()
            cla_opt.step()

        emb_rv = ReverseLayerF.apply(emb, rv_lambda)
        bl_res_rv = cla(emb_rv)
        gan1_loss = F.cross_entropy(bl_res_rv, data.Blabel)

        pos_sim = F.cosine_similarity(emb, emb[pos_idx], dim=1)
        neg_sim = F.cosine_similarity(emb, emb[neg_idx], dim=1)
        ct_loss = -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + torch.exp(neg_sim))).mean()
        total_loss = bce_loss + kl_loss + 10*ct_loss + gan1_loss

        co_en_opt.zero_grad()
        co_de_opt.zero_grad()
        total_loss.backward()
        co_en_opt.step()
        co_de_opt.step()
        loss_his['bce'].append(bce_loss.item())
        loss_his['kl'].append(kl_loss.item())
        loss_his['ct'].append(ct_loss.item())
        loss_his['gan1'].append(gan1_loss.item())

    if save_loss_path:
        loss_df = pd.DataFrame({key: pd.Series(value) for key, value in loss_his.items()})
        loss_df.to_csv(save_loss_path)
    with torch.no_grad():
        embeddings = co_en(data.x, data.edge_index).cpu().numpy()
        if sc_data:
            sc_fea = sc_data[0].to(device)
            sc_edge = sc_data[1].to(device)
            sc_emb = co_en(sc_fea, sc_edge).cpu().numpy()
            st_emb = embeddings
            return st_emb, sc_emb
        else:
            return embeddings


def train_model_single_slice(
    features,
    edge_index,
    pos_pairs,
    neg_pairs,
    device,
    out_dim=128,
    epochs=100,
    lr=1e-4,
    save_loss_path=None,
    sc_data=None
):
    loss_his = {'bce': [],'kl': [],'ct': []}
    in_dim = features.shape[1]
    co_en = SAGEModel(in_channels=in_dim, hidden_channels=512, out_channels=out_dim).to(device)
    co_de = SAGEModel(in_channels=out_dim, hidden_channels=512, out_channels=in_dim).to(device)
    co_en_opt = Adam(co_en.parameters(), lr=lr)
    co_de_opt = Adam(co_de.parameters(), lr=lr)
    x = features.to(device)
    edge_index = edge_index.to(device)

    for ep in range(epochs):
        print(f'train epoch {ep + 1}')
        pair_col = ep % pos_pairs.shape[1]
        pos_idx = pos_pairs[:, pair_col]
        neg_idx = neg_pairs[:, pair_col]
        emb = co_en(x, edge_index)
        de_res = co_de(emb, edge_index)
        xbar = torch.sigmoid(de_res)
        bce_loss = F.binary_cross_entropy(xbar, x)

        q = F.softmax(x, dim=1)
        log_p = F.log_softmax(de_res, dim=1)
        kl_loss = F.kl_div(log_p, q, reduction='batchmean')

        pos_sim = F.cosine_similarity(emb, emb[pos_idx], dim=1)
        neg_sim = F.cosine_similarity(emb, emb[neg_idx], dim=1)
        ct_loss = -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + torch.exp(neg_sim))).mean()
        total_loss = bce_loss + kl_loss + 10 * ct_loss
        co_en_opt.zero_grad()
        co_de_opt.zero_grad()
        total_loss.backward()
        co_en_opt.step()
        co_de_opt.step()
        loss_his['bce'].append(bce_loss.item())
        loss_his['kl'].append(kl_loss.item())
        loss_his['ct'].append(ct_loss.item())
    with torch.no_grad():
        embeddings = co_en(x, edge_index).detach().cpu().numpy()
    if save_loss_path:
        loss_df = pd.DataFrame({key: pd.Series(value) for key, value in loss_his.items()})
        loss_df.to_csv(save_loss_path)
    if sc_data:
        sc_fea = sc_data[0].to(device)
        sc_edge = sc_data[1].to(device)
        sc_emb = co_en(sc_fea, sc_edge).detach().cpu().numpy()
        st_emb = embeddings
        return st_emb, sc_emb
    else:
        return embeddings


def train_decov(
        st_data,
        sc_data,
        type_num,
        in_dim,
        en_out_dim,
        en_hid_dim,
        prd_hid_dim,
        overparam_dims=0,
        epochs=1000,
        device='cuda',
        save_loss_path=None):
    # Initialize models
    sage_en = SAGEModel(in_channels=in_dim, hidden_channels=en_hid_dim, out_channels=en_out_dim).to(device)
    prd = PredictionModel(latent_dims=en_out_dim, hidden_dims=prd_hid_dim, celltype_dims=type_num + overparam_dims).to(device)
    sage_de = SAGEModel(in_channels=type_num + overparam_dims, hidden_channels=en_hid_dim, out_channels=in_dim).to(device)
    cla = Classifier(input_dim=en_out_dim, hidden_dim1=32, hidden_dim2=16, output_dim=2).to(device)
    # Initialize optimizers
    en_opt = Adam(sage_en.parameters(), lr=1e-4)
    de_opt = Adam(sage_de.parameters(), lr=1e-4)
    cla_opt = Adam(cla.parameters(), lr=1e-3)
    prd_opt = Adam(prd.parameters(), lr=1e-3)
    # Initialize loss history
    loss_his = {'cla': [],'prd': [],'gan': [],'bce': [],'kl': []}
    # Prepare data
    st_fea = st_data['fea'].to(device)
    st_edge = st_data['edge'].to(device)
    sc_fea = sc_data['fea'].to(device)
    sc_edge = sc_data['edge'].to(device)
    sc_label = sc_data['label'].to(device)
    gan_label = torch.LongTensor([0] * len(sc_fea) + [1] * len(st_fea)).to(device)
    # Training loop
    for ep in range(epochs):
        # Train classifier
        with torch.no_grad():
            st_emb = sage_en(st_fea, st_edge)
            sc_emb = sage_en(sc_fea, sc_edge)
        for _ in range(1):
            cla_out = cla(torch.cat([st_emb, sc_emb], dim=0))
            loss_cla = F.cross_entropy(cla_out, gan_label)
            cla_opt.zero_grad()
            loss_cla.backward()
            cla_opt.step()
            loss_his['cla'].append(loss_cla.item())
        # Train prediction model
        for _ in range(1):
            sc_emb = sage_en(sc_fea, sc_edge)
            de_cov = prd(sc_emb)[:, :type_num]
            loss_prd = F.cross_entropy(de_cov, sc_label)
            en_opt.zero_grad()
            prd_opt.zero_grad()
            loss_prd.backward()
            en_opt.step()
            prd_opt.step()
            loss_his['prd'].append(loss_prd.item())
        # Train encoder with adversarial loss
        for _ in range(1):
            st_emb = sage_en(st_fea, st_edge)
            sc_emb = sage_en(sc_fea, sc_edge)
            emb = torch.cat([st_emb, sc_emb], dim=0)
            emb_rev = ReverseLayerF.apply(emb, 0.1)
            domain_res = cla(emb_rev)
            gan_loss = F.cross_entropy(domain_res, gan_label)
            en_opt.zero_grad()
            gan_loss.backward()
            en_opt.step()
            loss_his['gan'].append(gan_loss.item())
        # Train autoencoder
        for _ in range(1):
            st_emb = sage_en(st_fea, st_edge)
            st_prd = prd(st_emb)
            st_rec = sage_de(st_prd, st_edge)
            st_bar = torch.sigmoid(st_rec)
            bce_loss_st = F.binary_cross_entropy(st_bar, st_fea)

            q = F.softmax(st_fea, dim=1)
            log_p = F.log_softmax(st_rec, dim=1)
            kl_loss_st = F.kl_div(log_p, q, reduction='batchmean')

            total_ae_loss = bce_loss_st + kl_loss_st
            en_opt.zero_grad()
            de_opt.zero_grad()
            total_ae_loss.backward()
            en_opt.step()
            de_opt.step()
            loss_his['bce'].append(bce_loss_st.item())
            loss_his['kl'].append(kl_loss_st.item())
        # Print progress
        if (ep + 1) % 100 == 0:
            print(f'train epoch {ep + 1}')
    # Final inference
    with torch.no_grad():
        prd.eval()
        st_emb = sage_en(st_fea, st_edge)
        st_prd = prd(st_emb)[:, :type_num]
        st_prd = torch.softmax(st_prd, dim=1).cpu().numpy()
    if save_loss_path:
        loss_df = pd.DataFrame({key: pd.Series(value) for key, value in loss_his.items()})
        loss_df.to_csv(save_loss_path)
    return st_prd


def train_model_per_slice_batch_abl(
    features_list,
    edge_index_list,
    pos_pairs_list,
    neg_pairs_list,
    slice_num,
    device,
    use_gcn='gcn',
    out_dim=40,
    epochs=40,
    lr=1e-4,
    rv_lambda=0.05,
    save_loss_path=None,
    sc_data=None
):
    if use_gcn == 'gcn':
        use_model = GCNModel
    elif use_gcn == 'sage':
        use_model = SAGEModel
    elif use_gcn == 'gat':
        use_model = GATv2Model
    else:
        raise ValueError('use_gcn must be gcn, sage or gat')
    in_dim = features_list[0].shape[1]
    batch_labels_list = [torch.full((x.size(0),), i, dtype=torch.long) for i, x in enumerate(features_list)]
    loss_his = {'bce': [],'kl': [],'ct': [],'gan1': []}
    co_en = use_model(in_channels=in_dim, hidden_channels=512, out_channels=out_dim).to(device)
    co_de = use_model(in_channels=out_dim, hidden_channels=512, out_channels=in_dim).to(device)
    co_en_opt = Adam(co_en.parameters(), lr=lr)
    co_de_opt = Adam(co_de.parameters(), lr=lr)
    cla = Classifier(input_dim=out_dim, hidden_dim1=32, hidden_dim2=16, output_dim=slice_num).to(device)
    cla_opt = Adam(cla.parameters(), lr=1e-3)
    embeddings_list = []

    for ep in range(epochs):
        print(f'train epoch {ep + 1}')
        for slice_idx in range(slice_num):
            x = features_list[slice_idx].to(device)
            edge_index = edge_index_list[slice_idx].to(device)
            batch_label = batch_labels_list[slice_idx].to(device)
            pair_col = ep % pos_pairs_list[slice_idx].shape[1]
            pos_idx = pos_pairs_list[slice_idx][:, pair_col]
            neg_idx = neg_pairs_list[slice_idx][:, pair_col]
            emb = co_en(x, edge_index)
            de_res = co_de(emb, edge_index)
            xbar = torch.sigmoid(de_res)
            bce_loss = F.binary_cross_entropy(xbar, x)

            q = F.softmax(x, dim=1)
            log_p = F.log_softmax(de_res, dim=1)
            kl_loss = F.kl_div(log_p, q, reduction='batchmean')

            cla_in = emb.detach()
            for _ in range(10):
                bl_res = cla(cla_in)
                loss_cla = F.cross_entropy(bl_res, batch_label)
                cla_opt.zero_grad()
                loss_cla.backward()
                if loss_cla.item() < 0.4:
                    break
                cla_opt.step()
            emb_rv = ReverseLayerF.apply(emb, rv_lambda)
            bl_res_rv = cla(emb_rv)
            gan1_loss = F.cross_entropy(bl_res_rv, batch_label)

            pos_sim = F.cosine_similarity(emb, emb[pos_idx], dim=1)
            neg_sim = F.cosine_similarity(emb, emb[neg_idx], dim=1)
            ct_loss = -torch.log(torch.exp(pos_sim) / (torch.exp(pos_sim) + torch.exp(neg_sim))).mean()

            total_loss = bce_loss + kl_loss + 4*ct_loss + gan1_loss
            co_en_opt.zero_grad()
            co_de_opt.zero_grad()
            total_loss.backward()
            co_en_opt.step()
            co_de_opt.step()
            loss_his['bce'].append(bce_loss.item())
            loss_his['kl'].append(kl_loss.item())
            loss_his['ct'].append(ct_loss.item())
            loss_his['gan1'].append(gan1_loss.item())

            if ep == epochs - 1:
                with torch.no_grad():
                    emb = co_en(x, edge_index)
                    embeddings_list.append(emb.cpu().numpy())
    embeddings = np.concatenate(embeddings_list, axis=0)
    if save_loss_path:
        loss_df = pd.DataFrame({key: pd.Series(value) for key, value in loss_his.items()})
        loss_df.to_csv(save_loss_path)
    if sc_data:
        sc_fea = sc_data[0].to(device)
        sc_edge = sc_data[1].to(device)
        sc_emb = co_en(sc_fea, sc_edge).detach().cpu().numpy()
        st_emb = embeddings
        return st_emb, sc_emb
    else:
        return embeddings

