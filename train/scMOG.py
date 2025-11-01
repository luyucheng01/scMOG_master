#!/usr/bin/env python
# coding: utf-8
import dgl
import torch
from torch import nn, optim
import numpy as np
from model.lightgcn import LightGCN
import scanpy as sc
from data.data_utils import make_graph, mnn_edges_pca, mnn_edges_svd, knn_edges_single, negative_paris_single, precluster, precluster_negative_paris_single,margin_negative
from train.utils import calculate_metric, ZINBLoss, cl_crition_single, calculate_ber, correlation_reduction_loss, target_distribution, distribution_loss#, silhouette_coeff_ASW_single
import gc

def louvain(adata, resolution=None, use_rep='feat'):
    sc.pp.neighbors(adata,n_neighbors=15, use_rep=use_rep, metric='euclidean')
    sc.tl.louvain(adata, resolution=resolution,random_state=0)
    return adata

def leiden(adata, resolution=None, use_rep='feat'):
    sc.pp.neighbors(adata, n_neighbors=15,use_rep=use_rep)
    sc.tl.leiden(adata, resolution=resolution)
    return adata

def scMOG(adata_CG,
          adata_CP,
          adata_relation,
          cl_type=None,
          highly_variable=None,
          n_layers=3,
          feats_dim=128,
          drop_out=0.3,
          gamma=1,
          decoder='Dot',
          lr=0.01,
          iteration=2000,
          log_interval=10,
          resolution=1,
          sample_rate=1.,
          learnable_w=False,
          fuse_w=False,
          recon_ratio=1.,
          cl_ratio=1.,
          redundant_ratio=1.,
          mnn_components=10,
          mnn_k=10,
          k_to_m_ratio=0.5,
          knn_k=20,
          margin=0.5,
          resolution_l=1.,
          resolution_preclus=0.2
          ):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert decoder in ['Dot', 'GMF', 'ZINB'], "Please choose decoder in ['Dot','GMF','ZINB']"
    assert sample_rate <= 1, "Please set 0<sample_rate<=1"

    ####################   Prepare data for training   ####################
    raw_exp = True if decoder == 'ZINB' else False
    adata_CG, adata_CP, exp_value, exp_enc_graph, exp_graph, exp_val_graph, exp_val_value, unexp_edges = make_graph([adata_CG, adata_CP], highly_variable,raw_exp)

    n_pos_edges = []
    n_neg_edges = []
    n_features = []

    for i in range(2):
        n_pos_edges.append(int(sample_rate * len(exp_value[i])))
        n_neg_edges.append(int(sample_rate * len(unexp_edges[i][0])))

        exp_value[i] = torch.tensor(exp_value[i], device=device)
        exp_val_value[i] = torch.tensor(exp_val_value[i], device=device)
        exp_graph[i] = exp_graph[i].to(device)
        exp_val_graph[i] = exp_val_graph[i].to(device)

        if i == 0:
            n_features.append(adata_CG[i].X.shape[1])
        else:
            n_features.append(adata_CP[i].X.shape[1])
    n_cells = adata_CG.n_obs
    exp_enc_graph = exp_enc_graph.to(device)
    relation_mat=torch.tensor(adata_relation.X,dtype=torch.float32).to(device)

    #######################   Prepare models   #######################
    model = LightGCN(n_layers=n_layers,
                     n_cells=n_cells,
                     n_features=n_features,
                     drop_out=drop_out,
                     decoder=decoder,
                     feats_dim=feats_dim,
                     learnable_weight=learnable_w,
                     fuse_weight=fuse_w,
                     n_clusters=max(len(np.unique(adata_CG.obs[cl_type].values)), len(np.unique(adata_CP.obs[cl_type].values)))
                     ).to(device)#初始细胞和基因的维度
    model = model.to(device)

    if decoder in ['Dot', 'GMF']:
        criterion = nn.MSELoss()
    else:
        criterion = ZINBLoss()

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=0)

    #######################   Record values   #######################
    all_loss = []
    all_loss_val = []

    count_cl_loss = 0

    stop_flag = False
    #######################   Start training model   #######################
    print(f"Start training on {device}...")
    all_unexp_index = []
    unexp_dec_graph = []
    exp_dec_graph = []
    exp_dec_value = []
    all_index = []

    for i in range(2):
        all_unexp_index.append(np.arange(len(unexp_edges[i][0])))
        unexp_sample_index = np.random.choice(all_unexp_index[i], n_neg_edges[i])
        unexp_sample = (unexp_edges[i][0][unexp_sample_index], unexp_edges[i][1][unexp_sample_index])
        unexp_dec_graph.append(dgl.heterograph({('cell'+str(i+1), 'exp'+str(i+1), 'feature'+str(i+1)): unexp_sample},
                                           num_nodes_dict={'cell'+str(i+1): n_cells, 'feature'+str(i+1): n_features[i]}).to(device))

        if sample_rate == 1:
            exp_dec_graph.append(exp_graph[i])
            exp_dec_value.append(exp_value[i])
            if decoder == 'ZINB':
                exp_dec_graph[i].nodes['cell'+str(i+1)].data['sz_factor'] = exp_graph[i].nodes['cell'+str(i+1)].data['sz_factor']
                exp_dec_graph[i].nodes['feature'+str(i+1)].data['ge_factor'] = exp_graph[i].nodes['feature'+str(i+1)].data['ge_factor']
        else:
            all_index.append(np.arange(len(exp_value[i])))

    adata_CG = precluster(adata_CG, resolution=resolution_preclus)
    adata_CP = precluster(adata_CP, resolution=resolution_preclus)

    knn_id_x_CG, knn_id_y_CG, batch_cell_CG, row_indices_CG, col_indices_CG,cell_margin_x_CG,cell_margin_y_CG = knn_edges_single(adata_CG, k=mnn_k,k_to_m_ratio=k_to_m_ratio,use_rep = 'X_pca')
    knn_id_x_CP, knn_id_y_CP, batch_cell_CP, row_indices_CP, col_indices_CP, cell_margin_x_CP, cell_margin_y_CP = knn_edges_single(adata_CP, k=knn_k, k_to_m_ratio=k_to_m_ratio, use_rep='X_lsi')

    ridge = [None] * 2

    for iter_idx in range(iteration):
        if iter_idx % 10 == 0: ### 每10轮更新一下knn
            random_indices = np.random.choice(len(row_indices_CG), int(k_to_m_ratio * len(row_indices_CG)), replace=False)
            random_row_indices = row_indices_CG[random_indices]
            random_col_indices = col_indices_CG[random_indices]
            knn_id_x_CG = batch_cell_CG[random_row_indices]
            knn_id_y_CG = batch_cell_CG[random_col_indices]

            random_indices = np.random.choice(len(row_indices_CP), int(k_to_m_ratio * len(row_indices_CP)), replace=False)
            random_row_indices = row_indices_CP[random_indices]
            random_col_indices = col_indices_CP[random_indices]
            knn_id_x_CP = batch_cell_CP[random_row_indices]
            knn_id_y_CP = batch_cell_CP[random_col_indices]

            # #构建负样本对
            negatives_CG = negative_paris_single(adata_CG, knn_id_x_CG)
            negatives_CP = negative_paris_single(adata_CP, knn_id_x_CP)

        if sample_rate != 1:
            exp_dec_value = []
            exp_dec_graph = []
            for i in range(2):
                exp_sample_index = np.random.choice(all_index[i], n_pos_edges[i])
                exp_dec_value.append(exp_value[i][exp_sample_index])
                exp_sample = (exp_graph[i].edges()[0][exp_sample_index], exp_graph[i].edges()[1][exp_sample_index])

                exp_dec_graph.append(dgl.heterograph({('cell'+str(i+1), 'exp'+str(i+1), 'feature'+str(i+1)): exp_sample},
                                                 num_nodes_dict={'cell'+str(i+1): n_cells, 'feature'+str(i+1): n_features[i]})
                                     )

                if decoder == 'ZINB':
                    exp_dec_graph[i].nodes['cell'+str(i+1)].data['sz_factor'] = exp_graph[i].nodes['cell'+str(i+1)].data['sz_factor']
                    exp_dec_graph[i].nodes['feature'+str(i+1)].data['ge_factor'] = exp_graph[i].nodes['feature'+str(i+1)].data['ge_factor']

        if decoder == 'ZINB':
            for i in range(2):
                unexp_dec_graph[i].nodes['cell'+str(i+1)].data['sz_factor'] = exp_graph[i].nodes['cell'+str(i+1)].data['sz_factor']
                unexp_dec_graph[i].nodes['feature'+str(i+1)].data['ge_factor'] = exp_graph[i].nodes['feature'+str(i+1)].data['ge_factor']
                exp_val_graph[i].nodes['cell'+str(i+1)].data['sz_factor'] = exp_graph[i].nodes['cell'+str(i+1)].data['sz_factor']
                exp_val_graph[i].nodes['feature'+str(i+1)].data['ge_factor'] = exp_graph[i].nodes['feature'+str(i+1)].data['ge_factor']

        pred_exp, pred_unexp = model(relation_mat, exp_enc_graph, exp_dec_graph, unexp_dec_graph)

        if decoder in ['Dot', 'GMF']:
            loss_exp = sum([criterion(pred_exp[i].type(torch.float64),exp_dec_value[i]) for i in range(2)])
            loss_unexp = sum([criterion(pred_unexp[i],torch.zeros_like(pred_unexp[i]).to(device)) for i in range(2)])
        else:
            loss_exp = sum([criterion(pred_exp[i][0], pred_exp[i][1], pred_exp[i][2], exp_dec_value[i]) for i in range(2)])
            loss_unexp = sum([criterion(pred_unexp[i][0], pred_unexp[i][1], pred_unexp[i][2]) for i in range(2)])

        reg_loss = (1/2) * sum([model.feature_feature[i].norm(2).pow(2) for i in range(2)] + [model.cell_feature[i].norm(2).pow(2) for i in range(2)])/float(adata_CG.n_obs*2 + sum(n_features))
        loss = loss_exp + gamma * loss_unexp + 0.0001 * reg_loss

        if decoder == 'ZINB':
            ridge = sum([torch.square(pred_exp[i][2]).mean() + torch.square(pred_unexp[i][2]).mean() for i in range(2)])
            loss = recon_ratio*loss + 1e-3 * ridge
        else:
            loss = recon_ratio * loss

        all_loss.append(loss.item())
        loss_cell_redundant = correlation_reduction_loss(model.emb_cell_1, model.emb_cell_2)

        #print(loss)
        cl_loss_1 = cl_crition_single(model.emb_cell_1, knn_id_x_CG, knn_id_y_CG, negatives_CG, margin)
        cl_loss_2 = cl_crition_single(model.emb_cell_2, knn_id_x_CP, knn_id_y_CP, negatives_CP, margin)
        # cl_loss_1 = cl_crition_single(X=model.emb_cell_1, anchors=knn_id_x_CG, postives=knn_id_y_CG, negatives=[None], margin=margin)
        # cl_loss_2 = cl_crition_single(X=model.emb_cell_2, anchors=knn_id_x_CP, postives=knn_id_y_CP, negatives=[None], margin=margin)

        loss = loss + cl_ratio * (cl_loss_1+cl_loss_2) + redundant_ratio * loss_cell_redundant

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_val_exp = model(relation_mat, exp_enc_graph, exp_val_graph)
        model.train()

        if decoder in ['Dot', 'GMF']:
            loss_val = sum([criterion(pred_val_exp[i].type(torch.float64), exp_val_value[i]) for i in range(2)])
        else:
            loss_val = sum([criterion(pred_val_exp[i][0], pred_val_exp[i][1], pred_val_exp[i][2], exp_val_value[i]) for i in range(2)])

        all_loss_val.append(loss_val.item())


        if (iter_idx+1) % log_interval == 0:

            # 部分采样不存在的边构成的图
            print("[{}/{}-iter]" .format(iter_idx+1, iteration))
            unexp_dec_graph = []
            for i in range(2):
                unexp_sample_index = np.random.choice(all_unexp_index[i], n_neg_edges[i])
                unexp_sample = (unexp_edges[i][0][unexp_sample_index], unexp_edges[i][1][unexp_sample_index])
                unexp_dec_graph.append(
                    dgl.heterograph({('cell'+str(i+1) , 'exp' + str(i + 1), 'feature'+ str(i + 1)): unexp_sample},
                                    num_nodes_dict={'cell'+str(i+1) : n_cells, 'feature'+ str(i+1): n_features[i]}).to(device))

            print("loss_exp:",loss_exp,"loss_unexp:",loss_unexp,"loss_cl:",loss_cell_redundant)

            # torch.cuda.empty_cache()

            adata_CG.obsm['feat_CG'] = model.emb_cell_1.data.cpu().numpy()
            adata_CG.obsm['feat_CP'] = model.emb_cell_2.data.cpu().numpy()


            # louvain RNA
            adata_CG = louvain(adata_CG, resolution=0.5, use_rep='feat_CG')
            y_pred_l = np.array(adata_CG.obs['louvain'])
            print('Number of clusters identified by Louvain(RNA) is {}'.format(len(np.unique(y_pred_l))))
            cell_type = adata_CG.obs['celltype'].values
            acc, nmi, ari = calculate_metric(cell_type, y_pred_l)
            print("CG:Epoch:",iter_idx+1,"ACC:", acc,"NMI:", nmi,"ARI:", ari)


            # louvain ATAC
            adata_CG = louvain(adata_CG, resolution=0.5, use_rep='feat_CP')
            y_pred_l = np.array(adata_CG.obs['louvain'])
            print('Number of clusters identified by Louvain(ATAC) is {}'.format(len(np.unique(y_pred_l))))
            cell_type = adata_CG.obs['celltype'].values
            acc, nmi, ari = calculate_metric(cell_type, y_pred_l)
            print("CP:Epoch:",iter_idx+1,"ACC:", acc,"NMI:", nmi,"ARI:", ari)

        if (iter_idx+1) == iteration or stop_flag:

            adata_CG.obsm['feat_CG'] = model.emb_cell_1.data.cpu().numpy()
            adata_CG.obsm['feat_CP'] = model.emb_cell_2.data.cpu().numpy()
            adata_CG.varm['emb_gene'] = model.emb_gene.data.cpu().numpy()
            adata_CG.varm['emb_peak'] = model.emb_peak.data.cpu().numpy()
            if stop_flag:
                break

    print("model.weights1:", model.weights1)
    print("model.weights2:", model.weights2)
    del model

    # del all_exp
    gc.collect()
    torch.cuda.empty_cache()

    return adata_CG
