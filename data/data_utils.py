import scanpy as sc
import numpy as np
import dgl
import torch
from model.utils import add_degree
from sklearn.utils.extmath import randomized_svd
from scipy.sparse import csr_matrix, find
from sklearn.neighbors import KDTree
from typing import Union,Optional
from anndata import AnnData
import scipy.sparse
from sklearn.preprocessing import normalize
import sklearn.utils.extmath

def preprocess(adata, type="rna",filter_min_counts=True, size_factors=True, normalize_input=False, logtrans_input=True):

    if filter_min_counts:
        sc.pp.filter_genes(adata, min_cells=3)

    if size_factors or normalize_input or logtrans_input:
        adata.raw = adata.copy()
    else:
        adata.raw = adata

    if size_factors and type != 'adt':
        sc.pp.normalize_per_cell(adata)
        adata.obs['sz_factor'] = adata.obs.n_counts / np.median(adata.obs.n_counts)
    else:
        adata.obs['sz_factor'] = 1.0

    if logtrans_input and type!='adt':
        sc.pp.log1p(adata)

    if normalize_input and type!='adt':
        sc.pp.scale(adata)

    if type == "rna" or type == "atac":
        sc.tl.pca(adata, n_comps=50, svd_solver='arpack')
    else:
        adata.obsm['X_pca'] = adata.X

    return adata

Array = Union[np.ndarray, scipy.sparse.spmatrix]
def tfidf(X: Array) -> Array:
    r"""
    TF-IDF normalization (following the Seurat v3 approach)

    Parameters
    ----------
    X
        Input matrix

    Returns
    -------
    X_tfidf
        TF-IDF normalized matrix
    """
    idf = X.shape[0] / X.sum(axis=0)
    if scipy.sparse.issparse(X):
        tf = X.multiply(1 / X.sum(axis=1))
        return tf.multiply(idf)
    else:
        tf = X / X.sum(axis=1, keepdims=True)
        return tf * idf

def lsi(
        adata: AnnData, n_components: int = 20,
        use_highly_variable: Optional[bool] = None, **kwargs
) -> None:
    r"""
    LSI analysis (following the Seurat v3 approach)

    Parameters
    ----------
    adata
        Input dataset
    n_components
        Number of dimensions to use
    use_highly_variable
        Whether to use highly variable features only, stored in
        ``adata.var['highly_variable']``. By default uses them if they
        have been determined beforehand.
    **kwargs
        Additional keyword arguments are passed to
        :func:`sklearn.utils.extmath.randomized_svd`
    """
    if "random_state" not in kwargs:
        kwargs["random_state"] = 0  # Keep deterministic as the default behavior
    if use_highly_variable is None:
        use_highly_variable = "highly_variable" in adata.var
    adata_use = adata[:, adata.var["highly_variable"]] if use_highly_variable else adata
    X = tfidf(adata_use.X)
    X_norm = normalize(X, norm="l1")
    X_norm = np.log1p(X_norm * 1e4)
    X_lsi = sklearn.utils.extmath.randomized_svd(X_norm, n_components, **kwargs)[0]
    X_lsi -= X_lsi.mean(axis=1, keepdims=True)
    X_lsi /= X_lsi.std(axis=1, ddof=1, keepdims=True)
    adata.obsm["X_lsi"] = X_lsi
    return adata

def _knn(X_ref,
         X_query=None,
         k=20,
         leaf_size=40,  #leaf_size越小越精确，但时间越长
         metric='euclidean'):
    """Calculate K nearest neigbors for each row.
    """
    if X_query is None:
        X_query = X_ref.copy()
    kdt = KDTree(X_ref, leaf_size=leaf_size, metric=metric)
    kdt_d, kdt_i = kdt.query(X_query, k=k, return_distance=True)
    # kdt_i = kdt_i[:, 1:]  # exclude the point itself
    # kdt_d = kdt_d[:, 1:]  # exclude the point itself
    sp_row = np.repeat(np.arange(kdt_i.shape[0]), kdt_i.shape[1])
    sp_col = kdt_i.flatten()
    sp_conn = np.repeat(1, len(sp_row))
    sp_dist = kdt_d.flatten()
    mat_conn_ref_query = csr_matrix(
        (sp_conn, (sp_row, sp_col)),
        shape=(X_query.shape[0], X_ref.shape[0])).T
    mat_dist_ref_query = csr_matrix(
        (sp_dist, (sp_row, sp_col)),
        shape=(X_query.shape[0], X_ref.shape[0])).T
    return mat_conn_ref_query, mat_dist_ref_query

def mnn_edges_svd(adata_ref,
                adata_query,
                n_components=10, #SVD分解保留的维度
                random_state=0,
                layer=None,
                k=10,  #k近邻数量
                metric='euclidean',
                leaf_size=40):
    X_ref = adata_ref.X
    X_query = adata_query.X
    print('Performing randomized SVD ...')
    mat = np.dot(X_ref, X_query.T)
    U, Sigma, VT = randomized_svd(mat,
                                  n_components=n_components,
                                  random_state=random_state)
    svd_data = np.vstack((U, VT.T))
    X_svd_ref = svd_data[:U.shape[0], :]
    X_svd_query = svd_data[-VT.shape[1]:, :]
    X_svd_ref = X_svd_ref / (X_svd_ref ** 2).sum(-1, keepdims=True) ** 0.5
    X_svd_query = X_svd_query / (X_svd_query ** 2).sum(-1, keepdims=True) ** 0.5
    print('Searching for mutual nearest neighbors ...')
    knn_conn_ref_query, knn_dist_ref_query = _knn(
        X_ref=X_svd_ref,
        X_query=X_svd_query,
        k=k,
        leaf_size=leaf_size,
        metric=metric)
    knn_conn_query_ref, knn_dist_query_ref = _knn(
        X_ref=X_svd_query,
        X_query=X_svd_ref,
        k=k,
        leaf_size=leaf_size,
        metric=metric)

    sum_conn_ref_query = knn_conn_ref_query + knn_conn_query_ref.T
    id_x, id_y, values = find(sum_conn_ref_query > 1)
    print(f'{len(id_x)} mnn edges based on svd are selected')

    return id_x, id_y

def mnn_edges_pca(adata_ref,
                adata_query,
                n_components=25,
                random_state=42,
                k=20,
                metric='euclidean',
                leaf_size=40):
    X_ref = adata_ref.obsm['X_pca']
    X_query = adata_query.obsm['X_pca']

    X_pca_ref = X_ref
    X_pca_query = X_query

    print('Searching for mutual nearest neighbors ...')
    knn_conn_ref_query, knn_dist_ref_query = _knn(
        X_ref=X_pca_ref,
        X_query=X_pca_query,
        k=k,
        leaf_size=leaf_size,
        metric=metric)
    knn_conn_query_ref, knn_dist_query_ref = _knn(
        X_ref=X_pca_query,
        X_query=X_pca_ref,
        k=k,
        leaf_size=leaf_size,
        metric=metric)

    sum_conn_ref_query = knn_conn_ref_query + knn_conn_query_ref.T
    id_x, id_y, values = find(sum_conn_ref_query > 1)
    print(f'{len(id_x)} mnn edges based on pca are selected')

    return id_x, id_y

def knn_edges_single(adata_ref,
              k=20,
              k_to_m_ratio=0.1,
              use_rep = 'X_pca',
              metric='euclidean',
              leaf_size=40):
    batch_cell = np.arange(adata_ref.n_obs)
    X_ref = adata_ref.obsm[use_rep][batch_cell]
    X_pca_ref = X_ref
    knn_conn_ref_query, knn_dist_ref_query = _knn(
        X_ref=X_pca_ref,
        k=k)
    #non_zero_elem_all = find(knn_conn_ref_query)
    sum_conn_ref_query = knn_conn_ref_query + knn_conn_ref_query.T
    non_zero_elem = find(sum_conn_ref_query > 1)
    cell_margin = find(sum_conn_ref_query == 1)

    row_indices = non_zero_elem[0]
    col_indices = non_zero_elem[1]

    random_indices = np.random.choice(len(row_indices), int(k_to_m_ratio*len(row_indices)), replace=False)
    random_row_indices = row_indices[random_indices]
    random_col_indices = col_indices[random_indices]

    knn_id_x = batch_cell[random_row_indices]
    knn_id_y = batch_cell[random_col_indices]

    return knn_id_x, knn_id_y, batch_cell,row_indices,col_indices,cell_margin[0],cell_margin[1]

def margin_negative(num_cells,cell_margin_x, knn_id_x):
    negative_ = np.zeros(len(knn_id_x))
    for i, index in enumerate(knn_id_x):
        temp = np.where(cell_margin_x == index)[0]
        if temp.size !=0:
            negative_[i] = np.random.choice(temp)
        else:
            negative_[i] = np.random.choice(np.arange(num_cells))
    return cell_margin_x[negative_.astype('int')]


def knn_edges(adata_ref,
              mnn_id_x, mnn_id_y,
              k_to_m_ratio=0.5,
              k=20,
              metric='euclidean',
              leaf_size=40):
    batch_cell = np.delete(np.arange(adata_ref.n_obs), np.unique(np.concatenate((mnn_id_x, mnn_id_y))))
    X_ref = adata_ref.obsm['X_pca'][batch_cell]
    X_pca_ref = X_ref
    knn_conn_ref_query, knn_dist_ref_query = _knn(
        X_ref=X_pca_ref,
        k=k)
    non_zero_elem = find(knn_conn_ref_query)
    row_indices = non_zero_elem[0]
    col_indices = non_zero_elem[1]
    if int(k_to_m_ratio*len(mnn_id_x)) > len(row_indices):
        return knn_edges2(adata_ref=adata_ref,
                          mnn_id_x=mnn_id_x, mnn_id_y=mnn_id_y,
                          k_to_m_ratio=k_to_m_ratio,
                          k=k
                          )

    else:
        random_indices = np.random.choice(len(row_indices), int(k_to_m_ratio*len(mnn_id_x)), replace=False)
        random_row_indices = row_indices[random_indices]
        random_col_indices = col_indices[random_indices]

        knn_id_x = batch_cell[random_row_indices]
        knn_id_y = batch_cell[random_col_indices]

        return knn_id_x, knn_id_y, 0, batch_cell,row_indices,col_indices

def knn_edges2(adata_ref,
              mnn_id_x, mnn_id_y,
              k_to_m_ratio=0.5,
              k=20,
              metric='euclidean',
              leaf_size=40):
    batch_cell = np.delete(np.arange(adata_ref.n_obs), np.unique(np.concatenate((mnn_id_x, mnn_id_y))))
    X_ref = adata_ref.obsm['X_pca'][batch_cell]
    X_pca_ref = X_ref
    knn_conn_ref_query, knn_dist_ref_query = _knn(
        X_ref=X_pca_ref,
        X_query=adata_ref.obsm['X_pca'],
        k=k)
    non_zero_elem = find(knn_conn_ref_query)
    row_indices = non_zero_elem[0]
    col_indices = non_zero_elem[1]

    random_indices = np.random.choice(len(row_indices), int(k_to_m_ratio * len(mnn_id_x)), replace=False)

    random_row_indices = row_indices[random_indices]
    random_col_indices = col_indices[random_indices]

    knn_id_x = batch_cell[random_row_indices]
    knn_id_y = np.arange(adata_ref.n_obs)[random_col_indices]

    return knn_id_x, knn_id_y, 1,batch_cell,row_indices,col_indices

def negative_paris(adata1,adata2,mnn_id_x,mnn_id_y,knn_id_x,knn_id_y):
    id_x = np.concatenate((mnn_id_x, knn_id_x))
    id_y = np.concatenate((mnn_id_y+adata1.n_obs, knn_id_y))
    matrix = np.zeros((adata1.n_obs+adata2.n_obs, adata1.n_obs+adata2.n_obs))
    for i, j in zip(id_x, id_y):
        matrix[i, j] = 1
    negative_pair = np.zeros(0)
    for row_index in id_x:
        if row_index < adata1.n_obs:#在同批次中寻找负样本对
            nonzero_indices = np.where(matrix[row_index, :adata1.n_obs] == 0)[0]
        else:
            nonzero_indices = np.where(matrix[row_index, adata1.n_obs:] == 0)[0]

        assert len(nonzero_indices) > 0, "没有负样本对"
        negative_index = np.random.choice(nonzero_indices)
        negative_pair = np.append(negative_pair, negative_index)

    return negative_pair

def negative_paris_single(adata,knn_id_x):

    id_x = knn_id_x
    negative_pair = np.zeros(len(id_x))

    for i, row_index in enumerate(id_x):

        negative_pair[i] = np.random.choice(np.arange(adata.n_obs))

    return negative_pair


def precluster(adata, resolution=0.2, use_rep=None):
    sc.pp.neighbors(adata,n_neighbors=25, use_rep=use_rep, metric='euclidean')
    sc.tl.louvain(adata, resolution=resolution, key_added='precluster', random_state=0)
    return adata

def precluster_negative_paris(adata,batch_num, mnn_id_x,mnn_id_y,knn_id_x,knn_id_y):
    #基于预聚类选择
    scale = np.cumsum(batch_num)
    precluster = adata.obs['precluster'].values
    id_x = np.concatenate((mnn_id_x, knn_id_x))
    negative_pair = np.zeros(len(id_x))

    for i, row_index in enumerate(id_x):
        if row_index < scale[0]:
            nonzero_indices = np.where((np.isin(precluster[:scale[0]], precluster[row_index])) == 0)[0]
        elif row_index >= scale[-2]:
            nonzero_indices = np.where((np.isin(precluster[scale[-2]:], precluster[row_index])) == 0)[0] + scale[-2]
        else:
            order = np.where(scale > row_index)[0][0]
            nonzero_indices = np.where((np.isin(precluster[scale[order-1]:scale[order]], precluster[row_index])) == 0)[0] + scale[order-1]

        negative_pair[i] = np.random.choice(nonzero_indices)

    return negative_pair

def precluster_negative_paris_single(adata,knn_id_x):
    #基于预聚类选择
    #scale = np.cumsum(batch_num)
    precluster = adata.obs['precluster'].values
    negative_pair = np.zeros(len(knn_id_x))

    for i, row_index in enumerate(knn_id_x):

        nonzero_indices = np.where((np.isin(precluster, precluster[row_index])) == 0)[0]

        negative_pair[i] = np.random.choice(nonzero_indices)

    return negative_pair



def make_graph(adata,  highly_variable=None, raw_exp=False,val_ratio=0.02):

    num_nodes_dict = {}
    exp_train_dict = {}
    exp_value = []
    exp_dec_graph = []
    exp_val_graph = []
    exp_val_value = []
    unexp_edges = []

    for i in range(2):
        X = adata[i].X.toarray()
        num_cells, num_features = X.shape
        num_nodes_dict.update({'cell'+str(i+1): num_cells, 'feature'+str(i+1): num_features})

        features_factor = np.max(X, axis=0, keepdims=True)
        adata[i].var['feature_factor'] = features_factor.reshape(-1)
        exp_cell, exp_feature = np.where(X > 0)
        unexp_edges.append(np.where(X == 0))

        idx = np.arange(len(exp_cell))
        np.random.shuffle(idx)
        num_valid = int(np.ceil(len(exp_cell) * val_ratio))
        idx_train, idx_valid = idx[num_valid:], idx[:num_valid]
        idx_train.sort()
        idx_valid.sort()

        exp_valid_cell, exp_valid_feature = exp_cell[idx_valid], exp_feature[idx_valid]
        exp_train_cell, exp_train_feature = exp_cell[idx_train], exp_feature[idx_train]
        exp_train_dict.update({
            ('cell'+str(i+1), 'exp'+str(i+1), 'feature'+str(i+1)): (exp_train_cell, exp_train_feature),
            ('feature'+str(i+1), 'reverse-exp'+str(i+1), 'cell'+str(i+1)): (exp_train_feature, exp_train_cell)
                               })

        exp_dec_graph.append(
            dgl.heterograph({('cell'+str(i+1), 'exp'+str(i+1), 'feature'+str(i+1)): (exp_train_cell, exp_train_feature)},
                                         num_nodes_dict={'cell'+str(i+1): num_cells, 'feature'+str(i+1): num_features}))
        exp_val_graph.append(
            dgl.heterograph({('cell'+str(i+1), 'exp'+str(i+1), 'feature'+str(i+1)): (exp_valid_cell, exp_valid_feature)},
                                         num_nodes_dict={'cell'+str(i+1): num_cells, 'feature'+str(i+1): num_features}))

        if raw_exp:
            if highly_variable == None:
                exp_value.append(adata[i].raw.X[exp_train_cell, exp_train_feature].reshape(-1, 1))
                exp_val_value.append(adata[i].raw.X[exp_valid_cell, exp_valid_feature].reshape(-1, 1))

                exp_dec_graph[i].nodes['cell'+str(i+1)].data['sz_factor'] = torch.Tensor(adata[i].obs['sz_factor']).reshape(-1, 1)
                exp_dec_graph[i].nodes['feature'+str(i+1)].data['feature_factor'] = torch.Tensor(features_factor).reshape(-1, 1)

            else:
                exp_value.append(adata[i].raw[:, highly_variable[i]].X[exp_train_cell, exp_train_feature].reshape(-1, 1))
                exp_val_value.append(adata[i].raw[:, highly_variable[i]].X[exp_valid_cell, exp_valid_feature].reshape(-1, 1))

                exp_dec_graph[i].nodes['cell'+str(i+1) ].data['sz_factor'] = torch.Tensor(adata[i].obs['sz_factor']).reshape(-1, 1)
                exp_dec_graph[i].nodes['feature'+ str(i + 1)].data['ge_factor'] = torch.Tensor(features_factor).reshape(-1, 1)

        else:
            X = X / gene_factor
            exp_value.append(X[exp_train_cell, exp_train_gene].reshape(-1, 1))
            exp_val_value.append(X[exp_valid_cell, exp_valid_gene].reshape(-1, 1))

    exp_enc_graph = dgl.heterograph(exp_train_dict, num_nodes_dict=num_nodes_dict)
    add_degree(exp_enc_graph)



    return adata[0],adata[1], exp_value, exp_enc_graph, exp_dec_graph, exp_val_graph, exp_val_value, unexp_edges
                                                                                                                                                  # 2个aray的元组


if __name__ == '__main__':
    import h5py

    data_mat = h5py.File("../datasets/Small_Datasets/mouse_bladder_cell.h5", "r")
    X = np.array(data_mat['X'])
    Y = np.array(data_mat['Y'])
    print("Sparsity: ", np.where(X != 0)[0].shape[0] / (X.shape[0] * X.shape[1]))

    adata = sc.AnnData(X)
    adata = preprocess(adata)

    adata, exp_value, exp_enc_graph, exp_dec_graph = make_graph(adata)

