import torch
import numpy as np
import scipy.sparse as sp
from torch.nn import functional as F

def identity_mapping(x):
    return x

activation_map = {
    'relu' : F.relu,
    'leaky' : F.leaky_relu,
    'selu' : F.selu,
    'sigmoid' : F.sigmoid,
    'tanh' : F.tanh,
    'none' : identity_mapping
}

def sparse_to_torch(sp,device):
    coo = sp.tocoo()
    values = torch.FloatTensor(coo.data)
    indices = torch.LongTensor(np.vstack((coo.row, coo.col)))
    shape = coo.shape

    return torch.sparse.FloatTensor(indices, values, torch.Size(shape),)

def get_degree_inv(graph, edge_types, reverse):
    if reverse:
        degree = sum(graph.in_degrees(etype = str(etype)) for etype in edge_types)
    else:
        degree = sum(graph.out_degrees(etype = str(etype)) for etype in edge_types)

    degree_inv = torch.pow(degree, -0.5)
    degree_inv[torch.isinf(degree_inv)] = 0.
    # D_inv = torch.diag(degree_inv)#sp.diags(degree_inv.cpu().numpy())
    n_dots = len(degree_inv)
    idx = [list(range(n_dots)),list(range(n_dots))]

    return torch.sparse_coo_tensor(idx, degree_inv, (n_dots, n_dots))


def get_adjacency(graph, edge_types, ckey = 'cell', gkey = 'gene'):
    n_cells, n_genes = graph.num_nodes(ckey), graph.num_nodes(gkey)

    adj_uv = torch.sparse_coo_tensor(size = (n_cells, n_genes))
    for etype in edge_types:
        adj_uv += graph.adjacency_matrix(etype = str(etype))

    return adj_uv.to(graph.device)

def degree_noramlization(graph, edge_types, ckey = 'cell', gkey = 'gene'):
    adj_uv = get_adjacency(graph, edge_types, ckey, gkey)
    degree_u = get_degree_inv(graph, edge_types, False)
    degree_v = get_degree_inv(graph, edge_types, True)

    normed_adj_u = torch.sparse.mm(degree_u, adj_uv)
    normed_adj_u = torch.sparse.mm(normed_adj_u, degree_v)

    normed_adj_v = torch.sparse.mm(degree_v, adj_uv.t())
    normed_adj_v = torch.sparse.mm(normed_adj_v, degree_u)

    return normed_adj_u, normed_adj_v

def add_degree(graph, edge_types=['exp1','exp2'],symmetric = True, n_cells = None, n_genes = None):
    def _calc_norm(x):
        x = x.numpy().astype('float32')
        x[x == 0.] = np.inf
        x = torch.FloatTensor(1. / np.sqrt(x))

        return x.unsqueeze(1)

    feature1_ci = []
    feature1_cj = []
    feature2_ci = []
    feature2_cj = []
    cell1_ci = []
    cell1_cj = []
    cell2_ci = []
    cell2_cj = []
    for r in ['exp1']:
        cell1_ci.append(graph[f'reverse-{r}'].in_degrees())##细胞入度
        feature1_ci.append(graph[f'{r}'].in_degrees())##基因入度

        if symmetric:
            cell1_cj.append(graph[f'{r}'].out_degrees())##细胞出度
            feature1_cj.append(graph[f'reverse-{r}'].out_degrees())##基因出度

    cell1_ci = _calc_norm(sum(cell1_ci))##开根号取倒数
    feature1_ci = _calc_norm(sum(feature1_ci))
    if symmetric:
        cell1_cj = _calc_norm(sum(cell1_cj))
        feature1_cj = _calc_norm(sum(feature1_cj))
    else:
        cell1_cj = torch.ones((n_cells,))
        feature1_cj = torch.ones((n_genes,))

    graph.nodes['cell1'].data.update({'ci': cell1_ci, 'cj': cell1_cj})
    graph.nodes['feature1'].data.update({'ci': feature1_ci, 'cj': feature1_cj})


    for r in ['exp2']:
        cell2_ci.append(graph[f'reverse-{r}'].in_degrees())
        feature2_ci.append(graph[f'{r}'].in_degrees())

        if symmetric:
            cell2_cj.append(graph[f'{r}'].out_degrees())
            feature2_cj.append(graph[f'reverse-{r}'].out_degrees())

    cell2_ci = _calc_norm(sum(cell2_ci))
    feature2_ci = _calc_norm(sum(feature2_ci))

    if symmetric:
        cell2_cj = _calc_norm(sum(cell2_cj))
        feature2_cj = _calc_norm(sum(feature2_cj))
    else:
        cell2_cj = torch.ones((n_cells,))
        feature2_cj = torch.ones((n_genes,))

    graph.nodes['cell2'].data.update({'ci': cell2_ci, 'cj': cell2_cj})
    graph.nodes['feature2'].data.update({'ci': feature2_ci, 'cj': feature2_cj})







