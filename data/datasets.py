import dgl
import torch
import numpy as np
from sklearn.decomposition import PCA

def make_graph(X, Y=None, threshold=0, dim=50, same_edge_values=False, edge_norm=False):
    num_genes = X.shape[1]
    num_cells = X.shape[0]
    graph = dgl.DGLGraph()
    gene_ids = torch.arange(X.shape[1], dtype=torch.int32).unsqueeze(-1)
    graph.add_nodes(num_genes, {'id': gene_ids})
    row_idx, gene_idx = np.nonzero(X > threshold)

    # #normalize_weights
    X1 = np.log1p(X)
    gene_factor = np.max(X1, axis=1, keepdims=True)

    X1 = X1 / (gene_factor + 1e-6)

    non_zeros = X1[(row_idx, gene_idx)]  # non-zero values

    cell_idx = row_idx + graph.number_of_nodes()  # cell_index
    cell_ids = torch.tensor((torch.arange(X.shape[0]) + X.shape[1]), dtype=torch.int32).unsqueeze(-1)
    graph.add_nodes(len(cell_ids), {'id': cell_ids})

    if same_edge_values:
        graph.add_edges(
            gene_idx, cell_idx, {
                'weight':
                    torch.tensor(np.ones_like(non_zeros),
                                 dtype=torch.float32).unsqueeze(1)
            })
    else:
        graph.add_edges(
            gene_idx, cell_idx, {
                'weight':
                    torch.tensor(non_zeros, dtype=torch.float32).unsqueeze(1)
            })

    # first scale,then pca to get features of genes and cells
    nX = ((X1 - np.mean(X1, axis=0)) / np.std(X1, axis=0))
    gene_feat = PCA(dim, random_state=1).fit_transform(nX.T).astype(float)
    cell_feat = X1.dot(gene_feat).astype(float)

    graph.ndata['features'] = torch.cat([torch.from_numpy(gene_feat),
                                         torch.from_numpy(cell_feat)],
                                        dim=0)

    if Y is not None:
        graph.ndata['label'] = torch.tensor([-1] * num_genes + list(np.array(Y).astype(int)),
                                            dtype=torch.long)  # [gene_num+train_num]
    else:
        graph.ndata['label'] = torch.tensor(
            [-1] * num_genes + [np.nan] * len(X))

    ##add information
    graph.edata['cell'] = torch.tensor(cell_idx)
    graph.edata['gene'] = torch.tensor(gene_idx)

    in_degrees = graph.in_degrees()
    # Edge normalization
    if edge_norm:
        for i in range(graph.number_of_nodes()):
            src, dst, in_edge_id = graph.in_edges(i, form='all')
            if src.shape[0] == 0:
                continue
            edge_w = graph.edata['weight'][in_edge_id]
            graph.edata['weight'][in_edge_id] = in_degrees[i] * edge_w / torch.sum(
                edge_w)

    return graph
