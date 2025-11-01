import torch
from torch import nn
import dgl
from dgl import function as fn
from .decoder import DotDecoder, GMFDecoder, ZINBDecoder
import torch.nn.functional as F

class AttentionFusionModule(nn.Module):
    def __init__(self, feature_dim, feature_num=2):
        super(AttentionFusionModule, self).__init__()
        self.attention_network = nn.Sequential(
            nn.Linear(feature_num * feature_dim, feature_dim),
            nn.Tanh(),
            nn.Linear(feature_dim, feature_num),
            nn.Softmax(dim=-1)
        )
        self.feature_num = feature_num

    def forward(self, z: list):
        combined = torch.cat(z, dim=1)
        attention_weights = self.attention_network(combined)
        weighted_z = []
        for i in range(0, self.feature_num):
            weighted_z_i = attention_weights[:, i:i + 1] * z[i]
            weighted_z.append(weighted_z_i)

        fused_z = sum(weighted_z)

        return fused_z


class q_distribution(nn.Module):
    def __init__(self, centers):
        super(q_distribution, self).__init__()
        self.cluster_centers = centers

    def forward(self, z):
        q = 1.0 / (1.0 + torch.sum(torch.pow(z.unsqueeze(1) - self.cluster_centers, 2), 2))
        q = (q.t() / torch.sum(q, 1)).t()

        return q


class LightGraphConv(nn.Module):
    def __init__(self,
                 drop_out=0.1):
        """Light Graph Convolution

        Paramters
        ---------
        drop_out : float
            dropout rate (neighborhood dropout)
        """
        super().__init__()
        self.dropout = nn.Dropout(drop_out)

    def forward(self, graph, feats):
        """Apply Light Graph Convoluiton to specific edge type {r}

        Paramters
        ---------
        graph : dgl.graph
        src_feats : torch.FloatTensor
            source node features

        ci : torch.LongTensor
            in-degree of sources ** (-1/2)
            shape : (n_sources, 1)
        cj : torch.LongTensor
            out-degree of destinations ** (-1/2)
            shape : (n_destinations, 1)

        Returns
        -------
        output : torch.FloatTensor
            output features

        Notes
        -----
        1. message passing
            MP_{j -> i, r} = h_{j} / ( N_{i, r} * N_{j, r} )
                where N_{i, r} ; number of neighbors_{i, r} ** (1/2)
        2. aggregation
            \sum_{j \in N(i), r} MP_{j -> i, r}
        """
        if isinstance(feats, tuple):
            src_feats, dst_feats = feats

        with graph.local_scope(): ###局部作用域
            cj = graph.srcdata['cj']
            ci = graph.dstdata['ci']

            cj_dropout = self.dropout(cj)
            weighted_feats = torch.mul(src_feats, cj_dropout)
            graph.srcdata['h'] = weighted_feats

            graph.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'out'))
            out = torch.mul(graph.dstdata['out'], ci)

        return out


class LightGCNLayer(nn.Module):
    def __init__(self,
                 drop_out=0.1):
        super().__init__()
        """LightGCN Layer

        edge_types : list
            all edge types
        drop_out : float
            dropout rate (feature dropout)
        """

        conv = {}

        conv1 = {
            'exp1': LightGraphConv(drop_out=drop_out),
            'reverse-exp1':LightGraphConv(drop_out=drop_out)
        }
        conv2 = {
            'exp2': LightGraphConv(drop_out=drop_out),
            'reverse-exp2':LightGraphConv(drop_out=drop_out)
        }

        self.conv1 = dgl.nn.HeteroGraphConv(conv1, aggregate='mean')
        self.conv2 = dgl.nn.HeteroGraphConv(conv2, aggregate='mean')

        self.feature_dropout = nn.Dropout(drop_out)
        self.normed_adj_u, self.normed_adj_v = None, None

    def forward(self, graph, ufeats, ifeats):
        """
        Paramters
        ---------
        graph : dgl.graph
        ufeats, ifeats : torch.FloatTensor
            node features
        ckey, gkey : str
            target node types

        Returns
        -------
        ufeats, ifeats : torch.FloatTensor
            output features

        Notes
        -----
        1. message passing
            MP_{i} = \{ MP_{i, r_{1}}, MP_{i, r_{2}}, ... \}
        2. aggregation
            h_{i} = \sigma_{j \in N(i) , r} MP_{i, j, r}
        """
        feats1 = {'cell1': ufeats[0], 'feature1': ifeats[0]}
        feats2 = {'cell2': ufeats[1], 'feature2': ifeats[1]}

        out1 = self.conv1(graph, feats1)
        out2 = self.conv2(graph, feats2)

        return [out1['cell1'],  out2['cell2']], [out1['feature1'], out2['feature2']]

class LightGCN(nn.Module):
    def __init__(self,
                 n_layers,
                 n_cells,
                 n_features,
                 drop_out,
                 feats_dim,
                 decoder='Dot',
                 learnable_weight=False,
                 fuse_weight=False,
                 n_clusters=2):
        super().__init__()
        """LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation
        paper : https://arxiv.org/pdf/2002.02126.pdf

        n_layers : int
            number of GCMC layers
        edge_types : list
            all edge types
        drop_out : float
            dropout rate (neighbors)
        learnable_weight : boolean
            whether to learn weights for embedding aggregation
            if False, use 1/n_layers
        """

        self.n_cells = n_cells
        self.n_features = n_features

        self.cell_feature = nn.ParameterList([nn.Parameter() for _ in range(2)])
        self.feature_feature = nn.ParameterList([nn.Parameter() for _ in range(2)])

        for i in range(2):
            self.cell_feature[i] = nn.Parameter(torch.Tensor(self.n_cells, feats_dim))
            self.feature_feature[i] = nn.Parameter(torch.Tensor(self.n_features[i], feats_dim))

        self.attention_fusion = AttentionFusionModule(feats_dim, feature_num=2)

        self.pred_pos = [None] * 2
        self.pred_neg = [None] * 2
        self.u_hidden = [None] * 2
        self.h_cell = [None] * 2
        self.i_hidden = [None] * 2
        self.h_feature = [None] * 2

        #nn.init.xavier_uniform_(self.cell_feature)
        for i in range(2):
            nn.init.xavier_uniform_(self.cell_feature[i])
            nn.init.xavier_uniform_(self.feature_feature[i])

        self.n_layers = n_layers
        self.encoders = nn.ModuleList()
        for _ in range(n_layers):
            self.encoders.append(LightGCNLayer( drop_out=drop_out))

        if self.n_layers == 2:
            self.weights1 = torch.tensor([1. / 3, 1. / 3, 1. / 3])
            self.weights2 = torch.tensor([1. / 3, 1. / 3, 1. / 3])
        else:
            self.weights = torch.tensor([1., 1. / 2, 1., 1. / 2, 1.])

        self.weights_relation_1 = torch.tensor([1./2, 1./2])
        self.weights_relation_2 = torch.tensor([1./2, 1./2])

        if learnable_weight:
            self.weights1 = nn.Parameter(self.weights1)
            self.weights2 = nn.Parameter(self.weights2)

            self.weights_relation_1 = nn.Parameter(self.weights_relation_1)
            self.weights_relation_2 = nn.Parameter(self.weights_relation_2)

        if decoder == 'Dot':
            self.decoder = DotDecoder()
        elif decoder == 'GMF':
            self.decoder = GMFDecoder(feats_dim=feats_dim)
        elif decoder == 'ZINB':
            self.decoder1 = ZINBDecoder(feats_dim=feats_dim)
            self.decoder2 = ZINBDecoder(feats_dim=feats_dim)

        for p, q in self.decoder1.named_parameters():  ##初始化decoder参数
            if 'weight' in p:
                nn.init.kaiming_normal_(q)
            elif 'bias' in p:
                nn.init.constant_(q, 0)
        for p, q in self.decoder2.named_parameters():  ##初始化decoder参数
            if 'weight' in p:
                nn.init.kaiming_normal_(q)
            elif 'bias' in p:
                nn.init.constant_(q, 0)

    def encode(self, relation_mat, graph, ufeats, ifeats):
        self.u_hidden[0] = self.weights1[0] * ufeats[0]  ## cell1
        self.i_hidden[0] = self.weights1[0] * ifeats[0]  ## gene
        self.u_hidden[1] = self.weights2[0] * ufeats[1]  ## cell2
        self.i_hidden[1] = self.weights2[0] * ifeats[1]  ## peak/adt

        for w1, w2,encoder,wr_1,wr_2 in zip(self.weights1[1:], self.weights2[1:],self.encoders,self.weights_relation_1[:],self.weights_relation_2[:]):
            ufeats, ifeats = encoder(graph, ufeats, ifeats)

            f_1 = ifeats[0] + torch.mm(relation_mat, ifeats[1])
            f_2 = ifeats[1] + torch.mm(torch.transpose(relation_mat, 0, 1), ifeats[0])

            ifeats[0] = f_1
            ifeats[1] = f_2

            self.u_hidden[0] = self.u_hidden[0] + w1 * ufeats[0]
            self.i_hidden[0] = self.i_hidden[0] + w1 * ifeats[0]
            self.u_hidden[1] = self.u_hidden[1] + w2 * ufeats[1]
            self.i_hidden[1] = self.i_hidden[1] + w2 * ifeats[1]

        return self.u_hidden, self.i_hidden

    def decode(self, pos_graph, neg_graph, ufeats, ifeats):
        self.pred_pos[0] = self.decoder1(pos_graph[0], ufeats[0], ifeats[0], 'cell1', 'feature1')
        self.pred_neg[0] = self.decoder1(neg_graph[0], ufeats[0], ifeats[0], 'cell1', 'feature1')
        self.pred_pos[1] = self.decoder2(pos_graph[1], ufeats[1], ifeats[1], 'cell2', 'feature2')
        self.pred_neg[1] = self.decoder2(neg_graph[1], ufeats[1], ifeats[1], 'cell2', 'feature2')

        return self.pred_pos, self.pred_neg

    def forward(self,
                relation_mat,
                enc_graph,
                pos_graph,
                neg_graph=None):

        ufeats, ifeats = self.encode(relation_mat, enc_graph, self.cell_feature, self.feature_feature)

        self.emb_cell_fuse = ufeats
        self.emb_cell_1 = ufeats[0]
        self.emb_cell_2 = ufeats[1]

        self.emb_gene = ifeats[0]
        self.emb_peak = ifeats[1]

        if neg_graph:
                pred_pos, pred_neg = self.decode(pos_graph, neg_graph, ufeats, ifeats)
                return pred_pos, pred_neg
        else:
            self.pred_pos[0] = self.decoder1(pos_graph[0], ufeats[0], ifeats[0], "cell1", "feature1")
            self.pred_pos[1] = self.decoder2(pos_graph[1], ufeats[1], ifeats[1], "cell2", "feature2")

        return self.pred_pos


