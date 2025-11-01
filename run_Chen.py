import numpy as np
import scanpy as sc
from train.scMOG import scMOG,louvain
from train.utils import calculate_metric
from data.data_utils import preprocess, lsi
import warnings
warnings.filterwarnings('ignore')

adata_CG = sc.read_h5ad("./dataset/scglue/Chen-2019-RNA.h5ad")
adata_CP = sc.read_h5ad("./dataset/scglue/Chen-2019-ATAC.h5ad")
adata_new_relation=sc.read_h5ad('./gene_peak_relation_mat/Chen_relation.h5ad')

adata_CG.obs.rename(columns={'cell_type': 'celltype'}, inplace=True)
adata_CP.obs.rename(columns={'cell_type': 'celltype'}, inplace=True)

adata_CP = lsi(adata_CP)
adata_CG = preprocess(adata_CG,type="rna")
adata_CP = preprocess(adata_CP,type="atac")

sc.pp.highly_variable_genes(adata_CG, n_top_genes=3000, flavor='seurat_v3')
highly_variable_CG = adata_CG.var['highly_variable']
adata_CG = adata_CG[:, adata_CG.var['highly_variable']]

sc.pp.highly_variable_genes(adata_CP, n_top_genes=3000, flavor='seurat_v3')
highly_variable_CP = adata_CP.var['highly_variable']
adata_CP = adata_CP[:, adata_CP.var['highly_variable']]

highly_variable = [highly_variable_CG, highly_variable_CP]

adata = scMOG(
                adata_CG,
                adata_CP,
                adata_new_relation,
                cl_type='celltype',
                highly_variable=highly_variable,
                feats_dim=64,
                lr=0.1,
                n_layers=2,
                drop_out=0.1,
                decoder='ZINB',
                gamma=1,
                log_interval=10,
                iteration=600,
                sample_rate=0.1,
                learnable_w=True,
                fuse_w=False,
                recon_ratio=1.,
                cl_ratio=1.,
                redundant_ratio=1.,
                mnn_components=20,
                mnn_k=20,
                k_to_m_ratio=0.1,
                knn_k=20,
                margin=1.,
                resolution_l=0.5,
                resolution_preclus=0.2
                )

adata.obs['celltype'] = adata.obs['celltype'].astype('category')
# louvain
adata = louvain(adata, resolution=0.6, use_rep='feat_CG')
y_pred_l = np.array(adata.obs['louvain'])
print('Number of clusters identified by Louvain is {}'.format(len(np.unique(y_pred_l))))

cell_type = adata.obs['celltype'].values
acc, nmi, ari = calculate_metric(cell_type, y_pred_l)
print("ACC:", acc)
print("NMI:", nmi)
print("ARI:", ari)