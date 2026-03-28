import scanpy as sc
import numpy as np
import pandas as pd
import anndata
sc_counts = pd.read_csv('raw_somatosensory_sc_exp.txt', sep='\t', index_col=0).T
sc_ad = anndata.AnnData(sc_counts)
# st_ad = sc.read_h5ad('../../../Data/DLPFC/rna/visium_human_DLPFC_concated.h5ad')
ad_norm = sc.pp.normalize_total(sc_ad, inplace=False)
ad_norm = sc.pp.log1p(ad_norm['X'])
sc_ad.layers['norm'] = ad_norm
sc_labels = pd.read_csv('somatosensory_sc_labels.txt', header=None).values.flatten()
sc_ad.obs['cell_type'] = sc_labels
celltype_key = 'cell_type'
sc.tl.rank_genes_groups(sc_ad, groupby=celltype_key, pts=True, layer='norm', use_raw=False, method='t-test')
marker_genes_dfs = []
for c in np.unique(sc_ad.obs[celltype_key]):
    tmp_marker_gene_df = sc.get.rank_genes_groups_df(sc_ad, group=c, pval_cutoff=0.01, log2fc_min=0.5)
    tmp_marker_gene_df.index = tmp_marker_gene_df.names
    tmp_marker_gene_df.loc[:, celltype_key] = c
    tmp_marker_gene_df = tmp_marker_gene_df[tmp_marker_gene_df['pct_nz_group'] > 0.1]
    tmp_marker_gene_df = tmp_marker_gene_df.sort_values('logfoldchanges', ascending=False)
    tmp_marker_gene_df = tmp_marker_gene_df.iloc[:200, :]
    marker_genes_dfs.append(tmp_marker_gene_df)
marker_gene_df = pd.concat(marker_genes_dfs, axis=0)
all_marker_genes = np.unique(marker_gene_df.names)
used_genes = all_marker_genes
print(len(used_genes))
gene_names = pd.DataFrame([], index=used_genes)
gene_names.to_csv('singlecell_hvg.csv')

