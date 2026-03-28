import numpy as np
import scanpy as sc
import pandas as pd
import anndata
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
sc_hvg = pd.read_csv('singlecell_hvg.csv', index_col=0).index.values
sample_list = ['151507', '151508', '151509', '151510', '151669', '151670', '151671', '151672', '151673', '151674', '151675', '151676']
for sp in sample_list:
    layer_sp =pd.read_csv(f'../origin/{sp}/{sp}_truth.txt', index_col=0, header=None,  names=['layer'], sep='\t')
    ad_sp = sc.read_visium(path=f'../origin/{sp}', count_file='filtered_feature_bc_matrix.h5')
    ad_sp.var_names_make_unique()
    ad_sp.obs = ad_sp.obs.join(layer_sp, how='left')
    ad_sp.obs['batch'] = sp
    ad_sp = ad_sp[:, sc_hvg].copy()
    sc.pp.filter_cells(ad_sp, min_genes=1)
    ad_sp.write(f'{sp}.h5ad')
    counts_df = pd.DataFrame(ad_sp.X.todense(), index=ad_sp.obs_names, columns=ad_sp.var_names)
    obs_df = ad_sp.obs
    counts_df.to_csv(f'{sp}_counts.csv')
    obs_df.to_csv(f'{sp}_obs.csv')

sc_ad = sc.read_h5ad('../rna/human_mtg_snrna_norm_by_exon.h5ad')
sc_ad = sc_ad[:, sc_hvg].copy()
sc.pp.filter_cells(sc_ad, min_genes=1)
sc_ad.write('sc_ad.h5ad')
sc_counts_df = pd.DataFrame(sc_ad.X.todense(), index=sc_ad.obs_names, columns=sc_ad.var_names)
sc_counts_df.to_csv('sc_counts.csv')
sc_obs_df = sc_ad.obs
sc_obs_df.to_csv('sc_obs.csv')

