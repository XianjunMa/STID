import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 15
plt.rcParams['lines.linewidth'] = 0.5
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['xtick.labelsize'] = 15   # x轴刻度字体
plt.rcParams['ytick.labelsize'] = 15   # y轴刻度字体
plt.rcParams['axes.titlesize'] = 13   # 标题字体
plt.rcParams['axes.labelsize'] = 15    # 坐标轴标签字体
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

all_ct = ['Astrocyte', 'Endothelial', 'Excitatory', 'Inhibitory', 'Microglia', 'OD']
cell_type = 'Astrocyte'
trial = 0
gt_raw = pd.read_csv('../Data/MERFISH/simMERFISH_20_spot_topics.csv', index_col=0)
coo_raw = pd.read_csv('../Data/MERFISH/simMERFISH_20_spot_coo.csv', index_col=0)
eps = 100
min_samples = 5
clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(coo_raw.values)
coo_raw['cluster'] = clustering.labels_
coo_raw = coo_raw[coo_raw['cluster'] == 0]
common_rows_gt = gt_raw.index.intersection(coo_raw.index)
gt_sub = gt_raw.loc[common_rows_gt, cell_type]
coo_sub = coo_raw.loc[common_rows_gt, ['X', 'Y']]

fig, axes = plt.subplots(1, 11, figsize=(12, 2))
axes = axes.flatten()
ax_gt = axes[0]
sc_plot = ax_gt.scatter(coo_sub['X'], coo_sub['Y'], c=gt_sub.values, cmap='viridis', s=0.3, vmin=0, vmax=1, alpha=0.5)
ax_gt.axis('off')
ax_gt.set_title('Ground Truth', pad=-2)

all_method = {'SPACEL_res': 'SPACEL',
              'STEM_res':'STEM',
              'SpatialDDLS_res':'SpatialDDLS',
              'SpatialcoGCN_res':'SpatialcoGCN',
              'SpatialPrompt_res':'SpatialPrompt',
              'DOT_res':'DOT',
              'NLSDeconv_res':'NLSDeconv',
              'KanCell_res':'KanCell',
              'STCGAN_res':'STCGAN',
              'OURS_new':'ST-Deconv'}

for i, (path, name) in enumerate(all_method.items()):
    prd_path = f'../MERFISH-RNA/{path}/res/{trial}/prd.csv'
    prd = pd.read_csv(prd_path, index_col=0)
    if (name == 'SpatialcoGCN') or (name == 'DOT'):
        prd = prd.div(prd.sum(axis=1), axis=0)

    common_rows = prd.index.intersection(coo_raw.index)

    prd_sub = prd.loc[common_rows, cell_type]
    coo_sub = coo_raw.loc[common_rows, ['X', 'Y']]
    ax = axes[i + 1]
    ax.scatter(coo_sub['X'], coo_sub['Y'], c=prd_sub.values, cmap='viridis', s=0.3, vmin=0, vmax=1, alpha=0.5)
    ax.axis('off')
    ax.set_title(name, pad=-2)


cbar_ax = fig.add_axes((0.25, 0.15, 0.5, 0.05))
cbar = fig.colorbar(sc_plot, cax=cbar_ax, orientation='horizontal')
cbar.set_label('Proportion')
cbar.ax.xaxis.set_ticks_position('bottom')
cbar.ax.xaxis.set_label_position('bottom')
cbar.set_label('Proportion', labelpad=-5)
cbar.ax.tick_params(axis='x', which='major', pad=-2)
plt.subplots_adjust(left=0.01, right=0.99, top=0.8, bottom=0.2, wspace=0.05, hspace=0)
plt.savefig(f'fig7_{cell_type}', dpi=300, bbox_inches='tight')
plt.show()
