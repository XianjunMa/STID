import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams['font.size'] = 15
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['lines.linewidth'] = 0.5
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['patch.linewidth'] = 0.5
l_size = 15
use_trail = 'trial_0'

method_mapping = {
    'stClusters': 'stCluster',
    'spagcns': 'SpaGCN',
    'deepsts': 'DeepST',
    'precasts': 'PRECAST',
    'graphsts': 'GraphST',
    'spirals': 'SPIRAL',
    'STG3Nets': 'STG3Net',
    'spatialigns': 'spatiAlign',
}
color_remap_df = pd.read_csv('label_map_MOB.csv')
f, ax = plt.subplots(2, 10, figsize=(12, 3))
type_cmap = plt.get_cmap('tab10', 8)
type_map = {
    'Meninges': 0,      # 脑膜 - 最外层
    'ONL': 1,           # 嗅神经层 (Olfactory Nerve Layer) - 实际上是最外层之一
    'GL': 2,            # 小球层 (Glomerular Layer)
    'EPL': 3,           # 外丛状层 (External Plexiform Layer)
    'MCL': 4,           # 僧帽细胞层 (Mitral Cell Layer)
    'GCL': 5,           # 颗粒细胞层 (Granular Cell Layer)
    'OPL': 3,           # 外颗粒层 (Outer Plexiform Layer) - 重复或别名
    'SEZ': 6,           # 室管膜下区 (Subependymal Zone)
}
meta_ours = pd.read_csv(f'../Mouse OB/ours_new/res/meta_file.csv', index_col=0)
meta_ours = meta_ours[meta_ours['celltype'] != 'Low_Quality']
meta_ours.dropna(inplace=True)
meta_bgi = meta_ours[meta_ours['batch'] == 'BGI']
print(meta_bgi['celltype'].value_counts())
coo = meta_bgi[['x', 'y']].values
type_label = meta_bgi['celltype'].map(type_map).values
cluster_label = meta_bgi[use_trail].map(color_remap_df['ours_no_gan'])
ax[0][0].scatter(coo[:, 0], coo[:, 1], c=type_cmap(type_label), s=1, alpha=0.6, linewidths=0)
ax[0][0].axis('off')
ax[0][0].set_title('Ground Truth', fontsize=l_size)
ax[0][9].scatter(coo[:, 0], coo[:, 1], c=type_cmap(cluster_label), s=1, alpha=0.6, linewidths=0)
ax[0][9].axis('off')
ax[0][9].set_title('ST-Integrate', fontsize=l_size)
meta_slide = meta_ours[meta_ours['batch'] == 'SlideV2']
print(meta_slide['celltype'].value_counts())
coo = meta_slide[['x', 'y']].values
type_label = meta_slide['celltype'].map(type_map).values
cluster_label = meta_slide[use_trail].map(color_remap_df['ours_no_gan'])
ax[1][0].scatter(coo[:, 0], coo[:, 1], c=type_cmap(type_label), s=0.5, alpha=0.3, linewidths=0)
ax[1][0].axis('off')
ax[1][9].scatter(coo[:, 0], coo[:, 1], c=type_cmap(cluster_label), s=0.5, alpha=0.3, linewidths=0)
ax[1][9].axis('off')



for i, methods in enumerate(method_mapping.keys()):
    meta_all = pd.read_csv(f'../Mouse OB/{methods}/res/meta_file.csv', index_col=0)
    meta_all = meta_all[meta_all['celltype'] != 'Low_Quality']
    meta = meta_all[meta_all['batch'] == 'bgi']
    coo = meta[['x', 'y']].values
    type_label = meta.loc[:, use_trail].map(color_remap_df[methods])
    ax[0][i + 1].scatter(coo[:, 0], coo[:, 1], c=type_cmap(type_label), s=1, alpha=0.6, linewidths=0)
    ax[0][i + 1].axis('off')
    ax[0][i + 1].set_title(f'{method_mapping[methods]}', fontsize=l_size)
    meta = meta_all[meta_all['batch'] == 'slide']
    coo = meta[['x', 'y']].values
    type_label = meta.loc[:, use_trail].map(color_remap_df[methods])
    ax[1][i + 1].scatter(coo[:, 0], coo[:, 1], c=type_cmap(type_label), s=0.5, alpha=0.3, linewidths=0)
    ax[1][i + 1].axis('off')
type_map = {
    'Meninges': 0,      # 脑膜 - 最外层
    'ONL': 1,           # 嗅神经层 (Olfactory Nerve Layer) - 实际上是最外层之一
    'GL': 2,            # 小球层 (Glomerular Layer)
    'EPL': 3,           # 外丛状层 (External Plexiform Layer)
    'MCL': 4,           # 僧帽细胞层 (Mitral Cell Layer)
    'GCL': 5,           # 颗粒细胞层 (Granular Cell Layer)
    'SEZ': 6,           # 室管膜下区 (Subependymal Zone)
}
legend_type = [Line2D([0], [0], marker='o', color='w', label=cell_type,
                      markerfacecolor=type_cmap(type_map[cell_type]),
                      markersize=l_size, markeredgewidth=0.5)
               for cell_type in type_map.keys()]
f.legend(handles=legend_type, loc='lower center',
         ncol=7, bbox_to_anchor=(0.5, -0.02), prop={'size': l_size},
         handletextpad=0.3,  # 进一步减小标记与文本间距
         # columnspacing=0.3,  # 进一步减小列间距
         handlelength=0.8,  # 进一步减小句柄长度
         borderpad=0.3,  # 减小图例边框内部填充
         labelspacing=0.3)

plt.subplots_adjust(left=0.01, right=0.99, top=0.85, bottom=0.15, wspace=0.05, hspace=0.05)
plt.savefig('fig5_mc', dpi=300, bbox_inches='tight')
plt.show()
