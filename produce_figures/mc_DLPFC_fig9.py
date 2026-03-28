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
use_bt = 151507

method_mapping = {
    'stClusters': 'stCluster',
    'spagcns': 'SpaGCN',
    'deepsts': 'DeepST',
    'precasts': 'PRECAST',
    'graphsts': 'GraphST',
    'spirals': 'SPIRAL',
    'STG3Nets': 'STG3Net',
    'spatialigns': 'spatiAlign',
    'ours_new': 'ST-Integrate'
}

f, ax = plt.subplots(1, 10, figsize=(12, 2))
type_cmap = plt.get_cmap('tab20', 7)
type_map = {'Layer_1': 0, 'Layer_2': 1, 'Layer_3': 2, 'Layer_4': 3, 'Layer_5': 4, 'Layer_6': 5, 'WM': 6}

meta_ours = pd.read_csv(f'../DLPFC-S4D1/ours_new/res/meta_file.csv', index_col=0)
meta_ours.dropna(inplace=True)
meta_ours = meta_ours[meta_ours['batch'] == use_bt]
coo = meta_ours[['x', 'y']].values
type_label = meta_ours.loc[:, 'celltype'].map(type_map).values

ax[0].scatter(coo[:, 0], coo[:, 1], c=type_cmap(type_label), s=2, alpha=0.6, linewidths=0)
ax[0].axis('off')
ax[0].set_title('Ground Truth', fontsize=l_size)

ax = ax.flatten()

color_remap_df = pd.read_csv('label_map_DLPFC.csv')
for i, methods in enumerate(method_mapping.keys()):
    meta = pd.read_csv(f'../DLPFC-S4D1/{methods}/res/meta_file.csv', index_col=0)
    meta = meta[meta['batch'] == use_bt]
    coo = meta[['x', 'y']].values
    type_label = meta.loc[:, use_trail].map(color_remap_df[methods])
    ax[i + 1].scatter(coo[:, 0], coo[:, 1], c=type_cmap(type_label), s=2, alpha=0.6, linewidths=0)
    ax[i + 1].axis('off')
    ax[i + 1].set_title(f'{method_mapping[methods]}', fontsize=l_size)

legend_type = [Line2D([0], [0], marker='o', color='w', label=cell_type,
                      markerfacecolor=type_cmap(type_map[cell_type]),
                      markersize=l_size, markeredgewidth=0.5)
               for cell_type in type_map.keys()]
f.legend(handles=legend_type, loc='lower center',
         ncol=7, bbox_to_anchor=(0.5, -0.05), prop={'size': l_size},
         handletextpad=0.3,  # 进一步减小标记与文本间距
         # columnspacing=0.3,  # 进一步减小列间距
         handlelength=0.8,  # 进一步减小句柄长度
         borderpad=0.3,  # 减小图例边框内部填充
         labelspacing=0.3)

plt.subplots_adjust(left=0.01, right=0.99, top=0.8, bottom=0.175, wspace=0.025, hspace=0)
plt.savefig('fig9_mc', dpi=300, bbox_inches='tight')
plt.show()
