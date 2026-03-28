import scanpy as sc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['lines.linewidth'] = 0.5
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['xtick.labelsize'] = 13    # x轴刻度字体
plt.rcParams['ytick.labelsize'] = 13   # y轴刻度字体
plt.rcParams['axes.titlesize'] = 12    # 标题字体
plt.rcParams['axes.labelsize'] = 13    # 坐标轴标签字体
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
trial = 0
sp = '151507'
vmax_expr = 1.0
vmin_prop = 1e-5
gene_celltype_pairs = [
    ('LINC00507', 'Exc L2-3 LINC00507 RPL9P17'),
    ('PVALB', 'Inh L1-3 PVALB WFDC2'),
    ('MOBP', 'Oligo L4-6 MOBP COL18A1')
]

st1 = sc.read_visium(f'../Data/DLPFC/origin/{sp}',
                     count_file='filtered_feature_bc_matrix.h5')
st1.var_names_make_unique()
layer_sp = pd.read_csv(f'../Data/DLPFC/origin/{sp}/{sp}_truth.txt',
                       index_col=0,
                       header=None,
                       names=['layer'],
                       sep='\t')
coo_raw = pd.DataFrame(st1.obsm['spatial'], index=st1.obs_names)

type_map = {'Layer_1': 0, 'Layer_2': 1, 'Layer_3': 2, 'Layer_4': 3, 'Layer_5': 4, 'Layer_6': 5, 'WM': 6}
type_cmap = plt.get_cmap('tab20', 7)

fig, axes = plt.subplots(3, 12, figsize=(12, 4.5))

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
method_names = list(all_method.values())
for pair_idx, (use_gene, use_celltype) in enumerate(gene_celltype_pairs):
    expr = st1[:, use_gene].X
    expr = expr.toarray().flatten()
    expr_log = np.log1p(expr)

    ax = axes[pair_idx][0]
    scatter = ax.scatter(coo_raw.iloc[:, 0], coo_raw.iloc[:, 1], c=layer_sp['layer'].map(type_map), cmap=type_cmap, s=0.3)
    ax.set_xlabel('Layer', fontsize=10, labelpad=0)
    ax.axis('off')
    ax = axes[pair_idx][1]
    im0 = ax.scatter(coo_raw.iloc[:, 0], coo_raw.iloc[:, 1], c=expr_log, s=0.3, cmap='viridis', vmin=vmin_prop, vmax=vmax_expr)
    ax.set_xlabel(f'{use_gene} Expression', fontsize=10, labelpad=0)
    ax.axis('off')

    for i, (path, name) in enumerate(all_method.items()):
        prd_path = f'../DLPFC-RNA/{path}/res/{trial}/prd.csv'
        df = pd.read_csv(prd_path, index_col=0)
        if (name == 'SpatialcoGCN') or (name == 'DOT') or (name == 'SPACEL') or (name == 'KanCell') or (
                name == 'KanCell'):
            df = df.div(df.sum(axis=1), axis=0)
        if name == 'DOT':
            df = df[df.index.str[5] == '7']
            df.index = df.index.str[7:]
        # elif name == 'ST-Deconv':
        #     df = df[df.index.str[-1] == '0']
        #     df.index = df.index.str[:-2]
        else:
            df = df[df.index.str[-1] == '7']
            df.index = df.index.str[:-7]

        gt_sub = layer_sp.copy()
        prd = df
        common_rows = gt_sub.index.intersection(prd.index).intersection(coo_raw.index)

        prd_sub = prd.loc[common_rows, use_celltype]
        coo_sub = coo_raw.loc[common_rows, :]
        ax = axes[pair_idx][i + 2]
        im = ax.scatter(coo_sub.iloc[:, 0], coo_sub.iloc[:, 1],
                        c=np.clip(prd_sub.values, vmin_prop, None),
                        cmap='plasma',
                        norm=LogNorm(vmin=vmin_prop, vmax=1),
                        s=0.3,
                        alpha=1)
        ax.axis('off')
        if pair_idx == 0:
            ax.set_title(name, pad=-2)

axes[0][0].set_title('Layer', pad=-2)
axes[0][1].set_title('Gene Expression', pad=-2)

fig.text(0.5, 0.675, '(a) Exc L2-3 LINC00507 RPL9P17', ha='center', fontsize=13)
fig.text(0.5, 0.385, '(b) Inh L1-3 PVALB WFDC2', ha='center', fontsize=13)
fig.text(0.5, 0.1, '(c) Oligo L4-6 MOBP COL18A1', ha='center', fontsize=13)

legend_type = [Line2D([0], [0], marker='o', color='w', label=cell_type,
                      markerfacecolor=type_cmap(type_map[cell_type]), markersize=8)
               for cell_type in type_map.keys()]
fig.legend(handles=legend_type, loc='lower center', ncol=7,
           bbox_to_anchor=(0.25, 0.009),
           handletextpad=0.3,    # 进一步减小标记与文本间距
           columnspacing=0.3,    # 进一步减小列间距
           handlelength=0.8,     # 进一步减小句柄长度
           borderpad=0.3,        # 减小图例边框内部填充
           labelspacing=0.3)     # 减小图例项之间的垂直间距

# 第一个颜色棒
cbar_ax1 = fig.add_axes((0.48, 0.05, 0.24, 0.03))
cbar1 = fig.colorbar(im0, cax=cbar_ax1, orientation='horizontal')
cbar1.set_label('Gene Expression Level', labelpad=0.5)
cbar1.ax.set_xticks([])
cbar1.ax.tick_params(axis='x', which='both', length=0, width=0)  # 添加 width=0

# 第二个颜色棒 - 使用不同的变量名
cbar_ax2 = fig.add_axes((0.73, 0.05, 0.24, 0.03))
cbar2 = fig.colorbar(im, cax=cbar_ax2, orientation='horizontal')
cbar2.set_label('Predicted Cell Type Proportion', labelpad=0)
cbar2.ax.set_xticks([])
cbar2.ax.tick_params(axis='x', which='both',
                    length=0,      # 刻度线长度为0
                    width=0,       # 刻度线宽度为0
                    bottom=False)  # 关闭底部刻度

plt.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.125, wspace=0.05, hspace=0.22)
plt.savefig('fig12_DLPFC', dpi=300, bbox_inches='tight')
plt.show()
