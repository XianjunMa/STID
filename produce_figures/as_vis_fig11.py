import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 设置全局样式（与原始代码一致）
plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['lines.linewidth'] = 0.5
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['xtick.major.width'] = 0.5
plt.rcParams['ytick.major.width'] = 0.5

meta1 = []  # 前缀：sp + '_' + index
meta2 = []  # 后缀：index + '_' + sp
meta3 = []

sp_list = ['151507', '151508', '151509', '151510']

for idx, sp in enumerate(sp_list):
    meta_i = pd.read_csv(f'../Data/DLPFC/pped/{sp}_obs.csv', index_col=0)
    meta1_i = meta_i.copy()
    meta1_i.index = sp + '_' + meta1_i.index
    meta2_i = meta_i.copy()
    meta2_i.index = meta2_i.index + '_' + sp
    meta3_i = meta_i.copy()
    meta3_i.index = meta3_i.index + '-' + sp
    meta1.append(meta1_i)
    meta2.append(meta2_i)
    meta3.append(meta3_i)
meta1 = pd.concat(meta1)
meta2 = pd.concat(meta2)
meta3 = pd.concat(meta3)
all_acc = []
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

all_as_scores = pd.DataFrame(index=method_names)

for path, name in all_method.items():
    if name == 'DOT':
        meta = meta1.copy()
    elif name == 'ST-Deconv':
        meta = meta3.copy()
    else:
        meta = meta2.copy()

    as_scores = []
    for trial in range(10):
        prd_path = f'../DLPFC-RNA/{path}/res/{trial}/prd.csv'
        res = pd.read_csv(prd_path, index_col=0)

        if (name == 'SpatialcoGCN') or (name == 'DOT') or (name == 'SPACEL') or (name == 'KanCell'):
            res = res.div(res.sum(axis=1), axis=0)

        exc_genes = res.columns.copy()
        com_idx = res.index.intersection(meta.index)
        res = res.loc[com_idx]
        meta = meta.loc[com_idx]

        layer_mapping = {
            'Layer_1': 1,
            'Layer_2': 2,
            'Layer_3': 3,
            'Layer_4': 4,
            'Layer_5': 5,
            'Layer_6': 6,
            'WM': -1
        }
        meta['layer_guess'] = meta['layer'].map(layer_mapping)
        res['layer_guess'] = meta.loc[res.index, 'layer_guess']

        acc_val = []
        for gene in exc_genes:
            layers = gene.split(' ')[1].split('-')
            if len(layers) > 1:
                layers_int = np.arange(int(layers[0][1]), int(layers[1]) + 1)
            else:
                layers_int = [int(layers[0][1])]

            same_l = res['layer_guess'].isin(layers_int)
            same_spot = res.loc[same_l, gene]
            total_gene_sum = res[gene].sum()

            if total_gene_sum == 0 or pd.isna(total_gene_sum):
                acc_val.append(0.0)
            else:
                numerator = same_spot.sum()
                if pd.isna(numerator):
                    acc_val.append(0.0)
                else:
                    acc_val.append(numerator / total_gene_sum)

        acc_mean = np.array(acc_val).mean()
        all_as_scores.loc[name, str(trial)] = acc_mean

# 生成颜色（保持与原始代码一致）
methods = all_as_scores.index
colors = plt.cm.Set3(np.linspace(0, 1, len(methods)))

# 计算统计量（均值、标准差、95%置信区间）
def calculate_stats(data_series):
    values = data_series.values
    mean_val = np.mean(values)
    std_val = np.std(values, ddof=1)  # 样本标准差
    n = len(values)
    ci = 1.96 * std_val / np.sqrt(n) if n > 1 else 0
    return mean_val, std_val, ci, values

# 为每个方法计算统计量
as_means, as_stds, as_cis, as_values_list = [], [], [], []
for method in methods:
    mean_val, std_val, ci, vals = calculate_stats(all_as_scores.loc[method])
    as_means.append(mean_val)
    as_stds.append(std_val)
    as_cis.append(ci)
    as_values_list.append(vals)

# 创建图形（单个子图）
fig, ax = plt.subplots(1, 1, figsize=(8, 3))

# 设置x轴位置
x_pos = np.arange(len(methods))
bar_width = 0.6

# 绘制柱状图（带误差棒）
bars = ax.bar(x_pos, as_means, width=bar_width,
              color=colors, alpha=0.7, edgecolor='black', linewidth=0.5,
              yerr=as_cis, capsize=5, error_kw={'elinewidth': 0.5, 'capthick': 0.5})

# 叠加散点（显示所有数据点，带轻微抖动）
for i, (x, vals) in enumerate(zip(x_pos, as_values_list)):
    jitter = np.random.normal(0, 0.03, len(vals))
    ax.scatter([x + j for j in jitter], vals,
               color='black', alpha=0.6, s=1, zorder=5, linewidths=0.5)

# 设置子图属性
ax.set_xticks([])
ax.grid(True, alpha=0.3, linestyle='--', axis='y')
ax.set_axisbelow(True)

# 创建自定义图例元素
legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor='black',
                                 linewidth=0.5, alpha=0.7, label=method)
                   for method, color in zip(methods, colors)]

# 添加图例（放在右侧，与原风格一致）
fig.legend(handles=legend_elements,
           labels=methods.tolist(),
           loc='center',
           bbox_to_anchor=(0.9, 0.5),
           ncol=1,
           fontsize=12,
           title='Methods',
           title_fontsize=12,
           frameon=True,
           fancybox=False,
           edgecolor='black')

# 调整布局，为图例留出空间
plt.tight_layout()
plt.subplots_adjust(right=0.75, bottom=0.05)

# 保存图像
plt.savefig('fig11_as_score.png', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()
