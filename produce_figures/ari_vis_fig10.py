import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import adjusted_rand_score
import os

plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['lines.linewidth'] = 0.5
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['xtick.major.width'] = 0.5
plt.rcParams['ytick.major.width'] = 0.5

exp_name = 'DLPFC-S4D1'
n_trials = 10

method_mapping = {
    'spagcns': 'SpaGCN',
    'deepsts': 'DeepST',
    'precasts': 'PRECAST',
    'graphsts': 'GraphST',
    'spirals': 'Spiral',
    'STG3Nets': 'STG3Nets',
    'spatialigns': 'SpatiAlign',
    'stClusters': 'stCluster',
    'ours_new': 'ST-Integrate'
}

# 初始化数据结构
methods = []
ari_scores = {}

# 遍历所有方法，计算ARI得分
for file_path, method_name in method_mapping.items():
    print(f" Evaluating {method_name}")

    meta_file_path = f'../{exp_name}/{file_path}/res/meta_file.csv'
    meta_df = pd.read_csv(meta_file_path, index_col=0)
    meta_df = meta_df.dropna(subset=['celltype'])

    method_ari_scores = []

    for trial in range(n_trials):
        pred_col = f'trial_{trial}'

        true_labels = meta_df['celltype'].values
        pred_labels = meta_df[pred_col].values

        # 计算ARI得分
        ari = adjusted_rand_score(true_labels, pred_labels)
        method_ari_scores.append(ari)

    methods.append(method_name)
    ari_scores[method_name] = method_ari_scores

# 创建DataFrame，每行代表一个方法，每列代表一次试验
ari_df = pd.DataFrame([ari_scores[method] for method in methods], index=methods)

# 生成颜色（与AS得分绘图保持一致）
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
ari_means, ari_stds, ari_cis, ari_values_list = [], [], [], []
for method in methods:
    mean_val, std_val, ci, vals = calculate_stats(ari_df.loc[method])
    ari_means.append(mean_val)
    ari_stds.append(std_val)
    ari_cis.append(ci)
    ari_values_list.append(vals)

# 创建图形（单个子图）
fig, ax = plt.subplots(1, 1, figsize=(8, 3))

# 设置x轴位置
x_pos = np.arange(len(methods))
bar_width = 0.6

# 绘制柱状图（带误差棒）
bars = ax.bar(x_pos, ari_means, width=bar_width,
              color=colors, alpha=0.7, edgecolor='black', linewidth=0.5,
              yerr=ari_cis, capsize=5, error_kw={'elinewidth': 0.5, 'capthick': 0.5})

# 叠加散点（显示所有数据点，带轻微抖动）
for i, (x, vals) in enumerate(zip(x_pos, ari_values_list)):
    jitter = np.random.normal(0, 0.03, len(vals))
    ax.scatter([x + j for j in jitter], vals,
               color='black', alpha=0.6, s=1, zorder=5, linewidths=0.5)

# 设置子图属性
ax.set_xticks([])
ax.grid(True, alpha=0.3, linestyle='--', axis='y')
ax.set_axisbelow(True)
ax.set_ylim(bottom=min(0, min(ari_means) - 0.1))

# 创建自定义图例元素
legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor='black',
                                 linewidth=0.5, alpha=0.7, label=method)
                   for method, color in zip(methods, colors)]

fig.legend(handles=legend_elements,
           labels=methods,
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
plt.savefig(f'fig10_ari_score.png', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()
