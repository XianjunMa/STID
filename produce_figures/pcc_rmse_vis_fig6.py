import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# 设置全局样式
plt.rcParams['font.size'] = 14
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['lines.linewidth'] = 0.5
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['xtick.major.width'] = 0.5
plt.rcParams['ytick.major.width'] = 0.5

from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

gt_raw = pd.read_csv('../Data/MERFISH/simMERFISH_20_spot_topics.csv', index_col=0)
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
all_pccs_col = pd.DataFrame(index=method_names)
all_rmse_row = pd.DataFrame(index=method_names)

for path, name in all_method.items():
    pccs = []
    rmses = []
    for trial in range(10):
        gt = gt_raw.copy()
        prd_path = f'../MERFISH-RNA/{path}/res/{trial}/prd.csv'
        res = pd.read_csv(prd_path, index_col=0)
        if (name == 'SpatialcoGCN') or (name == 'DOT'):
            res = res.div(res.sum(axis=1), axis=0)
        common_rows = gt.index.intersection(res.index)
        gt = gt.loc[common_rows, :]
        prd = res.loc[common_rows, :]

        pccs_col = []
        for col in gt.columns:
            gt_col = gt[col].values
            prd_col = prd[col].values
            pcc, _ = pearsonr(gt_col, prd_col)
            pccs_col.append(pcc)
        mean_pcc_col = np.sum(pccs_col)/len(gt.columns)
        pccs.append(mean_pcc_col)

        rmses_row = []
        for i in common_rows:
            gt_row = gt.loc[i].values
            prd_row = prd.loc[i].values
            rmse = np.sqrt(mean_squared_error(gt_row, prd_row))
            rmses_row.append(rmse)
        mean_rmse_row = np.mean(rmses_row)
        rmses.append(mean_rmse_row)
    all_pccs_col.loc[name, :] = pccs
    all_rmse_row.loc[name, :] = rmses

# 生成颜色 - 保持与原始代码一致
colors = plt.cm.Set3(np.linspace(0, 1, len(all_pccs_col.index)))


# 计算统计量（均值、标准差、95%置信区间）
def calculate_stats(data_series):
    values = data_series.values
    mean_val = np.mean(values)
    std_val = np.std(values, ddof=1)  # 样本标准差
    n = len(values)
    # 95%置信区间 (t分布)
    ci = 1.96 * std_val / np.sqrt(n) if n > 1 else 0
    return mean_val, std_val, ci, values


# 为每个方法计算统计量
methods = all_pccs_col.index
pcc_means, pcc_stds, pcc_cis, pcc_values_list = [], [], [], []
rmse_means, rmse_stds, rmse_cis, rmse_values_list = [], [], [], []

for method in methods:
    # PCC统计量
    pcc_mean, pcc_std, pcc_ci, pcc_vals = calculate_stats(all_pccs_col.loc[method])
    pcc_means.append(pcc_mean)
    pcc_stds.append(pcc_std)
    pcc_cis.append(pcc_ci)
    pcc_values_list.append(pcc_vals)

    # RMSE统计量
    rmse_mean, rmse_std, rmse_ci, rmse_vals = calculate_stats(all_rmse_row.loc[method])
    rmse_means.append(rmse_mean)
    rmse_stds.append(rmse_std)
    rmse_cis.append(rmse_ci)
    rmse_values_list.append(rmse_vals)

# 创建图形
fig, axes = plt.subplots(1, 2, figsize=(12, 3))

# 设置x轴位置
x_pos = np.arange(len(methods))
bar_width = 0.6

# ------------------------ 第一个子图：PCC ------------------------
ax1 = axes[0]

# 绘制柱状图（带误差棒）
bars1 = ax1.bar(x_pos, pcc_means, width=bar_width,
                color=colors, alpha=0.7, edgecolor='black', linewidth=0.5,
                yerr=pcc_cis, capsize=5, error_kw={'elinewidth': 0.5, 'capthick': 0.5})

# 叠加散点（显示所有数据点）
for i, (x, vals) in enumerate(zip(x_pos, pcc_values_list)):
    # 添加轻微抖动避免点重叠
    jitter = np.random.normal(0, 0.03, len(vals))
    ax1.scatter([x + j for j in jitter], vals,
                color='black', alpha=0.6, s=3, zorder=5, linewidths=0.5)

# 设置子图属性
ax1.set_ylim([-0.1, 1.1])
ax1.set_xticks([])
ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
ax1.set_axisbelow(True)

# 在下方添加子图标题
ax1.text(0.5, -0.075, '(a) PCC',
         transform=ax1.transAxes, ha='center', fontsize=14)


# ------------------------ 第二个子图：RMSE ------------------------
ax2 = axes[1]

# 绘制柱状图（带误差棒）
bars2 = ax2.bar(x_pos, rmse_means, width=bar_width,
                color=colors, alpha=0.7, edgecolor='black', linewidth=0.5,
                yerr=rmse_cis, capsize=5, error_kw={'elinewidth': 0.5, 'capthick': 0.5})

# 叠加散点（显示所有数据点）
for i, (x, vals) in enumerate(zip(x_pos, rmse_values_list)):
    # 添加轻微抖动避免点重叠
    jitter = np.random.normal(0, 0.03, len(vals))
    ax2.scatter([x + j for j in jitter], vals,
                color='black', alpha=0.6, s=3, zorder=5, linewidths=0.5)

# 设置子图属性
ax2.set_xticks([])
ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
ax2.set_axisbelow(True)

# 在下方添加子图标题
ax2.text(0.5, -0.075, '(b) RMSE',
         transform=ax2.transAxes, ha='center', fontsize=14)

# ------------------------ 图例和布局 ------------------------
# 创建自定义图例元素
legend_elements = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor='black',
                                 linewidth=0.5, alpha=0.7, label=method)
                   for method, color in zip(methods, colors)]

# 添加图例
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
plt.subplots_adjust(right=0.8, bottom=0.07)

# 保存图像（如果需要）
plt.savefig('fig6_barplot_comparison.png', dpi=300, bbox_inches='tight')

plt.show()
