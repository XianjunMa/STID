import matplotlib.pyplot as plt
import os
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D
import seaborn as sns


def plot_umap(
    experiment_name,
    method_mapping,
    save_path,
    type_map,
    cmap,
    unique_labels,
    use_trial=0,
):
    plt.rcParams.update({
        'font.size': 15,
        'font.family': ['Times New Roman', 'FangSong'],
        'lines.linewidth': 0.5,
        'axes.linewidth': 0.5,
        'patch.linewidth': 0.5,
    })

    plot_type = 'batch'

    methods_meta = []
    for path, name in method_mapping.items():
        meta_df = pd.read_csv(f'../{experiment_name}/{path}/res/meta_file.csv', index_col=0)
        umap_coo = pd.read_csv(f'../{experiment_name}/{path}/res/{use_trial}/umap_coo.csv', index_col=0).values
        meta_df[['umap_x', 'umap_y']] = umap_coo
        meta_df.drop(columns=['celltype'], inplace=True)
        methods_meta.append(meta_df)

    fig, axes = plt.subplots(1, 9, figsize=(12, 2))
    axes = axes.flatten()

    for idx, (name, meta) in enumerate(zip(method_mapping.values(), methods_meta)):
        ax = axes[idx]
        labels_int = meta[plot_type].map(type_map).values
        umap_plot = meta[['umap_x', 'umap_y']].values

        ax.scatter(
            umap_plot[:, 0], umap_plot[:, 1],
            c=cmap(labels_int),
            s=1, alpha=0.2, linewidths=0
        )

        ax.set_title(name)
        ax.axis('off')
        ax.tick_params(left=False, bottom=False)

    legend_elements = [
        Line2D([0], [0], marker='s', color='w', label=label,
               markerfacecolor=cmap(i), markersize=12, markeredgewidth=0.5)
        for i, label in enumerate(unique_labels)
    ]
    fig.legend(
        handles=legend_elements,
        loc='lower center',
        ncol=len(unique_labels),
        bbox_to_anchor=(0.5, -0.05),
        frameon=False
    )
    plt.subplots_adjust(left=0.01, right=0.99, top=0.8, bottom=0.175, wspace=0.08, hspace=0)
    plt.savefig(save_path, dpi=300)
    plt.show()


if __name__ == '__main__':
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
    unique_labels = ['BGI', 'SlideV2']
    cmap = plt.get_cmap('tab20', len(unique_labels))
    type_map = {'bgi':0, 'slide':1, 'BGI':0, 'SlideV2':1}
    plot_umap(
        experiment_name='Mouse OB',
        method_mapping=method_mapping,
        save_path='fig4_UMAP-Batch',
        type_map=type_map,
        cmap=cmap,
        unique_labels=unique_labels,
    )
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
    unique_labels = ['151507', '151508', '151509', '151510']
    cmap = plt.get_cmap('tab20', len(unique_labels))
    type_map = {151507:0, 151508:1, 151509:2, 151510:3}
    plot_umap(
        experiment_name='DLPFC-S4D1',
        method_mapping=method_mapping,
        save_path='fig8_UMAP-Batch',
        type_map=type_map,
        cmap=cmap,
        unique_labels=unique_labels,
    )
