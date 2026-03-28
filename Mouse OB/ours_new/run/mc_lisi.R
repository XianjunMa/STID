# setwd("/home_nfs/xianjun.ma/STID/Mouse OB/ours_new/run")
library(this.path)
setwd(this.dir())
set.seed(42)

library(data.table)
library(lisi)
library(mclust)

meta <- fread('../res/meta_file.csv', header = TRUE)

for (trial in 0:0) {
    umap_coo_path <- paste0('../res/', trial, '/umap_coo.csv')
    coo <- fread(umap_coo_path, header = TRUE)
    coo <- coo[, -1]

    res <- compute_lisi(coo, meta, c('celltype', 'batch'))
    res_path <- paste0('../res/', trial, '/lisi.csv')
    write.csv(res, res_path, row.names = FALSE)

    emb_path <- paste0('../res/', trial, '/emb.csv')
    emb <- fread(emb_path, header = TRUE)
    emb <- emb[, -1]

    # 找出高质量点位的索引
    high_quality <- meta$celltype != "Low_Quality"

    # 对高质量点位进行聚类
    mc_res <- Mclust(emb[high_quality, ], G = 7, modelNames = 'EEE')

    # 初始化所有点位的聚类标签为8
    cluster_labels <- rep(7, nrow(meta))

    # 将高质量点位的聚类结果（0-7）放入对应位置
    cluster_labels[high_quality] <- mc_res$classification - 1

    col_name <- paste0('trial_', trial)
    meta[[col_name]] <- cluster_labels
}

write.csv(meta, '../res/meta_file.csv', row.names = FALSE)