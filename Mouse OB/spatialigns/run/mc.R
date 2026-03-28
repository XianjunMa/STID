set.seed(42)
library(data.table)
library(mclust)
meta <- fread('../res/meta_file.csv', header = TRUE)
for (trial in 0:9) {
    emb_path <- paste0('../res/', trial, '/emb.csv')
    emb <- fread(emb_path, header = TRUE)
    emb <- emb[,-1]
    high_quality <- meta$celltype != "Low_Quality"

    mc_res <- Mclust(emb[high_quality, ], G = 7, modelNames = 'EEE')
    if (is.null(mc_res) || length(unique(mc_res$classification)) < 2) {
        mc_res <- Mclust(emb[high_quality, ], G = 7)
    }
    cluster_labels <- rep(7, nrow(meta))
    cluster_labels[high_quality] <- mc_res$classification - 1
    col_name <- paste0('trial_', trial)
    meta[[col_name]] <- cluster_labels
}
write.csv(meta, '../res/meta_file.csv', row.names = FALSE)