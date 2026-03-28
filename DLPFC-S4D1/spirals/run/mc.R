set.seed(42)
library(data.table)
library(mclust)
meta <- fread('../res/meta_file.csv', header = TRUE)
for (trial in 0:9) {
    emb_path <- paste0('../res/', trial, '/emb_28.csv')
    emb <- fread(emb_path, header = TRUE)
    emb <- emb[,-1]
    mc_res <- Mclust(emb, G = 7, modelNames = 'EEE')
    cluster_labels <- (mc_res$classification)-1
    col_name <- paste0('trial_', trial)
    meta[[col_name]] <- cluster_labels
}
write.csv(meta, '../res/meta_file.csv', row.names = FALSE)