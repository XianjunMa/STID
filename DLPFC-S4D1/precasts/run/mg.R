library(SeuratObject)
library(SingleCellExperiment)
ad1 <- readRDS("151507.rds")
ad2 <- readRDS("151508.rds")
ad3 <- readRDS("151509.rds")
ad4 <- readRDS("151510.rds")
meta1 <- colData(ad1)[, c("imagerow", "imagecol", "sample_name", "layer_guess_reordered")]
new_rownames <- paste0(rownames(meta1), '1')
rownames(meta1) <- new_rownames
meta2 <- colData(ad2)[, c("imagerow", "imagecol", "sample_name", "layer_guess_reordered")]
new_rownames <- paste0(rownames(meta2), '2')
rownames(meta2) <- new_rownames
meta3 <- colData(ad3)[, c("imagerow", "imagecol", "sample_name", "layer_guess_reordered")]
new_rownames <- paste0(rownames(meta3), '3')
rownames(meta3) <- new_rownames
meta4 <- colData(ad4)[, c("imagerow", "imagecol", "sample_name", "layer_guess_reordered")]
new_rownames <- paste0(rownames(meta4), '4')
rownames(meta4) <- new_rownames
meta <- rbind(meta1, meta2, meta3, meta4)

set.seed(42)
library(data.table)
library(mclust)
library(dplyr)
for (trial in 0:9) {
    res_path <- paste0('../res/', trial, '/seuInt.rds')
    res <- readRDS(res_path)
    emb <- Embeddings(object = res, reduction = "PRECAST")
    write.csv(emb, file = paste0('../res/', trial, '/emb.csv'))
    mc_res <- Mclust(emb, G = 7, modelNames = 'EEE')
    cluster_labels <- (mc_res$classification)-1
    col_name <- paste0('trial_', trial)
    meta[[col_name]] <- NA
    meta[names(cluster_labels), col_name] <- cluster_labels
}
write.csv(meta, '../res/meta_file.csv')
