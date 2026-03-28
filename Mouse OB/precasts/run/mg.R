library(SeuratObject)
library(SingleCellExperiment)

set.seed(42)
library(data.table)
library(mclust)
library(dplyr)
for (trial in 0:9) {
    res_path <- paste0('../res/', trial, '/seuInt.rds')
    res <- readRDS(res_path)
    emb <- Embeddings(object = res, reduction = "PRECAST")
    write.csv(emb, file = paste0('../res/', trial, '/emb.csv'))
}

