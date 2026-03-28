setwd("/home_nfs/xianjun.ma/ST_ALI_FV/Mouse OB/precasts/run")
Sys.setenv(OMP_NUM_THREADS = "16")
Sys.setenv(MKL_NUM_THREADS = "16")
suppressPackageStartupMessages(library(Seurat))
suppressPackageStartupMessages(library(SingleCellExperiment))
library(PRECAST)
library(tictoc)
library(pryr)
library(Matrix)
library(Seurat)

# 初始化存储结果的数据框
results <- data.frame(trial = integer(), time_taken = numeric(), mem_used = character())

for (trial in 0:9){

    tic()

    seuList <- list()

    sample <- readRDS('../../../Data/Mouse OB/origin/mouse_OB_BGI_bin50.rds')
    coordinates <- sample@images$slice1@coordinates
    sample <- AddMetaData(object = sample, metadata = coordinates$row, col.name = "row")
    sample <- AddMetaData(object = sample, metadata = coordinates$col, col.name = "col")
    seuList[[1]] <- sample

    sample <- readRDS('../../../Data/Mouse OB/origin/slide_seq2_mouse_OB.rds')
    coordinates <- sample@images$image@coordinates
    sample <- AddMetaData(object = sample, metadata = coordinates$x, col.name = "row")
    sample <- AddMetaData(object = sample, metadata = coordinates$y, col.name = "col")
    seuList[[2]] <- sample

    set.seed(42)
    preobj <- CreatePRECASTObject(seuList = seuList, selectGenesMethod = "HVGs", gene.number = 2000)
    PRECASTObj <- AddAdjList(preobj, platform = "Visium")
    PRECASTObj <- AddParSetting(PRECASTObj, Sigma_equal = TRUE, coreNum = 1, maxIter = 30, verbose = TRUE)
    PRECASTObj <- PRECAST(PRECASTObj, K = 7)
    resList <- PRECASTObj@resList
    PRECASTObj <- SelectModel(PRECASTObj)

    seuInt <- IntegrateSpaData(PRECASTObj, species = "Human")
    res_path <- paste0('../res/', trial, '/seuInt.rds')
    dir_path <- dirname(res_path)
    dir.create(dir_path, recursive = TRUE, showWarnings = FALSE)
    saveRDS(seuInt, res_path)

    time_taken <- toc()
    total_size <- sum(sapply(ls(), function(x) object.size(get(x))))
    mem_used <- format(total_size, units = "auto")
    results <- rbind(results, data.frame(trial = trial, time_taken = time_taken$toc - time_taken$tic, mem_used = mem_used, row.names = NULL))
    vars_to_remove <- setdiff(ls(), "results")
    rm(list = vars_to_remove)
    gc()
}
write.csv(results, '../res/results.csv')