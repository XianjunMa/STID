Sys.setenv(OMP_NUM_THREADS = "16")
Sys.setenv(MKL_NUM_THREADS = "16")
suppressPackageStartupMessages(library(Seurat))
suppressPackageStartupMessages(library(SingleCellExperiment))
library(PRECAST)
library(tictoc)
library(pryr)

# 初始化存储结果的数据框
results <- data.frame(trial = integer(), time_taken = numeric(), mem_used = character())

for (trial in 0:9){
    tic()
    name_ID4 <- as.character(c(151507, 151508, 151509, 151510))
    n_ID <- length(name_ID4)
    seuList <- list()
    for (i in 1:n_ID) {
        cat("Processing brain data", i, ":", name_ID4[i], "\n")
        file_path <- paste0(name_ID4[i], ".rds")
        dlpfc <- readRDS(file_path)
        count <- dlpfc@assays@data$counts
        seu1 <- CreateSeuratObject(counts = count,
                                   meta.data = as.data.frame(colData(dlpfc)),
                                   min.cells = 10,
                                   min.features = 10)
        seuList[[i]] <- seu1
    }
    set.seed(42)
    preobj <- CreatePRECASTObject(seuList = seuList, selectGenesMethod = "HVGs", gene.number = 2000)
    PRECASTObj <- AddAdjList(preobj, platform = "Visium")
    PRECASTObj <- AddParSetting(PRECASTObj, Sigma_equal = TRUE, coreNum = 1, maxIter = 30, verbose = TRUE)
    PRECASTObj <- PRECAST(PRECASTObj, K = 7)
    resList <- PRECASTObj@resList
    PRECASTObj <- SelectModel(PRECASTObj)
    ari_precast <- sapply(1:length(seuList), function(r) mclust::adjustedRandIndex(PRECASTObj@resList$cluster[[r]],
        PRECASTObj@seulist[[r]]$layer_guess_reordered))
    mat <- matrix(round(ari_precast, 2), nrow = 1)
    name_ID4 <- as.character(c(151673, 151674, 151675, 151676))
    colnames(mat) <- name_ID4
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