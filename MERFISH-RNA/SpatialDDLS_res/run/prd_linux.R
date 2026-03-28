setwd("/home_nfs/xianjun.ma/Deconv_bm/MERFISH-RNA/SpatialDDLS_res/run")
Sys.setenv(CUDA_VISIBLE_DEVICES = "0")
library(SpatialDDLS)
library(reticulate)
library(Matrix)
library(dplyr)
use_condaenv("/home_nfs/xianjun.ma/miniconda3/envs/rdecov/", required = TRUE)
for (i in 0:9) {
  dir_path <- file.path("../res", as.character(i))
  if (!dir.exists(dir_path)) {
    dir.create(dir_path, recursive = TRUE)
  }
  start_time <- Sys.time()
  sc_counts <- read.csv("../../../Data/MERFISH/raw_somatosensory_sc_exp.txt", row.names = 1, sep = "\t", header = TRUE)
  sc_counts <- as.matrix(sc_counts)
  sc_metadata <- read.csv("../../../Data/MERFISH/somatosensory_sc_labels.txt", header = FALSE)
  sc_metadata$CellID <- colnames(sc_counts)

  st_data <- readRDS("../../../Data/MERFISH/simMERFISH_20.RDS")
  sparse_mat <- sparseMatrix(i = st_data$sim$i,
                             j = st_data$sim$j,
                             x = st_data$sim$v,
                             dims = c(st_data$sim$nrow, st_data$sim$ncol),
                             dimnames = st_data$sim$dimnames)
  st_counts <- as.matrix(sparse_mat)
  st_counts <- t(st_counts)
  st_metadata <- st_data$st_location[, c("X", "Y")]
  st_metadata$CellID <- rownames(st_metadata)

  library(SingleCellExperiment)

  sce <- SingleCellExperiment(
    assays = list(counts = sc_counts),   # 使用 assays 指定表达矩阵
    colData = sc_metadata               # colData 存储细胞层级的注释信息
  )

  library(SpatialExperiment)

  # 构建基础对象
  se <- SpatialExperiment(
    assays = list(counts = st_counts),
    colData = st_metadata,
    spatialCoordsNames =  c("X", "Y"))

  gene_metadata <- DataFrame(gene_name = rownames(sce))
  rowData(sce) <- gene_metadata
  st_gene_metadata <- DataFrame(gene_name = rownames(se))
  rowData(se) <- st_gene_metadata
  mouseDLN.SDDLS <- createSpatialDDLSobject(
    sc.data = sce,
    sc.cell.ID.column = "CellID",
    sc.gene.ID.column = "gene_name",
    sc.cell.type.column = "V1",
    st.data = se,
    st.spot.ID.column = "CellID",
    st.gene.ID.column = "gene_name",
    sc.filt.genes.cluster = TRUE,
    sc.n.genes.per.cluster = 150,
    sc.min.mean.counts = 2
  )
  mouseDLN.SDDLS <- genMixedCellProp(
    mouseDLN.SDDLS,
    cell.ID.column = "CellID",
    cell.type.column = "V1",
    num.sim.spots = 10000,
    n.cells = 50,
    min.zero.prop = 5,
    balanced.type.cells = TRUE
  )
  mouseDLN.SDDLS <- simMixedProfiles(mouseDLN.SDDLS, threads = 3)
  mouseDLN.SDDLS <- trainDeconvModel(
    mouseDLN.SDDLS,
    verbose = FALSE
  )
  mouseDLN.SDDLS <- deconvSpatialDDLS(
    mouseDLN.SDDLS, index.st = 1, k.spots = 6, fast.pca = TRUE
  )

  prd_res<-mouseDLN.SDDLS@deconv.spots
  Regularized_matrix <- prd_res[[1]]$Regularized
  prd <- as.data.frame(Regularized_matrix)
  write.csv(prd, file = file.path(dir_path, "prd.csv"), row.names = TRUE)

  end_time <- Sys.time()
  run_time <- as.numeric(difftime(end_time, start_time, units = "secs"))
  run_time <- round(run_time)
  write(run_time, file = file.path(dir_path, "time.txt"))
}

