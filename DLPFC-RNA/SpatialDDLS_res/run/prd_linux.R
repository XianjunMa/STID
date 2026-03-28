setwd("/home_nfs/xianjun.ma/Deconv_bm/DLPFC-RNA/SpatialDDLS_res/run/")
Sys.setenv(CUDA_VISIBLE_DEVICES = "0")
library(SpatialDDLS)
library(reticulate)
library(dplyr)
use_condaenv("/home_nfs/xianjun.ma/miniconda3/envs/rdecov/", required = TRUE)
for (i in 1:9) {
  dir_path <- file.path("../res", as.character(i))
  if (!dir.exists(dir_path)) {
    dir.create(dir_path, recursive = TRUE)
  }
  start_time <- Sys.time()
  all_prd <- list()
  for (sp in c("151507", "151508", "151509", "151510")) {
    sc_counts <- read.csv("../../../Data/DLPFC/pped/sc_counts.csv", row.names = 1, header = TRUE)
    sc_counts <- as.matrix(t(sc_counts))
    sc_metadata <- read.csv("../../../Data/DLPFC/pped/sc_obs.csv", row.names = 1, header = TRUE)
    sc_metadata$CellID <- rownames(sc_metadata)
    st_counts <- read.csv(paste0("../../../Data/DLPFC/pped/", sp, "_counts.csv"), row.names = 1, header = TRUE)
    st_counts <- as.matrix(t(st_counts))
    st_metadata <- read.csv(paste0("../../../Data/DLPFC/pped/", sp, "_obs.csv"), row.names = 1, header = TRUE)
    st_metadata$CellID <- rownames(st_metadata)

    library(SingleCellExperiment)

    sce <- SingleCellExperiment(
      assays = list(counts = sc_counts),   # 使用 assays 指定表达矩阵
      colData = sc_metadata               # colData 存储细胞层级的注释信息
    )

    library(SpatialExperiment)

    se <- SpatialExperiment(
      assays = list(counts = st_counts),
      colData = st_metadata,
      spatialCoordsNames =  c("array_row", "array_col"))

    gene_metadata <- DataFrame(gene_name = rownames(sce))
    rowData(sce) <- gene_metadata
    st_gene_metadata <- DataFrame(gene_name = rownames(se))
    rowData(se) <- st_gene_metadata
    SDDLS_data <- createSpatialDDLSobject(
      sc.data = sce,
      sc.cell.ID.column = "CellID",
      sc.gene.ID.column = "gene_name",
      sc.cell.type.column = "cluster_label",
      st.data = se,
      st.spot.ID.column = "CellID",
      st.gene.ID.column = "gene_name",
      sc.filt.genes.cluster = TRUE,
      sc.n.genes.per.cluster = 150,
      sc.min.mean.counts = 2
    )
    SDDLS_data <- genMixedCellProp(
      SDDLS_data,
      cell.ID.column = "CellID",
      cell.type.column = "cluster_label",
      num.sim.spots = 10000,
      n.cells = 50,
      min.zero.prop = 5,
      balanced.type.cells = TRUE
    )
    SDDLS_data <- simMixedProfiles(SDDLS_data, threads = 3)
    SDDLS_data <- trainDeconvModel(
      SDDLS_data,
      verbose = FALSE
    )
    SDDLS_data <- deconvSpatialDDLS(
      SDDLS_data, index.st = 1, k.spots = 6, fast.pca = TRUE
    )

    prd_res<-SDDLS_data@deconv.spots
    Regularized_matrix <- prd_res[[1]]$Regularized
    df <- as.data.frame(Regularized_matrix)
    rownames(df) <- paste0(rownames(df), "_", sp)
    all_prd[[sp]] <- df
  }
  prd <- dplyr::bind_rows(all_prd)
  write.csv(prd, file = file.path(dir_path, "prd.csv"), row.names = TRUE)

  end_time <- Sys.time()
  run_time <- as.numeric(difftime(end_time, start_time, units = "secs"))
  run_time <- round(run_time)
  write(run_time, file = file.path(dir_path, "time.txt"))
}
