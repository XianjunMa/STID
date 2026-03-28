setwd("/home_nfs/xianjun.ma/Deconv_bm/DLPFC-RNA/DOT_res/run")
set.seed(42)
library(Matrix)
library(dplyr)
load_libd_sample <- function(sample_name)
{
  libd_data_dir <- "../../../Data/DLPFC/origin"
  sample_layers <- read.csv(sprintf("%s/%s/%s_truth.txt", libd_data_dir, sample_name, sample_name), sep = "\t", header = F)
  colnames(sample_layers) <- c("spot_name", "layer")
  sample_layers$sample_name <- sample_name
  rownames(sample_layers) <- sample_layers$spot_name
  sample_counts <- Seurat::Read10X_h5(sprintf("%s/%s/filtered_feature_bc_matrix.h5", libd_data_dir, sample_name))
  loc <- read.csv(sprintf("%s/%s/spatial/tissue_positions_list.csv", libd_data_dir, sample_name),
                  header = F, row.names = 1)
  loc <- loc[which(loc$V2 == 1),  ]
  loc <- setNames(loc[, 2:3], c("Row", "Col"))
  spots <- intersect(rownames(loc), rownames(sample_layers))
  loc <- cbind(loc[spots, ], sample_layers[spots, "layer", drop = FALSE])
  loc$sample <- sample_name
  sample_counts <- sample_counts[, spots]
  rs <- rowSums(sample_counts)
  sample_counts <- sample_counts[which(rs > 0), ]
  colnames(sample_counts) <- rownames(loc) <- sprintf("%s_%s", sample_name, spots)
  return(list(counts = sample_counts, spatial = loc))
}

load_libd_batch <- function(sample_names)
{
  dt <- c()
  for(sample_name in sample_names)
  {
    sample_data <- load_libd_sample(sample_name)
    if(is.null(dt))
    {
      dt <- sample_data
    }else
    {
      cg <- intersect(rownames(dt$counts), rownames(sample_data$counts))
      dt$counts <- cbind(dt$counts[cg, ], sample_data$counts[cg, ])
      dt$spatial <- rbind(dt$spatial, sample_data$spatial)
    }
  }

  return(dt)
}

counts <- read.csv("../../../Data/DLPFC/pped/sc_counts.csv", row.names = 1)
counts <- t(counts)
meta <- read.csv("../../../Data/DLPFC/pped/sc_obs.csv", row.names = 1)
st_data <- load_libd_batch(c("151507", "151508", "151509", "151510"))
sc_data <- list(counts = counts, meta = meta)

for (i in 1:9) {
  dir_path <- file.path("../res", as.character(i))
  if (!dir.exists(dir_path)) {
    dir.create(dir_path, recursive = TRUE)
  }
  start_time <- Sys.time()
  file_path <- file.path(dir_path, "prd.csv")
  dot_st <- DOTr::setup.srt(st_data$counts, st_data$spatial[, c("Row", "Col")])
  dot_sc <- DOTr::setup.ref(sc_data$counts, sc_data$meta[, "cluster_label"])
  dot <- DOTr::create.DOT(dot_st, dot_sc)
  dot <- DOTr::run.DOT.lowresolution(dot)
  dot_so <- dot@weights
  write.csv(dot_so, file_path, row.names = TRUE)
  message("第 ", i, " 次运行完成，结果已保存至：", file_path)
  end_time <- Sys.time()
  run_time <- as.numeric(difftime(end_time, start_time, units = "secs"))
  run_time <- round(run_time)
  write(run_time, file = file.path(dir_path, "time.txt"))
}