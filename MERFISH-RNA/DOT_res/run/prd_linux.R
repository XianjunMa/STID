setwd("/home_nfs/xianjun.ma/Deconv_bm/MERFISH-RNA/DOT_res/run")
set.seed(42)
library(Matrix)
library(dplyr)
sc_counts <- read.csv("../../../Data/MERFISH/raw_somatosensory_sc_exp.txt", row.names = 1, sep = "\t", header = TRUE)
sc_label <- read.csv("../../../Data/MERFISH/somatosensory_sc_labels.txt", header = FALSE)

st_data <- readRDS("../../../Data/MERFISH/simMERFISH_20.RDS")
sparse_mat <- sparseMatrix(i = st_data$sim$i,
                           j = st_data$sim$j,
                           x = st_data$sim$v,
                           dims = c(st_data$sim$nrow, st_data$sim$ncol),
                           dimnames = st_data$sim$dimnames)
st_counts <- as.matrix(sparse_mat)
st_counts <- t(st_counts)
for (i in 0:0) {
  dir_path <- file.path("../res", as.character(i))
  if (!dir.exists(dir_path)) {
    dir.create(dir_path, recursive = TRUE)
  }
    start_time <- Sys.time()
  file_path <- file.path(dir_path, "prd.csv")
  dot_st <- DOTr::setup.srt(st_counts, st_data$st_location[, c("X", "Y")])
  dot_sc <- DOTr::setup.ref(sc_counts, sc_label$V1)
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