setwd("C:/Users/19852/PyCharmProjects/ST_ALI_FV/Data/MERFISH")
file_name <- "simMERFISH_100"
rds_data <- readRDS(paste0(file_name, ".RDS"))
library(Matrix)
count_matrix <- rds_data$sim
counts_mtx <- sparseMatrix(i = count_matrix$i, j = count_matrix$j,
                           x = count_matrix$v,
                           dims = c(count_matrix$nrow, count_matrix$ncol),
                           dimnames = count_matrix$dimnames)
writeMM(counts_mtx, paste0(file_name, "_counts.mtx"))
gene_names <- rds_data$sim$dimnames[[2]]
write.csv(data.frame(GeneName = gene_names), paste0(file_name, "_gene_names.csv"), row.names = FALSE)
spot_topics <- rds_data$gtSpotTopics
write.csv(spot_topics, paste0(file_name, "_spot_topics.csv"), row.names = TRUE)
spot_coo <- rds_data$st_location
write.csv(spot_coo, paste0(file_name, "_spot_coo.csv"), row.names = TRUE)

