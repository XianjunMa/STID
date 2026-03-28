setwd("C:/Users/19852/PyCharmProjects/ST_ALI_FV/Data/Mouse OB/origin")
library(png)
bgi <- readRDS('mouse_OB_BGI_bin50.rds')
raw_counts <- as.data.frame(as.matrix(bgi@assays$Spatial@counts))
write.csv(raw_counts, "mouse_OB_BGI_raw_counts.csv", row.names = TRUE)
meta_data <- bgi@meta.data
write.csv(meta_data, "mouse_OB_BGI_meta_data.csv", row.names = TRUE)
coordinates <- bgi@images$slice1@coordinates
write.csv(coordinates, "mouse_OB_BGI_coordinates.csv", row.names = TRUE)
image_data <- bgi@images$slice1@image
writePNG(image_data, "mouse_OB_BGI_image.png")

slide <- readRDS('slide_seq2_mouse_OB.rds')
raw_counts <- as.data.frame(as.matrix(slide@assays$Spatial@counts))
write.csv(raw_counts, "slide_seq2_mouse_OB_raw_counts.csv", row.names = TRUE)
meta_data <- slide@meta.data
write.csv(meta_data, "slide_seq2_mouse_OB_meta_data.csv", row.names = TRUE)
coordinates <- slide@images$image@coordinates
write.csv(coordinates, "slide_seq2_mouse_OB_coordinates.csv", row.names = TRUE)
image_data <- slide@images$image@image
writePNG(image_data, "slide_seq2_mouse_OB_image.png")