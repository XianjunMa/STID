set.seed(42)
library(data.table)
library(lisi)
meta <- fread('../res/meta_file.csv', header = TRUE)
for (trial in 0:9) {
    umap_coo_path <- paste0('../res/', trial, '/umap_coo.csv')
    coo <- fread(umap_coo_path, header = TRUE)
    coo <- coo[,-1]
    res <- compute_lisi(coo, meta, c('celltype', 'batch'))
    res_path <- paste0('../res/', trial, '/lisi.csv')
    write.csv(res, res_path)
}



