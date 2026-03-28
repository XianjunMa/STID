# setwd("C:/Users/19852/PyCharmProjects/STID/DLPFC-S4D1/ours_ct/run")
# setwd("/home_nfs/xianjun.ma/STID/DLPFC-S4D1/ours_ct/run")
library(this.path)
setwd(this.dir())
set.seed(42)
library(data.table)
library(lisi)
library(mclust)

meta <- fread('../res/meta_file.csv', header = TRUE)

for (trial in 0:9) {
    # umap_coo_path <- paste0('../res/', trial, '/umap_coo.csv')
    # coo <- fread(umap_coo_path, header = TRUE)
    # coo <- coo[, -1]
    #
    # res <- compute_lisi(coo, meta, c('celltype', 'batch'))
    # res_path <- paste0('../res/', trial, '/lisi.csv')
    # write.csv(res, res_path, row.names = FALSE)

    emb_path <- paste0('../res/', trial, '/emb.csv')
    emb <- fread(emb_path, header = TRUE)
    emb <- emb[, -1]

    mc_res <- Mclust(emb, G = 7, modelNames = 'EEE')
    cluster_labels <- mc_res$classification - 1

    col_name <- paste0('trial_', trial)
    meta[[col_name]] <- cluster_labels
}

write.csv(meta, '../res/meta_file.csv', row.names = FALSE)