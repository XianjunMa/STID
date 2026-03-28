import scanpy as sc
import pandas as pd
import numpy as np
import sklearn.neighbors
import scipy.sparse as sp
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)


def Cal_Spatial_Net(adata, rad_cutoff=None, k_cutoff=None, model='Radius', verbose=True):
    """\
    Construct the spatial neighbor networks.

    Parameters
    ----------
    adata
        AnnData object of scanpy package.
    rad_cutoff
        radius cutoff when model='Radius'
    k_cutoff
        The number of nearest neighbors when model='KNN'
    model
        The network construction model. When model=='Radius', the spot is connected to spots whose distance is less than rad_cutoff. When model=='KNN', the spot is connected to its first k_cutoff nearest neighbors.
    
    Returns
    -------
    The spatial networks are saved in adata.uns['Spatial_Net']
    """

    assert (model in ['Radius', 'KNN'])
    if verbose:
        print('------Calculating spatial graph...')
    coor = pd.DataFrame(adata.obsm['spatial'])
    coor.index = adata.obs.index
    #     coor.columns = ['imagerow', 'imagecol']

    if model == 'Radius':
        nbrs = sklearn.neighbors.NearestNeighbors(radius=rad_cutoff).fit(coor)
        distances, indices = nbrs.radius_neighbors(coor, return_distance=True)
        KNN_list = []
        for it in range(indices.shape[0]):
            KNN_list.append(pd.DataFrame(zip([it] * indices[it].shape[0], indices[it], distances[it])))

    if model == 'KNN':
        nbrs = sklearn.neighbors.NearestNeighbors(n_neighbors=k_cutoff + 1).fit(coor)
        distances, indices = nbrs.kneighbors(coor)
        KNN_list = []
        for it in range(indices.shape[0]):
            KNN_list.append(pd.DataFrame(zip([it] * indices.shape[1], indices[it, :], distances[it, :])))

    KNN_df = pd.concat(KNN_list)
    KNN_df.columns = ['Cell1', 'Cell2', 'Distance']

    Spatial_Net = KNN_df.copy()
    Spatial_Net = Spatial_Net.loc[Spatial_Net['Distance'] > 0,]
    id_cell_trans = dict(zip(range(coor.shape[0]), np.array(coor.index), ))
    Spatial_Net['Cell1'] = Spatial_Net['Cell1'].map(id_cell_trans)
    Spatial_Net['Cell2'] = Spatial_Net['Cell2'].map(id_cell_trans)
    if verbose:
        print('The graph contains %d edges, %d cells.' % (Spatial_Net.shape[0], adata.n_obs))
        print('%.4f neighbors per cell on average.' % (Spatial_Net.shape[0] / adata.n_obs))

    adata.uns['Spatial_Net'] = Spatial_Net


k = 6
# dirs = "../../../Data/DLPFC/origin/"
sample_name = [151507, 151508, 151509, 151510, 151669, 151670, 151671, 151672, 151673, 151674, 151675, 151676]
IDX = np.arange(0, 4)
# IDX=np.arange(len(sample_name))
flags = str(sample_name[IDX[0]])
for i in np.arange(1, len(IDX)):
    flags = flags + '-' + str(sample_name[IDX[i]])
for i in IDX:
    sample1 = sample_name[i]
    features = pd.read_csv("../gtt_input_scanpy/" + flags + '_' + str(sample1) + "_features-1.txt", header=0,
                           index_col=0, sep=',')
    meta = pd.read_csv("../gtt_input_scanpy/" + flags + '_' + str(sample1) + "_label-1.txt", header=0, index_col=0,
                       sep=',')
    coord = pd.read_csv("../gtt_input_scanpy/" + flags + '_' + str(sample1) + "_positions-1.txt", header=0,
                        index_col=0, sep=',')
    # meta=meta.iloc[:meta.shape[0]-1,:]
    adata = sc.AnnData(features)
    adata.var_names_make_unique()
    adata.X = sp.csr_matrix(adata.X)
    adata.obsm["spatial"] = coord.loc[:, ['x', 'y']].to_numpy()
    # Cal_Spatial_Net(adata, rad_cutoff=rad, k_cutoff=None, model='Radius', verbose=True)
    Cal_Spatial_Net(adata, k_cutoff=k, model='KNN', verbose=True)
    if 'highly_variable' in adata.var.columns:
        adata_Vars = adata[:, adata.var['highly_variable']]
    else:
        adata_Vars = adata
    features = pd.DataFrame(adata_Vars.X.toarray()[:, ], index=adata_Vars.obs.index, columns=adata_Vars.var.index)
    cells = np.array(features.index)
    cells_id_tran = dict(zip(cells, range(cells.shape[0])))
    if 'Spatial_Net' not in adata.uns.keys():
        raise ValueError("Spatial_Net is not existed! Run Cal_Spatial_Net first!")

    Spatial_Net = adata.uns['Spatial_Net']
    G_df = Spatial_Net.copy()
    # np.savetxt(dirs + "gtt_input_scanpy/" + flags + '_' + str(sample1) + "_edge_Radius_" + str(rad) + ".csv",
    #            G_df.values[:, :2], fmt='%s')
    np.savetxt("../gtt_input_scanpy/" + flags + '_' + str(sample1) + "_edge_KNN_" + str(k) + ".csv",
               G_df.values[:, :2], fmt='%s')

