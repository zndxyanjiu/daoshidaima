import numpy as np
from scipy.spatial.distance import cdist


def calfactor(x, m, gbx):
    """
    Calculate evolutionary factor f in [0, 1] from mean pairwise distances
    among `m` particles `x` and global best `gbx`.
    """
    x = np.asarray(x, dtype=float)
    gbx = np.asarray(gbx, dtype=float).reshape(1, -1)

    d = np.sum(cdist(x[:m], x[:m]), axis=1) / (m - 1)
    dg = float(np.sum(cdist(gbx, x[:m])) / (m - 1))

    d_all = np.append(d, dg)
    f = (dg - np.min(d_all)) / (np.max(d_all) - np.min(d_all))
    return float(f)