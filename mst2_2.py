import numpy as np
import pandas as pd


def mst2_v2(uu, vv, order, Ir):
    """
    Cable type selection initialized from Minimum Spanning Tree (MST) topology (mst2_2.m).
    Reads turbine coordinates from columns A and B of `桂山数据.xlsx`.
    Assumes `dgraf` is imported/defined in scope.
    """
    FJ = 27
    Ir = np.asarray(Ir, dtype=float).ravel()
    order = np.asarray(order, dtype=int).ravel()

    x = np.zeros(FJ + 1, dtype=float)
    y = np.zeros(FJ + 1, dtype=float)
    x[1 : FJ + 1] = (
        pd.read_excel("桂山数据.xlsx", usecols="A", skiprows=1, nrows=FJ, header=None)
        .iloc[:, 0]
        .to_numpy(dtype=float)
    )
    y[1 : FJ + 1] = (
        pd.read_excel("桂山数据.xlsx", usecols="B", skiprows=1, nrows=FJ, header=None)
        .iloc[:, 0]
        .to_numpy(dtype=float)
    )

    pop = order[:FJ]
    x[0] = uu
    y[0] = vv

    a = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])

    b = np.arange(1, FJ + 1, dtype=int)
    k1 = np.zeros((FJ + 1, FJ + 1), dtype=float)
    k1[0, :] = a[0, :]
    r = np.zeros((2, FJ), dtype=int)

    for i in range(FJ):
        u = k1.ravel(order="F")
        u1 = np.sort(u)
        target_val = u1[(FJ + 1) ** 2 - pop[i]]
        flat_idx = np.flatnonzero(u == target_val)
        I0, J0 = np.unravel_index(flat_idx[0], k1.shape, order="F")

        r[0, i] = I0
        r[1, i] = J0
        k1[:, J0] = 0.0
        b = b[b != J0]
        k1[J0, b] = a[J0, b]

    adj = np.zeros((FJ + 1, FJ + 1), dtype=int)
    for i in range(FJ):
        adj[r[0, i], r[1, i]] = 1

    P = dgraf(adj)

    II = np.zeros(FJ + 1, dtype=float)
    for i in range(FJ):
        node = r[1, i]
        L = np.append(np.flatnonzero(P[node, :] == 1), node)
        II[node] = np.sum(Ir[L - 1])

    Sr = np.zeros(FJ + 1, dtype=int)
    for i in range(1, FJ + 1):
        val = II[i]
        if val <= 175:
            Sr[i] = 1
        elif val <= 255:
            Sr[i] = 2
        elif val <= 335:
            Sr[i] = 3
        elif val <= 430:
            Sr[i] = 4
        elif val <= 550:
            Sr[i] = 5
        elif val <= 630:
            Sr[i] = 6
        else:
            Sr[i] = 7

    S2 = Sr[1 : FJ + 1].copy()
    return S2