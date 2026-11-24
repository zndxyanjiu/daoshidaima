import math
import numpy as np
import pandas as pd


def start1():
    """
    Unclustered full-farm Prim MST initializer (`start1.m`, reading columns A & B of `桂山数据.xlsx`).
    Returns `(UU, VV, ORD, rr_1based, FJ)` where `rr_1based` uses 1-based node IDs (1..28).
    """
    FJ = 27
    x = np.zeros(FJ + 1, dtype=float)
    y = np.zeros(FJ + 1, dtype=float)
    x[1 : FJ + 1] = pd.read_excel("桂山数据.xlsx", usecols="A", skiprows=1, nrows=FJ, header=None).iloc[:, 0].to_numpy(float)
    y[1 : FJ + 1] = pd.read_excel("桂山数据.xlsx", usecols="B", skiprows=1, nrows=FJ, header=None).iloc[:, 0].to_numpy(float)

    x[0] = 6000.0 * np.random.rand()
    y[0] = 6000.0 * np.random.rand()
    UU, VV = float(x[0]), float(y[0])

    u = np.array([1.0, 0.0, 0.0])
    theta_deg = np.zeros(FJ, dtype=float)
    for i in range(FJ):
        vec = np.array([x[i + 1] - x[0], y[i + 1] - y[0], 0.0])
        angle = math.degrees(math.atan2(np.linalg.norm(np.cross(u, vec)), np.dot(u, vec)))
        if vec[1] < 0.0:
            angle = 360.0 - angle
        theta_deg[i] = angle

    od = np.argsort(theta_deg, kind="stable")
    od_nodes = od + 1

    # Single unclustered Prim MST across all FJ turbines
    a1 = np.zeros((FJ + 1, FJ + 1), dtype=float)
    for i in range(FJ):
        ni = od_nodes[i]
        a1[0, ni] = math.hypot(x[ni] - x[0], y[ni] - y[0])
        for j in range(FJ):
            nj = od_nodes[j]
            a1[ni, nj] = math.hypot(x[ni] - x[nj], y[ni] - y[nj])

    A2 = np.zeros((FJ + 1, FJ + 1), dtype=float)
    A2[0, :] = a1[0, :]
    d = [0]
    rr = np.zeros((2, FJ), dtype=int)

    for i in range(FJ):
        u1 = np.sort(A2.ravel(order="F"))
        value = u1[np.flatnonzero(u1 > 0.0)[0]]
        flat_idx = np.flatnonzero(a1.ravel(order="F") == value)[0]
        sx1, sx2 = np.unravel_index(flat_idx, a1.shape, order="F")

        rr[0, i] = sx1
        rr[1, i] = sx2
        d.append(sx2)
        a1[:, sx2] = 0.0
        a1[sx2, sx1] = 0.0
        A2 = np.zeros((FJ + 1, FJ + 1), dtype=float)
        A2[d, :] = a1[d, :]

    a = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    A2 = np.zeros((FJ + 1, FJ + 1), dtype=float)
    A2[0, :] = a[0, :]
    b = np.arange(1, FJ + 1, dtype=int)
    ORD = np.zeros(FJ, dtype=int)

    for i in range(FJ):
        u1 = np.sort(A2.ravel(order="F"))
        g = int(np.flatnonzero(u1 == a[rr[0, i], rr[1, i]])[-1])
        ORD[i] = (FJ + 1) ** 2 - g
        A2[:, rr[1, i]] = 0.0
        b = b[b != rr[1, i]]
        A2[rr[1, i], b] = a[rr[1, i], b]

    return UU, VV, ORD, rr + 1, FJ