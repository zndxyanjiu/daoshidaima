import math
import numpy as np


def dianlan(pop, Ir, x, y):
    """
    Determine MST cable types `S2` and Prim-MST edge connections `rr`.
    Assumes `dgraf` is imported/defined in scope.
    """
    FJ = 27
    pop = np.asarray(pop, dtype=int).ravel()
    Ir = np.asarray(Ir, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()

    # Part 1: Decode topology from `pop` and size cables `S2`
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

    # Part 2: Prim MST `rr` (preserves MATLAB 1:FJ loop; see Verification Notes)
    rr = np.zeros((2, FJ), dtype=int)
    a1 = np.zeros((FJ + 1, FJ + 1), dtype=float)
    for i in range(FJ):
        a1[0, i] = math.hypot(x[i] - x[0], y[i] - y[0])
        for j in range(FJ):
            a1[i, j] = math.hypot(x[i] - x[j], y[i] - y[j])

    A2 = np.zeros((FJ + 1, FJ + 1), dtype=float)
    A2[0, :] = a1[0, :]
    d = [0]

    for i in range(FJ):
        u = A2.ravel(order="F")
        u1 = np.sort(u)
        pos = np.flatnonzero(u1 > 0.0)
        if pos.size == 0:
            break  # Guard against empty positive set on final step (see Verification Notes)
        value = u1[pos[0]]
        flat_idx = np.flatnonzero(a1.ravel(order="F") == value)[0]
        sx1, sx2 = np.unravel_index(flat_idx, a1.shape, order="F")

        rr[0, i] = sx1
        rr[1, i] = sx2
        d.append(sx2)
        a1[:, sx2] = 0.0
        a1[sx2, sx1] = 0.0
        A2 = np.zeros((FJ + 1, FJ + 1), dtype=float)
        A2[d, :] = a1[d, :]

    return S2, rr