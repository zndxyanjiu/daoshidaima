import math
import numpy as np


def fit_ao(POP, Ir, x, y):
    """
    Evaluate cable network topology, cable sizing, power loss Z, capital cost C,
    crossing penalty PE1, total cable length Ll, laying cost LP, and total COST.
    Assumes `dgraf` is imported/defined in scope.

    Notes
    -----
    Returns 0-based node indices in `r` (0 = substation, 1..27 = turbines),
    consistent with `dgraf`, `fobj`, and `plot_ao_results`.
    """
    FJ = 27
    POP = np.asarray(POP, dtype=float).ravel()
    Ir = np.asarray(Ir, dtype=float).ravel()
    x = np.asarray(x, dtype=float).copy()
    y = np.asarray(y, dtype=float).copy()

    x[0] = POP[FJ]
    y[0] = POP[FJ + 1]

    # Pairwise Euclidean distance matrix
    a = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])

    b = np.arange(1, FJ + 1, dtype=int)  # 0-based turbine indices (1..27)
    k1 = np.zeros((FJ + 1, FJ + 1), dtype=float)
    k1[0, :] = a[0, :]
    S1 = []
    r = np.zeros((2, FJ), dtype=int)

    for i in range(FJ):
        u = k1.ravel(order="F")
        u1 = np.sort(u)
        order_val = int(POP[i])
        target_val = u1[(FJ + 1) ** 2 - order_val]
        # Column-major (order='F') matches MATLAB's find() + ind2sub() tie-breaking
        flat_idx = np.flatnonzero(u == target_val)
        I0, J0 = np.unravel_index(flat_idx[0], k1.shape, order="F")

        r[0, i] = I0
        r[1, i] = J0
        k1[:, J0] = 0.0
        b = b[b != J0]
        k1[J0, b] = a[J0, b]
        S1.append(J0)

    adj = np.zeros((FJ + 1, FJ + 1), dtype=int)
    for i in range(FJ):
        adj[r[0, i], r[1, i]] = 1

    P = dgraf(adj)  # Reachability matrix

    # Sorted cable types
    S2 = np.zeros(FJ, dtype=float)
    for i in range(FJ):
        S2[S1[i] - 1] = POP[i + FJ + 2]

    C_vals = [980.99, 1221.21, 1491.48, 1771.79, 2302.33, 2811.33, 1e12]
    z_vals = [
        0.387 / 1000.0,
        0.193 / 1000.0,
        0.124 / 1000.0,
        0.0761 / 1000.0,
        0.0481 / 1000.0,
        0.0449 / 1000.0,
        0.044 / 1000.0,
    ]
    h = 8760.0  # hr
    e = 11.8    # yuan/kWh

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

    for i in range(FJ):
        if Sr[i + 1] > S2[i]:
            S2[i] = Sr[i + 1]

    Z = 0.0
    C = 0.0
    for i in range(FJ):
        ctype = int(S2[r[1, i] - 1])
        if 1 <= ctype <= 7:
            dist = math.hypot(x[r[0, i]] - x[r[1, i]], y[r[0, i]] - y[r[1, i]])
            Z += 3.0 * e * (II[r[1, i]] ** 2) * z_vals[ctype - 1] * dist * h / 1000.0
            C += 3.0 * C_vals[ctype - 1] * dist

    # Cable crossing penalty
    PE = 0
    for i in range(FJ):
        for j in range(i + 1, FJ):
            ea11 = x[r[0, i]] - x[r[1, i]]
            ea12 = x[r[0, j]] - x[r[1, j]]
            ea21 = y[r[0, i]] - y[r[1, i]]
            ea22 = y[r[0, j]] - y[r[1, j]]
            eq1 = x[r[0, j]] - x[r[1, i]]
            eq2 = y[r[0, j]] - y[r[1, i]]

            det_ea = ea11 * ea22 - ea12 * ea21
            if det_ea == 0.0:
                if x[r[0, i]] == x[r[1, i]] and x[r[0, i]] == x[r[1, j]]:
                    cond = (
                        max(y[r[0, i]], y[r[1, i]]) - min(y[r[0, j]], y[r[1, j]])
                    ) * (
                        min(y[r[0, i]], y[r[1, i]]) - max(y[r[0, j]], y[r[1, j]])
                    )
                    if cond < 0:
                        PE += 1
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        slope1 = np.float64(x[r[0, i]] - x[r[1, i]]) / np.float64(
                            y[r[0, i]] - y[r[1, i]]
                        )
                        slope2 = np.float64(x[r[0, i]] - x[r[1, j]]) / np.float64(
                            y[r[0, i]] - y[r[1, j]]
                        )
                    if slope1 == slope2:
                        cond = (
                            max(x[r[0, i]], x[r[1, i]]) - min(x[r[0, j]], x[r[1, j]])
                        ) * (
                            min(x[r[0, i]], x[r[1, i]]) - max(x[r[0, j]], x[r[1, j]])
                        )
                        if cond < 0:
                            PE += 1
            else:
                eb0 = (ea22 * eq1 - ea12 * eq2) / det_ea
                eb1 = (-ea21 * eq1 + ea11 * eq2) / det_ea
                if 0 < eb0 < 1 and 0 < eb1 < 1:
                    PE += 1
                elif ((eb0 == 0 or eb0 == 1) and (0 < eb1 < 1)) or (
                    (eb1 == 0 or eb1 == 1) and (0 < eb0 < 1)
                ):
                    if r[1, i] != r[0, j] and r[0, i] != r[0, j]:
                        PE += 1

    PE1 = PE * (10.0 ** 15)

    # True Euclidean cable length
    Ll = 0.0
    for i in range(FJ):
        dx = x[r[0, i]] - x[r[1, i]]
        dy = y[r[0, i]] - y[r[1, i]]
        Ll += math.hypot(dx, dy)

    LP = Ll * 13.7816
    COST = Z + C + PE1 + LP

    return S2, r, COST, Z, C, Sr, Ll, LP