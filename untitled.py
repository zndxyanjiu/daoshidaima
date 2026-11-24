import math
import time
import matplotlib.pyplot as plt
import numpy as np


def levy(d):
    """Generate a d-dimensional Lévy flight step vector (beta = 1.5)."""
    beta = 1.5
    sigma = (
        math.gamma(1.0 + beta)
        * math.sin(math.pi * beta / 2.0)
        / (math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0)))
    ) ** (1.0 / beta)
    u = np.random.randn(d) * sigma
    v = np.random.randn(d)
    return u / (np.abs(v) ** (1.0 / beta))


def run_untitled(SGBEST, x, y, rb, S2b, Srb, FJ=27):
    """
    Plot cable network layouts for each row in `SGBEST` (`untitled.m`).
    Assumes `rb` uses 0-based node indices (0 = substation, 1..FJ = turbines).
    """
    t0 = time.perf_counter()
    SGBEST = np.asarray(SGBEST, dtype=float)
    x = np.asarray(x, dtype=float).copy()
    y = np.asarray(y, dtype=float).copy()
    rb = np.asarray(rb, dtype=int)
    S2b = np.asarray(S2b, dtype=int).ravel()
    Srb = np.asarray(Srb, dtype=int).copy()

    colors = [(1, "b"), (2, "g"), (3, "m"), (4, "y"), (5, "r"), (6, "k")]

    for idx_s in range(SGBEST.shape[0]):
        x[0] = SGBEST[idx_s, FJ]
        y[0] = SGBEST[idx_s, FJ + 1]
        coords = np.column_stack([x, y])

        plt.figure(idx_s + 2)
        plt.scatter(x[1 : FJ + 1], y[1 : FJ + 1], s=5, c="k")
        plt.scatter(x[0], y[0], c="g")
        for ii in range(len(x)):
            plt.text(x[ii], y[ii], str(ii + 1))

        K = np.zeros((FJ + 1, FJ + 1), dtype=int)
        for col in range(rb.shape[1]):
            K[rb[0, col], rb[1, col]] = 1

        for ctype, col_str in colors:
            T = np.zeros((FJ + 1, FJ + 1), dtype=int)
            a_idx = np.flatnonzero(S2b == ctype)
            for a_val in a_idx:
                b_cols = np.flatnonzero(rb[1, :] == a_val + 1)
                for b_c in b_cols:
                    T[rb[0, b_c], rb[1, b_c]] = 1
            rows, cols = np.nonzero(T)
            for r0, c0 in zip(rows, cols):
                plt.plot([coords[r0, 0], coords[c0, 0]], [coords[r0, 1], coords[c0, 1]], color=col_str)

        if Srb.size > 1:
            Srb[:-1] = Srb[1:]

    plt.show()
    print(f"Elapsed time: {time.perf_counter() - t0:.2f}s")