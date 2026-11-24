import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def matlab_round(val):
    """Round half away from zero to match MATLAB's round()."""
    return np.sign(val) * np.floor(np.abs(val) + 0.5)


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


def clamp_candidate(row, fj, popmin, popmax, popmin2, popmax2, popmin3, popmax3):
    """Round and clamp cable-order, substation-coordinate, and cable-type segments."""
    row = row.copy()
    row[:fj] = np.clip(matlab_round(row[:fj]), popmin, popmax)
    row[fj : fj + 2] = np.clip(row[fj : fj + 2], popmin2, popmax2)
    row[fj + 2 : 2 * fj + 2] = np.clip(
        matlab_round(row[fj + 2 : 2 * fj + 2]), popmin3, popmax3
    )
    return row


def plot_ao_results(curve, m_iter, x, y, gbest_x, s2b, rb, srb, fj, turbine_style="r*"):
    """Plot convergence curve, S2b cable topology, and Srb cable topology."""
    x_plot = x.copy()
    y_plot = y.copy()
    x_plot[0] = gbest_x[fj]
    y_plot[0] = gbest_x[fj + 1]
    coords = np.column_stack([x_plot, y_plot])

    # Figure 1: Convergence curve
    plt.figure(1)
    plt.plot(np.arange(1, m_iter + 1), curve)
    plt.title(f"适应度曲线 终止次数={m_iter}")
    plt.xlabel("进化代数")
    plt.ylabel("适应度")
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    def _plot_topology(fig_num, cable_types):
        plt.figure(fig_num)
        if turbine_style == "r*":
            plt.scatter(x_plot[1:], y_plot[1:], c="r", marker="*")
        else:
            plt.scatter(x_plot[1:], y_plot[1:], s=5, c="k")
        plt.scatter(x_plot[0], y_plot[0], c="g")
        for idx in range(len(x_plot)):
            plt.text(x_plot[idx], y_plot[idx], str(idx + 1))

        colors = [(1, "b"), (2, "g"), (3, "m"), (4, "y"), (5, "r"), (6, "k")]
        for ctype, col in colors:
            matched = np.flatnonzero(cable_types == ctype)
            for m_idx in matched:
                cols = np.flatnonzero(rb[1, :] == m_idx + 1)
                for c in cols:
                    r0, r1 = int(rb[0, c]), int(rb[1, c])
                    plt.plot([coords[r0, 0], coords[r1, 0]], [coords[r0, 1], coords[r1, 1]], color=col)

    _plot_topology(2, s2b)
    srb_shifted = srb[1:]
    _plot_topology(3, srb_shifted)
    plt.show()