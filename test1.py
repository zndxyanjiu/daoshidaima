import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Assumes `current1`, `start1`, `mst2`, `fit_ao`, `a_wind_get_subswarm_guides`,
# `_matlab_round`, and `_build_adj_weighted` are imported/defined in scope.


def run_test1():
    """Multimodal PSO for wind farm cable layout using `A_Wind_getSubswarmGuides` (`test1.m`)."""
    t0 = time.perf_counter()
    sizepop = 100
    m_iter = 300
    fj = 27
    dim = 2 * fj + 2

    x = np.zeros(fj + 1, dtype=float)
    y = np.zeros(fj + 1, dtype=float)
    x[1:] = pd.read_excel("桂山数据.xlsx", usecols="A", skiprows=1, nrows=fj, header=None).iloc[:, 0].to_numpy(float)
    y[1:] = pd.read_excel("桂山数据.xlsx", usecols="B", skiprows=1, nrows=fj, header=None).iloc[:, 0].to_numpy(float)
    _, Ir, _ = current1()

    popmax = np.array([(fj + 1 - i) * i for i in range(1, fj + 1)], dtype=float)
    popmin, popmin2, popmax2, popmin3, popmax3 = 1.0, 0.0, 6000.0, 1.0, 6.0
    c1, c2 = 2.0, 2.0
    Vmax1, Vmin1 = 50.0, -50.0
    Vmax2, Vmin2 = 500.0, -500.0
    Vmax3, Vmin3 = 1.0, -1.0

    pop = np.zeros((sizepop, dim), dtype=float)
    V = np.zeros((sizepop, dim), dtype=float)
    for i in range(sizepop):
        uu, vv, order, A1, _ = start1()
        S1 = mst2(uu, vv, order, Ir)
        S3 = np.zeros(fj, dtype=float)
        A1_row2 = np.asarray(A1)[1, :]
        for k1 in range(fj):
            S3[np.flatnonzero(A1_row2 == k1 + 2)] = S1[k1]
        pop[i, :fj] = order[:fj]
        pop[i, fj] = uu
        pop[i, fj + 1] = vv
        pop[i, fj + 2 : dim] = S3
        V[i, :fj] = 100.0 * np.random.rand(fj) - 50.0
        V[i, fj : fj + 2] = 1000.0 * np.random.rand(2) - 500.0
        V[i, fj + 2 : dim] = 2.0 * np.random.rand(fj) - 1.0

    fitness = np.zeros(sizepop, dtype=float)
    K_list = [None] * sizepop
    for i in range(sizepop):
        s2b_i, rb_i, fit_i, _, _, _, _, _ = fit_ao(pop[i, :], Ir, x, y)
        fitness[i] = fit_i
        K_list[i] = _build_adj_weighted(s2b_i, rb_i, fj)

    gbest_f = float(np.min(fitness))
    curve = np.zeros(m_iter, dtype=float)
    pbest = pop.copy()
    fitnesspbest = fitness.copy()

    # Multimodal PSO loop
    for t in range(1, m_iter + 1):
        guide, sub_best_pos, sub_best_fit = a_wind_get_subswarm_guides(pop, fitness, K_list)

        for i in range(sizepop):
            V[i, :] = (
                (1.0 - t / m_iter) * V[i, :]
                + c1 * np.random.rand() * (pbest[i, :] - pop[i, :])
                + c2 * (guide[i, :] - pop[i, :]) * np.random.rand()
            )
            V[i, :fj] = np.clip(V[i, :fj], Vmin1, Vmax1)
            V[i, fj : fj + 2] = np.clip(V[i, fj : fj + 2], Vmin2, Vmax2)
            V[i, fj + 2 : dim] = np.clip(V[i, fj + 2 : dim], Vmin3, Vmax3)

            pop[i, :fj] = np.clip(_matlab_round(pop[i, :fj] + V[i, :fj]), popmin, popmax)
            pop[i, fj : fj + 2] = np.clip(pop[i, fj : fj + 2] + V[i, fj : fj + 2], popmin2, popmax2)
            pop[i, fj + 2 : dim] = np.clip(
                _matlab_round(pop[i, fj + 2 : dim] + V[i, fj + 2 : dim]), popmin3, popmax3
            )

            s2b_i, rb_i, fit_i, _, _, _, _, _ = fit_ao(pop[i, :], Ir, x, y)
            fitness[i] = fit_i
            K_list[i] = _build_adj_weighted(s2b_i, rb_i, fj)

            if fitness[i] < fitnesspbest[i]:
                pbest[i, :] = pop[i, :].copy()
                fitnesspbest[i] = fitness[i]
            if fitness[i] < gbest_f:
                gbest_f = float(fitness[i])

        curve[t - 1] = gbest_f
        if t % 10 == 0:
            print(f"At iteration {t} the best solution fitness is {gbest_f}")

    guide, sub_best_pos, sub_best_fit = a_wind_get_subswarm_guides(pop, fitness, K_list)

    # Figures
    plt.figure(1)
    plt.plot(np.arange(1, m_iter + 1), curve)
    plt.title(f"适应度曲线 终止次数={m_iter}")
    plt.xlabel("进化代数")
    plt.ylabel("适应度")
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    n_sub = sub_best_pos.shape[0]
    Zb = np.zeros(n_sub, dtype=float)
    Cb = np.zeros(n_sub, dtype=float)
    Llb = np.zeros(n_sub, dtype=float)
    LPb = np.zeros(n_sub, dtype=float)

    for idx_s in range(n_sub):
        s2b, rb, _, Zb[idx_s], Cb[idx_s], _, Llb[idx_s], LPb[idx_s] = fit_ao(sub_best_pos[idx_s, :], Ir, x, y)
        x_plot = x.copy()
        y_plot = y.copy()
        x_plot[0] = sub_best_pos[idx_s, fj]
        y_plot[0] = sub_best_pos[idx_s, fj + 1]
        coords = np.column_stack([x_plot, y_plot])

        plt.figure(idx_s + 2)
        plt.scatter(x_plot[1:], y_plot[1:], s=5, c="k")
        plt.scatter(x_plot[0], y_plot[0], c="g")
        for ii in range(len(x_plot)):
            plt.text(x_plot[ii], y_plot[ii], str(ii + 1))
        for ctype, col in [(1, "b"), (2, "g"), (3, "m"), (4, "y"), (5, "r"), (6, "k")]:
            matched = np.flatnonzero(s2b == ctype)
            for m_idx in matched:
                cols = np.flatnonzero(rb[1, :] == m_idx + 1)
                for c in cols:
                    r0, r1 = int(rb[0, c]), int(rb[1, c])
                    plt.plot([coords[r0, 0], coords[r1, 0]], [coords[r0, 1], coords[r1, 1]], color=col)

    plt.show()
    print(f"Elapsed time: {time.perf_counter() - t0:.2f}s")
    return sub_best_pos, sub_best_fit, curve, Zb, Cb, Llb, LPb