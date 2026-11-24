import math
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _matlab_round(val):
    return np.sign(val) * np.floor(np.abs(val) + 0.5)


def _levy(d):
    beta = 1.5
    sigma = (
        math.gamma(1.0 + beta)
        * math.sin(math.pi * beta / 2.0)
        / (math.gamma((1.0 + beta) / 2.0) * beta * (2.0 ** ((beta - 1.0) / 2.0)))
    ) ** (1.0 / beta)
    u = np.random.randn(d) * sigma
    v = np.random.randn(d)
    return u / (np.abs(v) ** (1.0 / beta))


def _build_adj_weighted(s2b, rb, fj):
    k_mat = np.zeros((fj + 1, fj + 1), dtype=float)
    for k in range(rb.shape[1]):
        u, v = int(rb[0, k]), int(rb[1, k])
        k_mat[u, v] = s2b[k]
        k_mat[v, u] = s2b[k]
    return k_mat


def run_tpsao():
    """
    Two-stage niching PSO + Aquila Optimizer (`tpsao.m`).
    Assumes `current1`, `start`, `mst2`, and `fit_ao` are imported/defined in scope.
    """
    t0 = time.perf_counter()
    solution_no = 100
    sizepop = 100
    m_iter = 1000
    fj = 27
    dim = 2 * fj + 2
    a_div = 3.0
    l_ratio = 0.1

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

    pop0 = np.zeros((solution_no, dim), dtype=float)
    V = np.zeros((solution_no, dim), dtype=float)
    for i in range(solution_no):
        uu, vv, order, A1, _ = start()
        S1 = mst2(uu, vv, order, Ir)
        S3 = np.zeros(fj, dtype=float)
        A1_row2 = np.asarray(A1)[1, :]
        for k1 in range(fj):
            S3[np.flatnonzero(A1_row2 == k1 + 2)] = S1[k1]
        pop0[i, :fj] = order[:fj]
        pop0[i, fj] = uu
        pop0[i, fj + 1] = vv
        pop0[i, fj + 2 : dim] = S3
        V[i, :fj] = 100.0 * np.random.rand(fj) - 50.0
        V[i, fj + 2 : dim] = 2.0 * np.random.rand(fj) - 1.0

    fitness = np.zeros(solution_no, dtype=float)
    K_list = [None] * solution_no
    for i in range(solution_no):
        s2b_i, rb_i, fit_i, _, _, _, _, _ = fit_ao(pop0[i, :], Ir, x, y)
        fitness[i] = fit_i
        K_list[i] = _build_adj_weighted(s2b_i, rb_i, fj)

    order_idx = np.argsort(fitness, kind="stable")
    fitness = fitness[order_idx]
    pop = pop0[order_idx, :].copy()

    curve = np.zeros(m_iter, dtype=float)
    bestindex = int(np.argmin(fitness))
    gbest_f = float(fitness[bestindex])
    gbest_x = pop[bestindex, :].copy()
    zbest = pop[bestindex, :].copy()
    gbest = pop.copy()
    fitnessgbest = fitness.copy()
    fitnesszbest = gbest_f

    for t in range(1, m_iter + 1):
        G2 = 2.0 * np.random.rand() - 1.0
        G1 = 0.001
        QF = 2000.0 ** ((2.0 * np.random.rand() - 1.0) / ((1.0 - m_iter) ** 2))

        # Compute slbest via topology + cable-type + substation distance
        slbest = np.zeros_like(pop)
        for i in range(solution_no):
            fit_vec = np.zeros(sizepop, dtype=float)
            dif = np.zeros(sizepop, dtype=float)
            dif1 = np.zeros(sizepop, dtype=float)
            dif2 = np.zeros(sizepop, dtype=float)
            dp_list = []

            for j in range(sizepop):
                if j == i:
                    dif[j] = 0.0
                else:
                    ki, kj = K_list[i], K_list[j]
                    for p in range(fj + 1):
                        for q in range(p, fj + 1):
                            if (ki[p, q] * kj[p, q] == 0) and (ki[p, q] + kj[p, q] > 0):
                                dif1[j] += 1.0
                                if ki[p, q] != kj[p, q]:
                                    dif2[j] += 1.0
                    dist_p = math.hypot(pop[i, fj] - pop[j, fj], pop[i, fj + 1] - pop[j, fj + 1])
                    while len(dp_list) <= j:
                        dp_list.append(0.0)
                    dp_list[j] = dist_p
                    dp_arr = np.array(dp_list, dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dif[j] = (
                            (dif1[j] - np.min(dif1)) / (np.max(dif1) - np.min(dif1))
                            + (dif2[j] - np.min(dif2)) / (np.max(dif2) - np.min(dif2))
                            + (dist_p - np.min(dp_arr)) / (np.max(dp_arr) - np.min(dp_arr))
                        ) / a_div
                fit_vec[j] = dif[j] * (fitness[j] - fitness[i])

            ind = np.argsort(fit_vec, kind="stable")
            slbest[i, :] = pop[ind[1], :]

        # Re-evaluate fitness & K
        for i in range(solution_no):
            s2b_i, rb_i, fit_i, _, _, _, _, _ = fit_ao(pop[i, :], Ir, x, y)
            fitness[i] = fit_i
            K_list[i] = _build_adj_weighted(s2b_i, rb_i, fj)

        guide = slbest
        if t >= l_ratio * m_iter:
            # PSO stage
            for i in range(solution_no):
                V[i, :] = (
                    (1.0 - t / m_iter) * V[i, :]
                    + c1 * np.random.rand() * (gbest[i, :] - pop[i, :])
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

                if fitness[i] < fitnessgbest[i]:
                    gbest[i, :] = pop[i, :].copy()
                    fitnessgbest[i] = fitness[i]
                if fitness[i] < fitnesszbest:
                    zbest = pop[i, :].copy()
                    fitnesszbest = float(fitness[i])

            gbest_f = fitnesszbest
        else:
            # AO Eq. (14) stage
            for i in range(solution_no):
                cand = (
                    QF * guide[i, :]
                    - (G2 * pop[i, :] * np.random.rand())
                    - G1 * _levy(dim)
                    + np.random.rand() * G2
                )
                cand[:fj] = np.clip(_matlab_round(cand[:fj]), popmin, popmax)
                cand[fj : fj + 2] = np.clip(cand[fj : fj + 2], popmin2, popmax2)
                cand[fj + 2 : dim] = np.clip(_matlab_round(cand[fj + 2 : dim]), popmin3, popmax3)

                s2b_i, rb_i, fit_new, _, _, _, _, _ = fit_ao(cand, Ir, x, y)
                if fit_new < fitness[i]:
                    fitness[i] = fit_new
                    pop[i, :] = cand
                    K_list[i] = _build_adj_weighted(s2b_i, rb_i, fj)

            best_i = int(np.argmin(fitness))
            if fitness[best_i] < gbest_f:
                gbest_f = float(fitness[best_i])
                gbest_x = pop[best_i, :].copy()
                zbest = gbest_x.copy()
                fitnesszbest = gbest_f

        if t % 100 == 0:
            print(f"At iteration {t} the best solution fitness is {gbest_f}")
        curve[t - 1] = gbest_f

    final_order = np.argsort(fitness, kind="stable")
    fitness = fitness[final_order]
    pop = pop[final_order, :]

    s2b, rb, _, zb, cb, srb, llb, lpb = fit_ao(gbest_x, Ir, x, y)

    # Figure 1: Convergence curve
    plt.figure(1)
    plt.plot(np.arange(1, m_iter + 1), curve)
    plt.title(f"适应度曲线 终止次数={m_iter}")
    plt.xlabel("进化代数")
    plt.ylabel("适应度")
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    # Figures 2 & 3: S2b and Srb cable layouts
    x_plot = x.copy()
    y_plot = y.copy()
    x_plot[0] = gbest_x[fj]
    y_plot[0] = gbest_x[fj + 1]
    coords = np.column_stack([x_plot, y_plot])

    def _plot_net(fig_num, cable_types):
        plt.figure(fig_num)
        plt.scatter(x_plot[1:], y_plot[1:], s=5, c="k")
        plt.scatter(x_plot[0], y_plot[0], c="g")
        for ii in range(len(x_plot)):
            plt.text(x_plot[ii], y_plot[ii], str(ii + 1))
        for ctype, col in [(1, "b"), (2, "g"), (3, "m"), (4, "y"), (5, "r"), (6, "k")]:
            matched = np.flatnonzero(cable_types == ctype)
            for m_idx in matched:
                cols = np.flatnonzero(rb[1, :] == m_idx + 1)
                for c in cols:
                    r0, r1 = int(rb[0, c]), int(rb[1, c])
                    plt.plot([coords[r0, 0], coords[r1, 0]], [coords[r0, 1], coords[r1, 1]], color=col)

    _plot_net(2, s2b)
    _plot_net(3, srb[1:])
    plt.show()
    print(f"Elapsed time: {time.perf_counter() - t0:.2f}s")
    return gbest_x, float(curve[-1]), zb, cb, llb, lpb