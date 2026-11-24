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


def run_psao():
    """
    Hybrid Particle Swarm + Aquila Optimizer (psao.m) for wind farm submarine cable layout.
    Assumes `current1`, `start`, `mst2`, and `fit_ao` are imported/defined in scope.
    """
    t0 = time.perf_counter()
    solution_no = 100
    m_iter = 2000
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
        V[i, fj : fj + 2] = 1000.0 * np.random.rand(2) - 500.0
        V[i, fj + 2 : dim] = 2.0 * np.random.rand(fj) - 1.0

    fitness = np.array([fit_ao(pop0[i, :], Ir, x, y)[2] for i in range(solution_no)], dtype=float)
    order_idx = np.argsort(fitness, kind="stable")
    fitness = fitness[order_idx]
    pop = pop0[order_idx, :].copy()

    curve = np.zeros(m_iter, dtype=float)
    gbest_f = float(fitness[0])
    gbest_x = pop[0, :].copy()
    bestindex = int(np.argmin(fitness))
    bestfitness = float(fitness[bestindex])
    zbest = pop[bestindex, :].copy()
    gbest = pop.copy()
    fitnessgbest = fitness.copy()
    fitnesszbest = bestfitness
    fitness_new = np.zeros((m_iter, solution_no), dtype=float)

    for t in range(1, m_iter + 1):
        G2 = 2.0 * np.random.rand() - 1.0
        G1 = 0.001
        QF = 2000.0 ** ((2.0 * np.random.rand() - 1.0) / ((1.0 - m_iter) ** 2))

        if t >= 0.1 * m_iter:
            # PSO stage
            for i in range(solution_no):
                V[i, :] = (
                    (1.0 - t / m_iter) * V[i, :]
                    + c1 * np.random.rand() * (gbest[i, :] - pop[i, :])
                    + c2 * (zbest - pop[i, :]) * np.random.rand()
                )
                V[i, :fj] = np.clip(V[i, :fj], Vmin1, Vmax1)
                V[i, fj : fj + 2] = np.clip(V[i, fj : fj + 2], Vmin2, Vmax2)
                V[i, fj + 2 : dim] = np.clip(V[i, fj + 2 : dim], Vmin3, Vmax3)

                pop[i, :fj] = np.clip(_matlab_round(pop[i, :fj] + V[i, :fj]), popmin, popmax)
                pop[i, fj : fj + 2] = np.clip(pop[i, fj : fj + 2] + V[i, fj : fj + 2], popmin2, popmax2)
                pop[i, fj + 2 : dim] = np.clip(
                    _matlab_round(pop[i, fj + 2 : dim] + V[i, fj + 2 : dim]), popmin3, popmax3
                )

                fit_val = float(fit_ao(pop[i, :], Ir, x, y)[2])
                fitness_new[t - 1, i] = fit_val
                if fit_val < fitnessgbest[i]:
                    gbest[i, :] = pop[i, :].copy()
                    fitnessgbest[i] = fit_val
                if fit_val < fitnesszbest:
                    zbest = pop[i, :].copy()
                    fitnesszbest = fit_val

            gbest_x = zbest.copy()
            gbest_f = fitnesszbest
        else:
            # Aquila Optimizer Eq. (14) stage
            for i in range(solution_no):
                cand = QF * gbest_x - (G2 * pop[i, :] * np.random.rand()) - G1 * _levy(dim) + np.random.rand() * G2
                cand[:fj] = np.clip(_matlab_round(cand[:fj]), popmin, popmax)
                cand[fj : fj + 2] = np.clip(cand[fj : fj + 2], popmin2, popmax2)
                cand[fj + 2 : dim] = np.clip(_matlab_round(cand[fj + 2 : dim]), popmin3, popmax3)

                fit_val = float(fit_ao(cand, Ir, x, y)[2])
                fitness_new[t - 1, i] = fit_val
                if fit_val < fitness[i]:
                    fitness[i] = fit_val
                    pop[i, :] = cand

            best_i = int(np.argmin(fitness))
            if fitness[best_i] < gbest_f:
                gbest_f = float(fitness[best_i])
                gbest_x = pop[best_i, :].copy()
            zbest = gbest_x.copy()
            fitnesszbest = gbest_f

        if t % 100 == 0:
            print(f"At iteration {t} the best solution fitness is {gbest_f}")
        curve[t - 1] = gbest_f

    # Final sort & evaluation
    final_order = np.argsort(fitness, kind="stable")
    fitness = fitness[final_order]
    pop = pop[final_order, :]

    best_pos = gbest_x.copy()
    best_score = float(curve[-1])
    s2b, rb, _, zb, cb, srb, llb, lpb = fit_ao(gbest_x, Ir, x, y)

    # Figure 1: Convergence curve
    plt.figure(1)
    plt.plot(np.arange(1, m_iter + 1), curve)
    plt.title(f"适应度曲线 终止次数={m_iter}")
    plt.xlabel("进化代数")
    plt.ylabel("适应度")
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    # Figures 2 & 3: Cable topologies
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
    return best_pos, best_score, zb, cb, llb, lpb