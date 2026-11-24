import math
import time
import numpy as np
import pandas as pd

# Assumes `current1`, `start`, `mst2`, `fit_ao`, and the `ao_common` helpers are imported.


def run_ao1():
    """Hybrid Chaotic-Substation AO + PSO cable layout optimizer (ao1.m)."""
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
    umax, umin = 4000.0, 2000.0

    # 2D Chaotic map sequence (4001 elements)
    xx = np.zeros(4001, dtype=float)
    yy = np.zeros(4001, dtype=float)
    xx[0], yy[0] = 0.5, 0.5
    a_c, k_c = 0.6, 0.8
    for n in range(4000):
        xx[n + 1] = math.sin(21.0 / a_c * (yy[n] + 3.0) * k_c * xx[n] * (1.0 - k_c * xx[n]))
        yy[n + 1] = math.sin(21.0 / (a_c * (k_c * xx[n + 1] + 3.0) * yy[n] * (1.0 - yy[n])))

    pop = np.zeros((solution_no, dim), dtype=float)
    V = np.zeros((solution_no, dim), dtype=float)
    for i in range(solution_no):
        uu, vv, order, A1, _ = start()
        S1 = mst2(uu, vv, order, Ir)
        S3 = np.zeros(fj, dtype=float)
        A1_row2 = np.asarray(A1)[1, :]
        for k1 in range(fj):
            S3[np.flatnonzero(A1_row2 == k1 + 2)] = S1[k1]
        pop[i, :fj] = order[:fj]
        pop[i, fj] = (umax - umin) * xx[1999] + umin
        pop[i, fj + 1] = (umax - umin) * yy[1999] + umin
        pop[i, fj + 2 : 2 * fj + 2] = S3
        V[i, :fj] = 100.0 * np.random.rand(fj) - 50.0
        V[i, fj : fj + 2] = 1000.0 * np.random.rand(2) - 500.0
        V[i, fj + 2 : 2 * fj + 2] = 2.0 * np.random.rand(fj) - 1.0

    fitness = np.array([fit_ao(pop[i, :], Ir, x, y)[2] for i in range(solution_no)], dtype=float)
    order_idx = np.argsort(fitness, kind="stable")
    fitness = fitness[order_idx]
    pop = pop[order_idx, :]

    gbest_f = float(fitness[0])
    gbest_x = pop[0, :].copy()
    zbest = gbest_x.copy()
    gbest = pop.copy()
    fitnessgbest = fitness.copy()
    fitnesszbest = gbest_f
    curve = np.zeros(m_iter, dtype=float)

    for t in range(1, m_iter + 1):
        G2 = 2.0 * np.random.rand() - 1.0
        G1 = 0.001
        QF = 2000.0 ** ((2.0 * np.random.rand() - 1.0) / ((1.0 - m_iter) ** 2))
        chaos_x = (umax - umin) * xx[1999 + t] + umin
        chaos_y = (umax - umin) * yy[1999 + t] + umin

        if t >= 0.1 * m_iter:
            # PSO phase
            for i in range(solution_no):
                V[i, :] = (
                    (1.0 - t / m_iter) * V[i, :]
                    + c1 * np.random.rand() * (gbest[i, :] - pop[i, :])
                    + c2 * (zbest - pop[i, :]) * np.random.rand()
                )
                V[i, :fj] = np.clip(V[i, :fj], Vmin1, Vmax1)
                V[i, fj : fj + 2] = np.clip(V[i, fj : fj + 2], Vmin2, Vmax2)
                V[i, fj + 2 : 2 * fj + 2] = np.clip(V[i, fj + 2 : 2 * fj + 2], Vmin3, Vmax3)

                pop[i, :] = clamp_candidate(
                    pop[i, :] + V[i, :], fj, popmin, popmax, popmin2, popmax2, popmin3, popmax3
                )
                pop[i, fj] = chaos_x
                pop[i, fj + 1] = chaos_y

                fit_new = float(fit_ao(pop[i, :], Ir, x, y)[2])
                if fit_new < fitnessgbest[i]:
                    gbest[i, :] = pop[i, :]
                    fitnessgbest[i] = fit_new
                if fit_new < fitnesszbest:
                    zbest = pop[i, :].copy()
                    fitnesszbest = fit_new
            gbest_x = zbest.copy()
            gbest_f = fitnesszbest
        else:
            # AO Eq. (14) phase (rand < 0 branch is never taken in MATLAB)
            for i in range(solution_no):
                cand = QF * gbest_x - (G2 * pop[i, :] * np.random.rand()) - G1 * levy(dim) + np.random.rand() * G2
                cand = clamp_candidate(cand, fj, popmin, popmax, popmin2, popmax2, popmin3, popmax3)
                cand[fj] = chaos_x
                cand[fj + 1] = chaos_y

                fit_new = float(fit_ao(cand, Ir, x, y)[2])
                if fit_new < fitness[i]:
                    fitness[i] = fit_new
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

    s2b, rb, _, zb, cb, srb, llb, lpb = fit_ao(gbest_x, Ir, x, y)
    plot_ao_results(curve, m_iter, x, y, gbest_x, s2b, rb, srb, fj, turbine_style="k")
    print(f"Elapsed time: {time.perf_counter() - t0:.2f}s")
    return gbest_x, curve[-1], zb, cb, llb, lpb