import time
import numpy as np
import pandas as pd

# Assumes `current1`, `start`, `mst2`, `fit_ao`, and the `ao_common` helpers are imported.


def run_ao(fixed_substation=False):
    """
    Aquila Optimizer for wind farm cable layout.
    - fixed_substation=False -> ao.m
    - fixed_substation=True  -> ao_dianzhan.m (substation locked at (3500, 3000))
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

    pop = np.zeros((solution_no, dim), dtype=float)
    for i in range(solution_no):
        uu, vv, order, A1, _ = start()
        S1 = mst2(uu, vv, order, Ir)
        S3 = np.zeros(fj, dtype=float)
        A1_row2 = np.asarray(A1)[1, :]
        for k1 in range(fj):
            S3[np.flatnonzero(A1_row2 == k1 + 2)] = S1[k1]
        pop[i, :fj] = order[:fj]
        pop[i, fj] = 3500.0 if fixed_substation else uu
        pop[i, fj + 1] = 3000.0 if fixed_substation else vv
        pop[i, fj + 2 : 2 * fj + 2] = S3

    fitness = np.array([fit_ao(pop[i, :], Ir, x, y)[2] for i in range(solution_no)], dtype=float)
    order_idx = np.argsort(fitness, kind="stable")
    fitness = fitness[order_idx]
    pop = pop[order_idx, :]

    gbest_f = float(fitness[0])
    gbest_x = pop[0, :].copy()
    curve = np.zeros(m_iter, dtype=float)

    alpha, delta = 0.1, 0.1
    to = np.arange(1, dim + 1, dtype=float)
    r = 10.0 + 0.0265 * to
    phi = -0.005 * to + 3.0 * np.pi / 2.0
    X_spiral = r * np.sin(phi)
    Y_spiral = r * np.cos(phi)

    for t in range(1, m_iter + 1):
        G2 = 2.0 * np.random.rand() - 1.0
        G1 = 2.0 * (1.0 - t / m_iter)
        QF = 2000.0 ** ((2.0 * np.random.rand() - 1.0) / ((1.0 - m_iter) ** 2))

        for i in range(solution_no):
            if t <= 0.1 * m_iter:
                if np.random.rand() < 0.5:
                    cand = gbest_x * (1.0 - t / m_iter) + (np.mean(pop, axis=0) - gbest_x) * np.random.rand()
                else:
                    rand_idx = np.random.randint(0, solution_no)
                    cand = gbest_x * levy(dim) + pop[rand_idx, :] + (Y_spiral - X_spiral) * np.random.rand()
            else:
                if np.random.rand() < 0.5:
                    cand = np.zeros(dim, dtype=float)
                    cand[:fj] = (gbest_x[:fj] - np.mean(pop[:, :fj], axis=0)) * alpha - np.random.rand() + (popmin + (popmax - popmin) * np.random.rand()) * delta
                    cand[fj : fj + 2] = (gbest_x[fj : fj + 2] - np.mean(pop[:, fj : fj + 2], axis=0)) * alpha - np.random.rand() + (popmin2 + (popmax2 - popmin2) * np.random.rand()) * delta
                    cand[fj + 2 : 2 * fj + 2] = (gbest_x[fj + 2 : 2 * fj + 2] - np.mean(pop[:, fj + 2 : 2 * fj + 2], axis=0)) * alpha - np.random.rand() + (popmin3 + (popmax3 - popmin3) * np.random.rand()) * delta
                else:
                    cand = QF * gbest_x - (G2 * pop[i, :] * np.random.rand()) - G1 * levy(dim) + np.random.rand() * G2

            cand = clamp_candidate(cand, fj, popmin, popmax, popmin2, popmax2, popmin3, popmax3)
            if fixed_substation:
                cand[fj] = 3500.0
                cand[fj + 1] = 3000.0

            fit_new = float(fit_ao(cand, Ir, x, y)[2])
            if fit_new < fitness[i]:
                fitness[i] = fit_new
                pop[i, :] = cand

        best_i = int(np.argmin(fitness))
        if fitness[best_i] < gbest_f:
            gbest_f = float(fitness[best_i])
            gbest_x = pop[best_i, :].copy()

        if t % 10 == 0:
            print(f"At iteration {t} the best solution fitness is {gbest_f}")
        curve[t - 1] = gbest_f

    s2b, rb, _, zb, cb, srb, llb, lpb = fit_ao(gbest_x, Ir, x, y)
    plot_ao_results(curve, m_iter, x, y, gbest_x, s2b, rb, srb, fj, turbine_style="r*")
    print(f"Elapsed time: {time.perf_counter() - t0:.2f}s")
    return gbest_x, curve[-1], zb, cb, llb, lpb