import math
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def _matlab_round(val):
    return np.sign(val) * np.floor(np.abs(val) + 0.5)


def _build_adj_weighted(s2b, rb, fj):
    k_mat = np.zeros((fj + 1, fj + 1), dtype=float)
    for k in range(rb.shape[1]):
        u, v = int(rb[0, k]), int(rb[1, k])
        k_mat[u, v] = s2b[k]
        k_mat[v, u] = s2b[k]
    return k_mat


def cal_dif(K, pop, i, Ir=None):
    """Compute normalized topology + substation-position dissimilarity vector from particle `i`."""
    pop = np.asarray(pop, dtype=float)
    sizepop = pop.shape[0]
    fj = int(pop.shape[1] // 2 - 1)
    dif_matrix = np.zeros(sizepop, dtype=float)
    dif1 = np.zeros(sizepop, dtype=float)
    dp = np.zeros(sizepop, dtype=float)

    ki = np.asarray(K[i])
    for j in range(sizepop):
        if j == i:
            dif_matrix[j] = np.nan
        else:
            kj = np.asarray(K[j])
            for p in range(fj + 1):
                for q in range(p, fj + 1):
                    if (ki[p, q] * kj[p, q] == 0) and (ki[p, q] + kj[p, q] > 0):
                        dif1[j] += 1.0
            dp[j] = math.hypot(pop[i, fj] - pop[j, fj], pop[i, fj + 1] - pop[j, fj + 1])

    d1_min, d1_max = float(np.min(dif1)), float(np.max(dif1))
    dp_min, dp_max = float(np.min(dp)), float(np.max(dp))
    for j in range(sizepop):
        if j == i:
            dif_matrix[j] = np.nan
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                dif_matrix[j] = (dif1[j] - d1_min) / (d1_max - d1_min) + (dp[j] - dp_min) / (dp_max - dp_min)
    return dif_matrix


def filter_solutions(solutions, fitness, min_distance, Ir, x, y):
    """Filter candidate cable layouts using topology/substation dissimilarity matrix."""
    solutions = np.asarray(solutions, dtype=float)
    fitness = np.asarray(fitness, dtype=float).ravel()
    if solutions.size == 0:
        return np.empty((0, solutions.shape[1] if solutions.ndim == 2 else 0), dtype=float), np.empty(0, dtype=float)

    fj = int(solutions.shape[1] // 2 - 1)
    idx = np.argsort(fitness, kind="stable")
    sorted_sols = solutions[idx, :]
    sorted_fit = fitness[idx]
    n_sols = sorted_sols.shape[0]

    K_list = []
    for i in range(n_sols):
        s2b_i, rb_i, _, _, _, _, _, _ = fit_ao(sorted_sols[i, :], Ir, x, y)
        K_list.append(_build_adj_weighted(s2b_i, rb_i, fj))

    dif_matrix = np.zeros((n_sols, n_sols), dtype=float)
    for i in range(n_sols):
        row = cal_dif(K_list, sorted_sols, i)
        r_max, r_min = float(np.nanmax(row)), float(np.nanmin(row))
        with np.errstate(divide="ignore", invalid="ignore"):
            dif_matrix[i, :] = (r_max - row) / (r_max - r_min)

    unique_sols = [sorted_sols[0, :]]
    unique_fits = [float(sorted_fit[0])]
    unique_idx = [0]

    for i in range(1, n_sols):
        dists = dif_matrix[i, unique_idx]
        if np.all(dists > min_distance):
            unique_sols.append(sorted_sols[i, :])
            unique_fits.append(float(sorted_fit[i]))
            unique_idx.append(i)

    return np.vstack(unique_sols), np.array(unique_fits, dtype=float)


def get_species_seeds(pop, fitness, radius):
    rem_pop = np.asarray(pop, dtype=float).copy()
    rem_fit = np.asarray(fitness, dtype=float).ravel().copy()
    seeds = []
    while rem_pop.shape[0] > 0:
        best_idx = int(np.argmin(rem_fit))
        seed = rem_pop[best_idx, :].copy()
        seeds.append(seed)
        keep = cdist(seed.reshape(1, -1), rem_pop).ravel() >= radius
        rem_pop = rem_pop[keep, :]
        rem_fit = rem_fit[keep]
    return np.vstack(seeds) if seeds else np.empty((0, pop.shape[1]), dtype=float)


def niche_size_method(distances):
    distances = np.asarray(distances, dtype=float).ravel()
    if distances.size <= 1:
        return 1
    sigma = float(np.median(distances))
    if sigma == 0.0:
        return 1
    densities = np.exp(-(distances ** 2) / (2.0 * sigma ** 2))
    diff_dens = np.diff(np.sort(densities)[::-1])
    k = int(np.argmax(np.abs(diff_dens))) + 1
    return max(1, min(k, len(distances) // 3))


def adaptive_niche_size(attraction, t, max_gen):
    attraction = np.asarray(attraction, dtype=float).ravel()
    n_rem = attraction.size
    if n_rem == 0:
        return 0
    base_size = max(2, int(round(n_rem * (0.3 - 0.2 * t / max_gen))))
    sigma = float(np.nanstd(attraction, ddof=1)) if n_rem > 1 else 0.0
    adj_factor = 1.0 + math.tanh(2.0 * (sigma - 0.5))
    k = int(round(base_size * adj_factor))
    return min(max(k, 3), n_rem // 2)


def run_untitled3():
    """
    NASPSO-improved adaptive-niche PSO for wind farm cable layout (`untitled3.m`).
    Assumes `current1`, `start`, `start1`, `mst2`, and `fit_ao` are imported/defined in scope.
    """
    t0 = time.perf_counter()
    sizepop = 100
    m_iter = 1000
    fj = 27
    l_ratio = 1.0
    dim = 2 * fj + 2

    x = np.zeros(fj + 1, dtype=float)
    y = np.zeros(fj + 1, dtype=float)
    x[1:] = pd.read_excel("桂山数据.xlsx", usecols="A", skiprows=1, nrows=fj, header=None).iloc[:, 0].to_numpy(float)
    y[1:] = pd.read_excel("桂山数据.xlsx", usecols="B", skiprows=1, nrows=fj, header=None).iloc[:, 0].to_numpy(float)
    _, Ir, _ = current1()

    popmax = np.array([(fj + 1 - i) * i for i in range(1, fj + 1)], dtype=float)
    popmin, popmin2, popmax2, popmin3, popmax3 = 1.0, 0.0, 6000.0, 1.0, 6.0
    Vmax1, Vmin1 = 50.0, -50.0
    Vmax2, Vmin2 = 500.0, -500.0
    Vmax3, Vmin3 = 1.0, -1.0

    w = 0.729
    c1 = 1.49445
    c2 = 1.49445

    pop = np.zeros((sizepop, dim), dtype=float)
    V = np.zeros((sizepop, dim), dtype=float)
    for i in range(sizepop):
        uu, vv, order, A1, _ = start()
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

    gbest_idx = int(np.argmin(fitness))
    gbest_f = float(fitness[gbest_idx])
    curve = np.zeros(m_iter, dtype=float)
    pbest = pop.copy()
    fitnesspbest = fitness.copy()
    gbest = pop[gbest_idx, :].copy()

    seeds_idx = []
    for t in range(1, m_iter + 1):
        max_fit, min_fit = float(np.max(fitnesspbest)), float(np.min(fitnesspbest))
        norm_fit = (fitnesspbest - min_fit) / (max_fit - min_fit + 1e-10)
        dif_matrix = np.zeros((sizepop, sizepop), dtype=float)
        attraction = np.zeros((sizepop, sizepop), dtype=float)

        for k in range(sizepop):
            dif_matrix[k, :] = cal_dif(K_list, pbest, k, Ir)
            attraction[k, :] = dif_matrix[k, :] * norm_fit

        # Species formation
        seeds_idx = []
        remaining_pop = np.arange(sizepop, dtype=int)
        remaining_fit = fitnesspbest.copy()

        while remaining_pop.size > 0:
            best_idx = int(np.argmin(remaining_fit))
            seed = int(remaining_pop[best_idx])
            seeds_idx.append(seed)
            remaining_pop = np.delete(remaining_pop, best_idx)
            remaining_fit = np.delete(remaining_fit, best_idx)

            if remaining_pop.size == 0:
                break

            att = attraction[seed, remaining_pop]
            k_niche = int(round(adaptive_niche_size(att, t, m_iter)))
            if k_niche > 0:
                members = np.argsort(att, kind="stable")[:k_niche]
                remaining_pop = np.delete(remaining_pop, members)
                remaining_fit = np.delete(remaining_fit, members)

        seeds_arr = np.array(seeds_idx, dtype=int)

        for i in range(sizepop):
            if seeds_arr.size > 0:
                if t <= l_ratio * m_iter:
                    attract_col = attraction[seeds_arr, i]
                    nearest_seed = int(np.nanargmin(attract_col)) if not np.all(np.isnan(attract_col)) else 0
                    guide = pbest[seeds_arr[nearest_seed], :]
                else:
                    col = attraction[:, i]
                    best_id = int(np.nanargmin(col)) if not np.all(np.isnan(col)) else i
                    guide = pbest[best_id, :]
            else:
                guide = gbest

            V[i, :] = (
                w * V[i, :]
                + c1 * np.random.rand() * (pbest[i, :] - pop[i, :])
                + c2 * (guide - pop[i, :]) * np.random.rand()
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

            if fitness[i] < fitnesspbest[i]:
                pbest[i, :] = pop[i, :].copy()
                fitnesspbest[i] = fitness[i]
                K_list[i] = _build_adj_weighted(s2b_i, rb_i, fj)

            if fitness[i] < gbest_f:
                gbest_f = float(fitness[i])
                gbest = pop[i, :].copy()

        # Periodic re-initialization of worst 10% every 20 iterations in first half
        if t % 20 == 0 and t <= 0.5 * m_iter:
            idx_desc = np.argsort(-fitnesspbest, kind="stable")
            reset_num = max(2, int(round(sizepop * 0.1)))
            for r_i in range(reset_num):
                target = int(idx_desc[r_i])
                uu, vv, order, A1, _ = start1()
                S1 = mst2(uu, vv, order, Ir)
                S3 = np.zeros(fj, dtype=float)
                A1_row2 = np.asarray(A1)[1, :]
                for k1 in range(fj):
                    S3[np.flatnonzero(A1_row2 == k1 + 2)] = S1[k1]
                pbest[target, :fj] = order[:fj]
                pbest[target, fj] = uu
                pbest[target, fj + 1] = vv
                pbest[target, fj + 2 : dim] = S3
                V[target, :fj] = 100.0 * np.random.rand(fj) - 50.0
                V[target, fj : fj + 2] = 1000.0 * np.random.rand(2) - 500.0
                V[target, fj + 2 : dim] = 2.0 * np.random.rand(fj) - 1.0

        curve[t - 1] = gbest_f
        if t % 10 == 0:
            print(f"At iteration {t} the best solution fitness is {gbest_f}")

    # Visualization
    plt.figure(1)
    plt.plot(np.arange(1, m_iter + 1), curve)
    plt.title(f"适应度曲线 终止次数={m_iter}")
    plt.xlabel("进化代数")
    plt.ylabel("适应度")
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    for idx_s, s_id in enumerate(seeds_idx):
        _, rb, _, _, _, srb, _, _ = fit_ao(pbest[s_id, :], Ir, x, y)
        srb_shifted = srb[1:]
        x_plot = x.copy()
        y_plot = y.copy()
        x_plot[0] = pbest[s_id, fj]
        y_plot[0] = pbest[s_id, fj + 1]
        coords = np.column_stack([x_plot, y_plot])

        plt.figure(idx_s + 2)
        plt.scatter(x_plot[1:], y_plot[1:], s=5, c="k")
        plt.scatter(x_plot[0], y_plot[0], c="g")
        for ii in range(len(x_plot)):
            plt.text(x_plot[ii], y_plot[ii], str(ii + 1))

        for ctype, col in [(1, "b"), (2, "g"), (3, "m"), (4, "y"), (5, "r"), (6, "k")]:
            matched = np.flatnonzero(srb_shifted == ctype)
            for m_idx in matched:
                cols = np.flatnonzero(rb[1, :] == m_idx + 1)
                for c in cols:
                    r0, r1 = int(rb[0, c]), int(rb[1, c])
                    plt.plot([coords[r0, 0], coords[r1, 0]], [coords[r0, 1], coords[r1, 1]], color=col)

    plt.show()
    print(f"Elapsed time: {time.perf_counter() - t0:.2f}s")
    return pbest, fitnesspbest, seeds_idx, curve