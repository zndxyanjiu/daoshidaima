import math
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuses `_matlab_round`, `_build_adj_weighted`, and `_plot_cable_layout` from `main_2.py`.


def run_main1():
    """
    Two-stage niching PSO variant (main1.m) with topology + substation distance niching
    (`a = 2`, `l = 0.1`, niche capacity `h = sizepop`).
    Assumes `current1`, `start`, `mst2`, and `fit_ao` are imported/defined in scope.
    """
    t0 = time.perf_counter()
    solution_no = 100
    sizepop = 100
    m_iter = 1000
    maxgen = 1000
    fj = 27
    a_div = 2.0
    h_cap = 1 * sizepop
    l_ratio = 0.1
    dim = 2 * fj + 2

    x = np.zeros(fj + 1, dtype=float)
    y = np.zeros(fj + 1, dtype=float)
    x[1:] = pd.read_excel("桂山数据.xlsx", usecols="A", skiprows=1, nrows=fj, header=None).iloc[:, 0].to_numpy(float)
    y[1:] = pd.read_excel("桂山数据.xlsx", usecols="B", skiprows=1, nrows=fj, header=None).iloc[:, 0].to_numpy(float)
    _, Ir, _ = current1()

    popmax = np.array([(fj + 1 - i) * i for i in range(1, fj + 1)], dtype=float)
    popmin, popmin2, popmax2, popmin3, popmax3 = 1.0, 0.0, 6000.0, 1.0, 6.0
    c1, c2, w = 2.0, 2.0, 0.9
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
    bestfitness = float(fitness[bestindex])
    zbest = pop[bestindex, :].copy()
    gbest = pop.copy()
    fitnessgbest = fitness.copy()
    fitnesszbest = bestfitness

    slbest = np.zeros_like(pop)
    sgbest = np.zeros_like(pop)
    sgbestf = fitness.copy()
    SGBEST = np.empty((0, dim), dtype=float)
    SGBESTK = []
    SGBESTF = np.empty(0, dtype=float)
    niche_counts = np.zeros(m_iter, dtype=int)

    for t in range(1, m_iter + 1):
        if t <= l_ratio * m_iter:
            SGBEST = np.empty((0, dim), dtype=float)
            SGBESTK = []
            SGBESTF = np.empty(0, dtype=float)

            min_fit = float(np.min(fitness))
            for i in range(solution_no):
                if fitness[i] == min_fit:
                    slbest[i, :] = pop[i, :]
                    continue

                fit_vec = np.zeros(sizepop, dtype=float)
                dif = np.zeros(sizepop, dtype=float)
                dif1 = np.zeros(sizepop, dtype=float)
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
                        dist_p = math.hypot(pop[i, fj] - pop[j, fj], pop[i, fj + 1] - pop[j, fj + 1])
                        while len(dp_list) <= j:
                            dp_list.append(0.0)
                        dp_list[j] = dist_p
                        dp_arr = np.array(dp_list, dtype=float)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            dif[j] = (
                                (dif1[j] - np.min(dif1)) / (np.max(dif1) - np.min(dif1))
                                + (dist_p - np.min(dp_arr)) / (np.max(dp_arr) - np.min(dp_arr))
                            ) / a_div
                    fit_vec[j] = dif[j] * fitness[j]

                ind = np.argsort(fit_vec, kind="stable")
                for j in range(1, sizepop):
                    if fitness[ind[j]] < fitness[i]:
                        slbest[i, :] = pop[ind[j], :]
                        break

            sgbestf = fitness.copy()
            sgbest = slbest.copy()
            partical = np.column_stack([pop, slbest, sgbest, gbest, fitnessgbest, V, sgbestf])

            if t == round(l_ratio * m_iter):
                count2 = 0
                partical0 = []
                SGBEST_rows = []
                SGBESTK = []
                SGBESTF_list = []
                SGBESTlowF_list = []

                while partical.shape[0] > 0:
                    count2 += 1
                    ind = np.argsort(fitness, kind="stable")
                    best0 = int(ind[0])

                    SGBEST_rows.append(partical[best0, :dim].copy())
                    SGBESTK.append(K_list[best0].copy())
                    SGBESTF_list.append(float(fitness[best0]))

                    temp_partical = [partical[best0, :].copy()]
                    temp_fit = [float(fitness[best0])]

                    partical = np.delete(partical, best0, axis=0)
                    fitness = np.delete(fitness, best0)
                    del K_list[best0]

                    idx_tp = 0
                    while idx_tp < len(temp_partical):
                        if len(temp_fit) >= h_cap:
                            break
                        target_sl = temp_partical[idx_tp][:dim]
                        while partical.shape[0] > 0:
                            matches = np.flatnonzero(
                                np.all(partical[:, dim : 2 * dim] == target_sl, axis=1)
                            )
                            if matches.size == 0:
                                break
                            pos0 = int(matches[0])
                            temp_partical.append(partical[pos0, :].copy())
                            temp_fit.append(float(fitness[pos0]))
                            partical = np.delete(partical, pos0, axis=0)
                            fitness = np.delete(fitness, pos0)
                            del K_list[pos0]
                        idx_tp += 1

                    temp_partical_arr = np.vstack(temp_partical)
                    temp_fit_arr = np.array(temp_fit, dtype=float)
                    ind_tf = np.argsort(temp_fit_arr, kind="stable")

                    SGBESTlowF_list.append(float(temp_fit_arr[ind_tf[-1]]))
                    SGBEST_rows[-1] = temp_partical_arr[ind_tf[0], :dim].copy()
                    SGBESTF_list[-1] = float(np.min(temp_fit_arr))

                    temp_partical_arr[:, 2 * dim : 3 * dim] = SGBEST_rows[-1]
                    temp_partical_arr[:, 5 * dim + 1] = SGBESTF_list[-1]

                    if count2 > 1:
                        prev_n = count2 - 1
                        dif_n = np.zeros(prev_n, dtype=float)
                        dif1_n = np.zeros(prev_n, dtype=float)
                        dp_n = np.zeros(prev_n, dtype=float)
                        cur_k = SGBESTK[-1]
                        cur_sb = SGBEST_rows[-1]

                        for j in range(prev_n):
                            kj = SGBESTK[j]
                            for p in range(fj + 1):
                                for q in range(p, fj + 1):
                                    if (cur_k[p, q] * kj[p, q] == 0) and (cur_k[p, q] + kj[p, q] > 0):
                                        dif1_n[j] += 1.0
                            dp_n[j] = math.hypot(
                                cur_sb[fj] - SGBEST_rows[j][fj],
                                cur_sb[fj + 1] - SGBEST_rows[j][fj + 1],
                            )
                            with np.errstate(divide="ignore", invalid="ignore"):
                                dif_n[j] = (
                                    (dif1_n[j] - np.min(dif1_n)) / (np.max(dif1_n) - np.min(dif1_n))
                                    + (dp_n[j] - np.min(dp_n)) / (np.max(dp_n) - np.min(dp_n))
                                ) / a_div

                        ind_n = np.argsort(dif_n, kind="stable")
                        best_merge = int(ind_n[0])
                        if SGBESTF_list[-1] > SGBESTlowF_list[best_merge]:
                            temp_partical_arr[:, 2 * dim : 3 * dim] = SGBEST_rows[best_merge]
                            temp_partical_arr[:, 5 * dim + 1] = SGBESTF_list[best_merge]
                            SGBEST_rows.pop()
                            SGBESTK.pop()
                            SGBESTF_list.pop()
                            SGBESTlowF_list.pop()
                            count2 -= 1

                    partical0.append(temp_partical_arr)

                partical = np.vstack(partical0)
                SGBEST = np.vstack(SGBEST_rows) if SGBEST_rows else np.empty((0, dim), dtype=float)
                SGBESTF = np.array(SGBESTF_list, dtype=float)
                niche_counts[t - 1] = SGBEST.shape[0]

            pop = partical[:, :dim].copy()
            slbest = partical[:, dim : 2 * dim].copy()
            sgbest = partical[:, 2 * dim : 3 * dim].copy()
            gbest = partical[:, 3 * dim : 4 * dim].copy()
            fitnessgbest = partical[:, 4 * dim].copy()
            V = partical[:, 4 * dim + 1 : 5 * dim + 1].copy()
            sgbestf = partical[:, 5 * dim + 1].copy()

            fitness = np.zeros(solution_no, dtype=float)
            K_list = [None] * solution_no
            for i in range(solution_no):
                s2b_i, rb_i, fit_i, _, _, _, _, _ = fit_ao(pop[i, :], Ir, x, y)
                fitness[i] = fit_i
                K_list[i] = _build_adj_weighted(s2b_i, rb_i, fj)

        guide = slbest if t < l_ratio * maxgen else sgbest
        for i in range(sizepop):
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

            if t >= l_ratio * m_iter and fitness[i] < sgbestf[i]:
                old_sg = sgbest[i, :].copy()
                d_matches = np.flatnonzero(np.all(SGBEST == old_sg, axis=1))
                SGBEST = np.vstack([SGBEST, pop[i, :]])
                SGBESTF = np.append(SGBESTF, fitness[i])
                if d_matches.size > 0:
                    SGBEST = np.delete(SGBEST, d_matches, axis=0)
                    SGBESTF = np.delete(SGBESTF, d_matches)

                pos = np.flatnonzero(np.all(sgbest[:, :dim] == old_sg[:dim], axis=1))
                for p_idx in pos:
                    sgbest[p_idx, :] = pop[i, :].copy()
                    sgbestf[p_idx] = fitness[i]
                sgbestf[i] = fitness[i]
                sgbest[i, :] = pop[i, :].copy()

            if fitness[i] < fitnesszbest:
                zbest = pop[i, :].copy()
                fitnesszbest = float(fitness[i])

        GBestF = fitnesszbest
        if t % 100 == 0:
            print(f"At iteration {t} the best solution fitness is {GBestF}")
        curve[t - 1] = GBestF

    plt.figure(1)
    plt.plot(np.arange(1, m_iter + 1), curve)
    plt.title(f"适应度曲线 终止次数={m_iter}")
    plt.xlabel("进化代数")
    plt.ylabel("适应度")
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    n_niches = SGBEST.shape[0]
    Zb = np.zeros(n_niches, dtype=float)
    Cb = np.zeros(n_niches, dtype=float)
    Llb = np.zeros(n_niches, dtype=float)
    LPb = np.zeros(n_niches, dtype=float)

    for i in range(n_niches):
        s2b, rb, _, Zb[i], Cb[i], _, Llb[i], LPb[i] = fit_ao(SGBEST[i, :], Ir, x, y)
        _plot_cable_layout(i + 2, x, y, SGBEST[i, :], s2b, rb, fj)

    plt.show()
    print(f"Elapsed time: {time.perf_counter() - t0:.2f}s")
    return SGBEST, SGBESTF, curve, Zb, Cb, Llb, LPb