import math
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reuses `_matlab_round` and `_build_adj_weighted` from `tpsao.py`.


def run_test():
    """
    Two-stage niching PSO (`test.m`) using `start1()`, tangent-like fitness ratio
    `dif(i,j) / (fitness(i) - fitness(j))`, and constant inertia weight `w = 0.9`.
    Assumes `current1`, `start1`, `mst2`, and `fit_ao` are imported/defined in scope.
    """
    t0 = time.perf_counter()
    solution_no = 100
    m_iter = 1000
    fj = 27
    a_div = 2.0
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
        uu, vv, order, A1, _ = start1()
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
    count1 = np.zeros(m_iter, dtype=int)
    n_niches_hist = np.zeros(m_iter, dtype=int)

    slbest = np.zeros_like(pop)
    sgbest = np.zeros_like(pop)
    sgbestf = fitness.copy()
    SGBEST = np.empty((0, dim), dtype=float)
    SGBESTF = np.empty(0, dtype=float)

    for t in range(1, m_iter + 1):
        if t <= l_ratio * m_iter:
            dif = np.zeros((solution_no, solution_no), dtype=float)
            Fit = np.zeros((solution_no, solution_no), dtype=float)
            min_fit = float(np.min(fitness))

            for i in range(solution_no):
                dif1 = np.zeros(solution_no, dtype=float)
                dp = np.zeros(solution_no, dtype=float)
                ki = K_list[i]
                for j in range(solution_no):
                    if j != i:
                        kj = K_list[j]
                        for p in range(fj + 1):
                            for q in range(p, fj + 1):
                                if (ki[p, q] * kj[p, q] == 0) and (ki[p, q] + kj[p, q] > 0):
                                    dif1[j] += 1.0
                        dp[j] = math.hypot(pop[i, fj] - pop[j, fj], pop[i, fj + 1] - pop[j, fj + 1])

                d1_min, d1_max = float(np.min(dif1)), float(np.max(dif1))
                dp_min, dp_max = float(np.min(dp)), float(np.max(dp))
                for j in range(solution_no):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dif[i, j] = (
                            (dif1[j] - d1_min) / (d1_max - d1_min)
                            + (dp[j] - dp_min) / (dp_max - dp_min)
                        ) / a_div
                    if fitness[j] < fitness[i]:
                        Fit[i, j] = dif[i, j] / (fitness[i] - fitness[j])
                    else:
                        Fit[i, j] = 0.0

                ind = np.argsort(Fit[i, :], kind="stable")
                tF = Fit[i, ind]
                nz = np.flatnonzero(tF != 0.0)
                if fitness[i] == min_fit or nz.size == 0:
                    slbest[i, :] = pop[i, :]
                else:
                    slbest[i, :] = pop[ind[nz[0]], :]

            # Merge local basins
            GB_rows = []
            GK = []
            GF = []
            MF = []
            for i in range(solution_no):
                matches = np.flatnonzero(np.all(slbest == pop[i, :], axis=1))
                position = matches[matches != i]
                if matches.size > 0:
                    local_mf = [float(fitness[p_idx]) for p_idx in position]
                    count1[t - 1] += 1
                    slbest[i, :] = pop[i, :]
                    GB_rows.append(pop[i, :].copy())
                    GK.append(K_list[i].copy())
                    GF.append(float(fitness[i]))
                    MF.append(min(local_mf) if local_mf else float(fitness[i]))

                c1_val = int(count1[t - 1])
                if c1_val > 1 and matches.size > 0:
                    dif1_g = np.zeros(c1_val - 1, dtype=float)
                    dp_g = np.zeros(c1_val - 1, dtype=float)
                    cur_gk = GK[-1]
                    cur_gb = GB_rows[-1]
                    for d_idx in range(c1_val - 1):
                        gd = GK[d_idx]
                        for p in range(fj + 1):
                            for q in range(p, fj + 1):
                                if (cur_gk[p, q] * gd[p, q] == 0) and (cur_gk[p, q] + gd[p, q] > 0):
                                    dif1_g[d_idx] += 1.0
                        dp_g[d_idx] = math.hypot(cur_gb[fj] - GB_rows[d_idx][fj], cur_gb[fj + 1] - GB_rows[d_idx][fj + 1])

                    tF_g = np.zeros(c1_val - 1, dtype=float)
                    for d_idx in range(c1_val - 1):
                        with np.errstate(divide="ignore", invalid="ignore"):
                            td = (
                                (dif1_g[d_idx] - np.min(dif1_g)) / (np.max(dif1_g) - np.min(dif1_g))
                                + (dp_g[d_idx] - np.min(dp_g)) / (np.max(dp_g) - np.min(dp_g))
                            ) / a_div
                        if fitness[d_idx] < fitness[c1_val - 1]:
                            tF_g[d_idx] = td / (fitness[c1_val - 1] - fitness[d_idx])
                    best_g = int(np.argsort(tF_g, kind="stable")[0])
                    if GF[-1] > MF[best_g]:
                        for p_idx in position:
                            slbest[p_idx, :] = GB_rows[best_g]

            sgbestf = fitness.copy()
            sgbest = slbest.copy()
            partical = np.column_stack([pop, slbest, sgbest, gbest, fitnessgbest, V, sgbestf])

            # Group into niches and merge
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
                    target_sl = temp_partical[idx_tp][:dim]
                    if partical.shape[0] > 0:
                        m_rows = np.flatnonzero(np.all(partical[:, dim : 2 * dim] == target_sl, axis=1))
                        if m_rows.size > 0:
                            for m in m_rows:
                                temp_partical.append(partical[m, :].copy())
                                temp_fit.append(float(fitness[m]))
                            partical = np.delete(partical, m_rows, axis=0)
                            fitness = np.delete(fitness, m_rows)
                            for m in sorted(m_rows, reverse=True):
                                del K_list[int(m)]
                    idx_tp += 1

                temp_partical_arr = np.vstack(temp_partical)
                temp_fit_arr = np.array(temp_fit, dtype=float)
                ind_tf = np.argsort(temp_fit_arr, kind="stable")

                SGBESTlowF_list.append(float(np.mean(temp_fit_arr)))
                SGBEST_rows[-1] = temp_partical_arr[ind_tf[0], :dim].copy()
                SGBESTF_list[-1] = float(np.min(temp_fit_arr))

                temp_partical_arr[:, 2 * dim : 3 * dim] = SGBEST_rows[-1]
                temp_partical_arr[:, 5 * dim + 1] = SGBESTF_list[-1]

                if count2 > 1:
                    prev_n = count2 - 1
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
                        dp_n[j] = math.hypot(cur_sb[fj] - SGBEST_rows[j][fj], cur_sb[fj + 1] - SGBEST_rows[j][fj + 1])

                    with np.errstate(divide="ignore", invalid="ignore"):
                        dif_n = (
                            (dif1_n - np.min(dif1_n)) / (np.max(dif1_n) - np.min(dif1_n))
                            + (dp_n - np.min(dp_n)) / (np.max(dp_n) - np.min(dp_n))
                        ) / a_div
                    best_merge = int(np.argsort(dif_n, kind="stable")[0])
                    if SGBESTF_list[-1] > SGBESTlowF_list[best_merge]:
                        temp_partical_arr[:, dim : 2 * dim] = SGBEST_rows[best_merge]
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
            n_niches_hist[t - 1] = SGBEST.shape[0]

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

        # PSO velocity & position updates (constant w = 0.9)
        guide = slbest if t < l_ratio * m_iter else sgbest
        for i in range(solution_no):
            V[i, :] = (
                w * V[i, :]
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

    # Plotting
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

    for idx_n in range(n_niches):
        s2b, rb, _, Zb[idx_n], Cb[idx_n], _, Llb[idx_n], LPb[idx_n] = fit_ao(SGBEST[idx_n, :], Ir, x, y)
        x_plot = x.copy()
        y_plot = y.copy()
        x_plot[0] = SGBEST[idx_n, fj]
        y_plot[0] = SGBEST[idx_n, fj + 1]
        coords = np.column_stack([x_plot, y_plot])

        plt.figure(idx_n + 2)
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
    return SGBEST, SGBESTF, curve, Zb, Cb, Llb, LPb