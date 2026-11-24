import math
import numpy as np


def run_niching_phase(
    t,
    l_ratio,
    m_iter,
    solution_no,
    sizepop,
    fj,
    pop,
    slbest1,
    sgbest,
    gbest,
    fitnessgbest,
    V,
    sgbestf,
    fitness,
    K_list,
    Ir,
    x,
    y,
):
    """
    Two-level hierarchical niching stage (first by cable topology, then by substation distance)
    converted from `niching.m`. Assumes `fit_ao` and `_build_adj_weighted` are in scope.
    """
    dim = 2 * fj + 2
    SGBEST = np.empty((0, dim), dtype=float)
    SGBESTK = []
    SGBESTF = np.empty(0, dtype=float)
    n_niches = 0

    if t <= l_ratio * m_iter:
        # 1. Cable topology difference -> slbest1
        for i in range(solution_no):
            fit_vec = np.zeros(sizepop, dtype=float)
            dif = np.zeros(sizepop, dtype=float)
            dif1 = np.zeros(sizepop, dtype=float)

            for j in range(sizepop):
                if j == i:
                    dif[j] = 0.0
                else:
                    ki, kj = K_list[i], K_list[j]
                    for p in range(fj + 1):
                        for q in range(p, fj + 1):
                            if (ki[p, q] * kj[p, q] == 0) and (ki[p, q] + kj[p, q] > 0):
                                dif1[j] += 1.0
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dif[j] = (dif1[j] - np.min(dif1)) / (np.max(dif1) - np.min(dif1))
                fit_vec[j] = dif[j] * fitness[j]

            ind = np.argsort(fit_vec, kind="stable")
            if fitness[ind[1]] < fitness[i]:
                slbest1[i, :] = pop[ind[1], :]
            else:
                slbest1[i, :] = pop[i, :]

        sgbestf = fitness.copy()
        sgbest = slbest1.copy()
        partical = np.column_stack([pop, slbest1, sgbest, gbest, fitnessgbest, V, sgbestf])

        # 2. Group by cable topology, refine by substation distance, and merge niches
        count2 = 0
        partical0 = []
        SGBEST_rows = []
        SGBESTK = []
        SGBESTF_list = []
        SGBESTlowF_list = []

        while partical.shape[0] > 0:
            ind = np.argsort(fitness, kind="stable")
            best0 = int(ind[0])

            temp_partical = [partical[best0, :].copy()]
            temp_fit1 = [float(fitness[best0])]
            temp_k = [K_list[best0].copy()]

            partical = np.delete(partical, best0, axis=0)
            fitness = np.delete(fitness, best0)
            del K_list[best0]

            idx_tp = 0
            while idx_tp < len(temp_partical):
                target_sl = temp_partical[idx_tp][:dim]
                if partical.shape[0] > 0:
                    matches = np.flatnonzero(
                        np.all(partical[:, dim : 2 * dim] == target_sl, axis=1)
                    )
                    if matches.size > 0:
                        for m in matches:
                            temp_partical.append(partical[m, :].copy())
                            temp_fit1.append(float(fitness[m]))
                            temp_k.append(K_list[int(m)].copy())
                        partical = np.delete(partical, matches, axis=0)
                        fitness = np.delete(fitness, matches)
                        for m in sorted(matches, reverse=True):
                            del K_list[int(m)]
                idx_tp += 1

            temp_partical_arr = np.vstack(temp_partical)
            temp_fit1_arr = np.array(temp_fit1, dtype=float)

            # Second dimension difference (substation coordinates) within topology cluster
            cluster_n = temp_partical_arr.shape[0]
            for i in range(cluster_n):
                fit_sub = np.zeros(cluster_n, dtype=float)
                dif_sub = np.zeros(cluster_n, dtype=float)
                dp_sub = np.zeros(cluster_n, dtype=float)
                for j in range(cluster_n):
                    if j == i:
                        dif_sub[j] = 0.0
                    else:
                        dp_sub[j] = math.hypot(
                            temp_partical_arr[i, fj] - temp_partical_arr[j, fj],
                            temp_partical_arr[i, fj + 1] - temp_partical_arr[j, fj + 1],
                        )
                        with np.errstate(divide="ignore", invalid="ignore"):
                            dif_sub[j] = (dp_sub[j] - np.min(dp_sub)) / (
                                np.max(dp_sub) - np.min(dp_sub)
                            )
                    fit_sub[j] = dif_sub[j] * temp_fit1_arr[j]

                ind_sub = np.argsort(fit_sub, kind="stable")
                if cluster_n > 1 and temp_fit1_arr[ind_sub[1]] < temp_fit1_arr[i]:
                    temp_partical_arr[i, dim : 2 * dim] = temp_partical_arr[ind_sub[1], :dim]

            # Sub-niche splitting (fixes MATLAB `tempPartical2` typo -> `tempPartical`)
            temp_partical0_all = []
            while temp_partical_arr.shape[0] > 0:
                count2 += 1
                ind_s = np.argsort(temp_fit1_arr, kind="stable")
                s0 = int(ind_s[0])

                SGBEST_rows.append(temp_partical_arr[s0, :dim].copy())
                SGBESTK.append(temp_k[s0].copy())
                SGBESTF_list.append(float(temp_fit1_arr[s0]))

                sub_tp = [temp_partical_arr[s0, :].copy()]
                sub_tf = [float(temp_fit1_arr[s0])]

                temp_partical_arr = np.delete(temp_partical_arr, s0, axis=0)
                temp_fit1_arr = np.delete(temp_fit1_arr, s0)
                del temp_k[s0]

                idx_sub = 0
                while idx_sub < len(sub_tp):
                    target_sub = sub_tp[idx_sub][:dim]
                    if temp_partical_arr.shape[0] > 0:
                        m_sub = np.flatnonzero(
                            np.all(temp_partical_arr[:, dim : 2 * dim] == target_sub, axis=1)
                        )
                        if m_sub.size > 0:
                            for m in m_sub:
                                sub_tp.append(temp_partical_arr[m, :].copy())
                                sub_tf.append(float(temp_fit1_arr[m]))
                            temp_partical_arr = np.delete(temp_partical_arr, m_sub, axis=0)
                            temp_fit1_arr = np.delete(temp_fit1_arr, m_sub)
                            for m in sorted(m_sub, reverse=True):
                                del temp_k[int(m)]
                    idx_sub += 1

                sub_tp_arr = np.vstack(sub_tp)
                sub_tf_arr = np.array(sub_tf, dtype=float)
                ind_stf = np.argsort(sub_tf_arr, kind="stable")

                SGBESTlowF_list.append(float(sub_tf_arr[ind_stf[-1]]))
                SGBEST_rows[-1] = sub_tp_arr[ind_stf[0], :dim].copy()
                SGBESTF_list[-1] = float(np.min(sub_tf_arr))

                sub_tp_arr[:, 2 * dim : 3 * dim] = SGBEST_rows[-1]
                sub_tp_arr[:, 5 * dim + 1] = SGBESTF_list[-1]
                temp_partical0_all.append(sub_tp_arr)

            temp_partical0 = np.vstack(temp_partical0_all)

            # Niche merging strategy
            if count2 > 1:
                prev_n = count2 - 1
                dif_m = np.zeros(prev_n, dtype=float)
                dif1_m = np.zeros(prev_n, dtype=float)
                dp_m = np.zeros(prev_n, dtype=float)
                cur_k = SGBESTK[-1]
                cur_sb = SGBEST_rows[-1]

                for j in range(prev_n):
                    kj = SGBESTK[j]
                    for p in range(fj + 1):
                        for q in range(p, fj + 1):
                            if (cur_k[p, q] * kj[p, q] == 0) and (cur_k[p, q] + kj[p, q] > 0):
                                dif1_m[j] += 1.0
                    dp_m[j] = math.hypot(
                        cur_sb[fj] - SGBEST_rows[j][fj],
                        cur_sb[fj + 1] - SGBEST_rows[j][fj + 1],
                    )
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dif_m[j] = (
                            (dif1_m[j] - np.min(dif1_m)) / (np.max(dif1_m) - np.min(dif1_m))
                            + (dp_m[j] - np.min(dp_m)) / (np.max(dp_m) - np.min(dp_m))
                        ) / 2.0

                ind_m = np.argsort(dif_m, kind="stable")
                best_merge = int(ind_m[0])
                if SGBESTF_list[-1] > SGBESTlowF_list[best_merge]:
                    temp_partical0[:, 2 * dim : 3 * dim] = SGBEST_rows[best_merge]
                    temp_partical0[:, 5 * dim + 1] = SGBESTF_list[best_merge]
                    SGBEST_rows.pop()
                    SGBESTK.pop()
                    SGBESTF_list.pop()
                    SGBESTlowF_list.pop()
                    count2 -= 1

            partical0.append(temp_partical0)

        partical = np.vstack(partical0)
        SGBEST = np.vstack(SGBEST_rows) if SGBEST_rows else np.empty((0, dim), dtype=float)
        SGBESTF = np.array(SGBESTF_list, dtype=float)
        n_niches = SGBEST.shape[0]

        # Unpack and re-evaluate
        pop = partical[:, :dim].copy()
        slbest1 = partical[:, dim : 2 * dim].copy()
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

    return pop, slbest1, sgbest, gbest, fitnessgbest, V, sgbestf, fitness, K_list, SGBEST, SGBESTK, SGBESTF, n_niches