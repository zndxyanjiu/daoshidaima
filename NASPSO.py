import time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def _filter_solutions(solutions, fitness, options):
    """Filter sorted solutions so all retained solutions are separated by > options['min_distance']."""
    if solutions.size == 0:
        return np.empty((0, solutions.shape[1] if solutions.ndim == 2 else 0), dtype=float), np.empty(0, dtype=float)

    idx = np.argsort(fitness, kind="stable")
    sorted_sols = solutions[idx, :]
    sorted_fit = fitness[idx]

    unique_sols = [sorted_sols[0, :]]
    unique_fits = [float(sorted_fit[0])]
    min_dist = float(options["min_distance"])

    for i in range(1, sorted_sols.shape[0]):
        dists = cdist(sorted_sols[i : i + 1, :], np.vstack(unique_sols)).ravel()
        if np.all(dists > min_dist):
            unique_sols.append(sorted_sols[i, :])
            unique_fits.append(float(sorted_fit[i]))

    return np.vstack(unique_sols), np.array(unique_fits, dtype=float)


def _compute_naspso_stats(fitness):
    stats = {}
    if fitness.size > 0:
        stats["best_fitness"] = float(np.min(fitness))
        stats["worst_fitness"] = float(np.max(fitness))
        stats["mean_fitness"] = float(np.mean(fitness))
        stats["rms_fitness"] = float(np.sqrt(np.mean(fitness ** 2)))
        stats["num_solutions"] = int(fitness.size)
        stats["output_table"] = pd.DataFrame(
            [
                [
                    stats["best_fitness"],
                    stats["worst_fitness"],
                    stats["mean_fitness"],
                    stats["rms_fitness"],
                    stats["num_solutions"],
                ]
            ],
            columns=["Best", "Worst", "Mean", "RMS", "Count"],
        )
    else:
        stats["output_table"] = pd.DataFrame(
            [[np.nan, np.nan, np.nan, np.nan, np.nan]],
            columns=["Best", "Worst", "Mean", "RMS", "Count"],
        )
    return stats


def naspso(func, lb, ub, options):
    """
    NASPSO - Niche Attraction-based Species PSO algorithm.
    Note: `func(pos)` expects a 2D array of shape (n, dim) and returns a 1D array of shape (n,).
    """
    t0 = time.perf_counter()
    lb = np.asarray(lb, dtype=float).ravel()
    ub = np.asarray(ub, dtype=float).ravel()
    dim = lb.size

    n = int(options["pop_size"])
    max_iter = int(options["max_iter"])
    w = float(options["w"])
    c1 = float(options["c1"])
    c2 = float(options["c2"])
    npeaks = 5

    span = ub - lb
    pos = np.random.rand(n, dim) * span + lb
    vel = np.zeros((n, dim), dtype=float)
    pbest_pos = pos.copy()
    pbest_val = np.asarray(func(pos), dtype=float).ravel()
    gbest_idx = int(np.argmin(pbest_val))
    gbest_val = float(pbest_val[gbest_idx])
    gbest_pos = pbest_pos[gbest_idx, :].copy()

    for _ in range(max_iter):
        fit = np.asarray(func(pos), dtype=float).ravel()

        better = fit < pbest_val
        pbest_pos[better, :] = pos[better, :]
        pbest_val[better] = fit[better]

        dist_matrix = cdist(pos, pos)
        max_dist = float(np.max(dist_matrix))
        norm_fit = (pbest_val - np.min(pbest_val)) / (np.max(pbest_val) - np.min(pbest_val) + 1e-10)

        niche_members = []
        k_members = min(npeaks - 1, n - 1)
        for i in range(n):
            attraction = np.zeros(n, dtype=float)
            for j in range(n):
                if i == j:
                    continue
                norm_dist = dist_matrix[i, j] / (max_dist + 1e-10)
                attraction[j] = norm_dist * norm_fit[j]
            sorted_idx = np.argsort(attraction, kind="stable")
            niche_members.append(sorted_idx[:k_members])

        for i in range(n):
            niche = niche_members[i]
            if niche.size == 0:
                social_best = gbest_pos
            else:
                best_idx = int(np.argmin(pbest_val[niche]))
                social_best = pbest_pos[niche[best_idx], :]

            vel[i, :] = (
                w * vel[i, :]
                + c1 * np.random.rand(dim) * (pbest_pos[i, :] - pos[i, :])
                + c2 * np.random.rand(dim) * (social_best - pos[i, :])
            )
            pos[i, :] = np.clip(pos[i, :] + vel[i, :], lb, ub)

        idx = int(np.argmin(fit))
        if fit[idx] < gbest_val:
            gbest_val = float(fit[idx])
            gbest_pos = pos[idx, :].copy()

    solutions, final_fitness = _filter_solutions(pbest_pos, pbest_val, options)
    stats = _compute_naspso_stats(final_fitness)
    stats["runtime"] = time.perf_counter() - t0
    return solutions, final_fitness, stats