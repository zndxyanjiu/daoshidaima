import math
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def filter_solutions(solutions, fitness, options):
    """Filter solutions sorted by ascending fitness so retained solutions are > options['min_distance'] apart."""
    solutions = np.asarray(solutions, dtype=float)
    fitness = np.asarray(fitness, dtype=float).ravel()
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


def get_species_seeds(pop, fitness, radius):
    """Extract greedy distance-based species seeds within `radius`."""
    remaining_pop = np.asarray(pop, dtype=float).copy()
    remaining_fit = np.asarray(fitness, dtype=float).ravel().copy()
    seeds = []

    while remaining_pop.shape[0] > 0:
        best_idx = int(np.argmin(remaining_fit))
        seed = remaining_pop[best_idx, :].copy()
        seeds.append(seed)

        dists = cdist(seed.reshape(1, -1), remaining_pop).ravel()
        keep = dists >= radius
        remaining_pop = remaining_pop[keep, :]
        remaining_fit = remaining_fit[keep]

    return np.vstack(seeds) if seeds else np.empty((0, pop.shape[1]), dtype=float)


def compute_stats(fitness):
    """Compute summary statistics and output DataFrame."""
    fitness = np.asarray(fitness, dtype=float).ravel()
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


def niche_size_method(distances):
    """Density-based niche size estimator using Gaussian kernel density drop-off."""
    distances = np.asarray(distances, dtype=float).ravel()
    if distances.size <= 1:
        return 1
    sigma = float(np.median(distances))
    if sigma == 0.0:
        return 1
    densities = np.exp(-(distances ** 2) / (2.0 * sigma ** 2))
    sorted_densities = np.sort(densities)[::-1]
    diff_dens = np.diff(sorted_densities)
    k = int(np.argmax(np.abs(diff_dens))) + 1
    return max(1, min(k, len(distances) // 3))


def elbow_method(distances):
    """Curvature-based elbow method for niche size selection."""
    eps = np.finfo(float).eps
    distances = np.maximum(np.asarray(distances, dtype=float).ravel(), eps)
    sorted_dist = np.sort(distances)
    cumulative = np.cumsum(sorted_dist) / np.sum(sorted_dist)
    if cumulative.size < 3:
        return max(1, cumulative.size)
    diff2 = np.diff(cumulative, n=2)
    k = int(np.argmax(diff2)) + 1
    return min(max(k + 1, 3), math.ceil(len(distances) / 3.0))


def adaptive_niche_size(attraction, t, max_gen):
    """Dynamically adapt niche size `k` based on iteration progress and attraction spread."""
    attraction = np.asarray(attraction, dtype=float).ravel()
    n_rem = attraction.size
    base_size = max(2, int(round(n_rem * (0.3 - 0.2 * t / max_gen))))
    sigma = float(np.std(attraction, ddof=1)) if n_rem > 1 else 0.0
    adj_factor = 1.0 + math.tanh(2.0 * (sigma - 0.5))
    k = int(round(base_size * adj_factor))
    return min(max(k, 3), n_rem // 2)


def plot1(func, lb, ub, options):
    """
    Adaptive-niche-size Species PSO optimizer (plot1.m).
    `func` is expected to evaluate an (N, dim) array and return an array of length N.
    """
    lb = np.asarray(lb, dtype=float).ravel()
    ub = np.asarray(ub, dtype=float).ravel()
    dim = lb.size
    pop_size = int(options["pop_size"])
    max_iter = int(options["max_iter"])
    radius = float(options["species_radius"])
    c1 = float(options["c1"])
    c2 = float(options["c2"])
    l_thresh = 0.0

    # Initialization
    pop = lb + np.random.rand(pop_size, dim) * (ub - lb)
    vel = np.zeros((pop_size, dim), dtype=float)
    fitness = np.atleast_1d(func(pop)).astype(float).ravel()
    pbest = pop.copy()
    pbest_fit = fitness.copy()

    # Main loop
    for iteration in range(1, max_iter + 1):
        w = 0.9 - 0.5 * ((iteration / max_iter) ** 2)

        # Species formation
        seeds_idx = []
        remaining_pop = np.arange(pop_size, dtype=int)
        remaining_fit = pbest_fit.copy()

        dists = cdist(pbest, pbest)
        attract = np.zeros((pop_size, pop_size), dtype=float)
        for i in range(pop_size):
            attract[i, :] = dists[i, :] * pbest_fit

        while remaining_pop.size > 0:
            best_idx = int(np.argmin(remaining_fit))
            seed = int(remaining_pop[best_idx])
            seeds_idx.append(seed)

            remain_attraction = attract[remaining_pop, seed]
            k = adaptive_niche_size(remain_attraction, iteration, max_iter)
            k = int(round(k))

            if k > 0:
                members = np.argsort(remain_attraction, kind="stable")[:k]
                remaining_pop = np.delete(remaining_pop, members)
                remaining_fit = np.delete(remaining_fit, members)
            else:
                remaining_pop = np.empty(0, dtype=int)
                remaining_fit = np.empty(0, dtype=float)

        seeds_arr = np.array(seeds_idx, dtype=int)

        # Update each particle
        for i in range(pop_size):
            if seeds_arr.size > 0:
                if iteration >= l_thresh * max_iter:
                    attraction = attract[i, seeds_arr]
                    nearest_seed = int(np.argmin(attraction))
                    guide = pbest[seeds_arr[nearest_seed], :]
                else:
                    best_id = int(np.argmin(attract[:, i]))
                    guide = pbest[best_id, :]
            else:
                guide = pbest[i, :]

            r1 = np.random.rand(dim)
            r2 = np.random.rand(dim)
            vel[i, :] = (
                w * vel[i, :]
                + c1 * r1 * (pbest[i, :] - pop[i, :])
                + c2 * r2 * (guide - pop[i, :])
            )
            pop[i, :] = np.clip(pop[i, :] + vel[i, :], lb, ub)

            current_fit = float(np.atleast_1d(func(pop[i : i + 1, :])).ravel()[0])
            if current_fit < pbest_fit[i]:
                pbest[i, :] = pop[i, :]
                pbest_fit[i] = current_fit

    # Final species extraction
    solutions = get_species_seeds(pbest, pbest_fit, radius)
    final_fitness = np.atleast_1d(func(solutions)).astype(float).ravel() if solutions.size > 0 else np.empty(0, dtype=float)

    # Filter and return results
    solutions, final_fitness = filter_solutions(solutions, final_fitness, options)
    stats = compute_stats(final_fitness)
    return solutions, final_fitness, stats