import math
import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


def enhanced_dynamic_mbest(pbest, fitness, iteration, max_iter, pop):
    """Compute dynamically weighted mean best position (mbest)."""
    eps = np.finfo(float).eps
    distances = cdist(pbest, pbest)
    diversity = np.sum(distances, axis=1)
    diversity_weights = diversity / (np.max(diversity) + eps)

    normalized_fitness = fitness - np.min(fitness)
    fitness_weights = 1.0 / (1.0 + normalized_fitness)

    k_clusters = min(3, pop.shape[0])
    centers, _ = kmeans2(pop, k_clusters, minit="points")
    density = 1.0 / (1.0 + cdist(pbest, centers))
    density_weights = np.sum(density, axis=1)
    density_weights = density_weights / (np.max(density_weights) + eps)

    alpha = 0.3 + 0.5 * (iteration / max_iter)
    beta = 0.2 + 0.3 * (iteration / max_iter)
    weights = alpha * fitness_weights + beta * diversity_weights + (1.0 - alpha - beta) * density_weights
    weights = weights / np.sum(weights)

    mbest = np.sum(pbest * weights[:, None], axis=0)
    return mbest, weights


def enhanced_update_elite_pool(elite_pool, elite_fitness, new_pos, new_fit, span, fobj):
    """Update elite pool balancing fitness quality and normalized spatial diversity."""
    eps = np.finfo(float).eps
    worst_idx = int(np.argmax(elite_fitness))
    worst_fit = float(elite_fitness[worst_idx])

    if new_fit < worst_fit:
        norm_dist = cdist((new_pos / span).reshape(1, -1), elite_pool / span).ravel()
        min_dist = float(np.min(norm_dist))
        diversity_threshold = 0.05 + 0.1 * (1.0 - new_fit / (worst_fit + eps))

        if min_dist > diversity_threshold or np.all(np.isinf(elite_fitness)):
            elite_pool[worst_idx, :] = new_pos
            elite_fitness[worst_idx] = new_fit
        else:
            closest_idx = int(np.argmin(norm_dist))
            if new_fit < elite_fitness[closest_idx]:
                elite_pool[closest_idx, :] = new_pos
                elite_fitness[closest_idx] = new_fit

    return elite_pool, elite_fitness


def enhanced_hybrid_optimize(elite_pool, elite_fitness, fobj, lb, ub, progress):
    """Apply bounded local search (L-BFGS-B with Nelder-Mead fallback) to elite solutions."""
    bounds = list(zip(lb, ub))
    rank_idx = np.argsort(elite_fitness, kind="stable")
    n_elites = elite_pool.shape[0]

    for i in range(n_elites):
        rank = int(np.flatnonzero(rank_idx == i)[0]) + 1
        max_eval = max(50, min(200, int(round(50 + 100 * (1.0 - rank / n_elites)))))
        try:
            res = minimize(
                fobj,
                elite_pool[i, :],
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxfun": max_eval, "ftol": 1e-10 * (1.0 + progress)},
            )
            elite_pool[i, :] = np.clip(res.x, lb, ub)
        except Exception:
            res = minimize(
                fobj,
                elite_pool[i, :],
                method="Nelder-Mead",
                options={"maxfev": max_eval, "xatol": 1e-8 * (1.0 + progress)},
            )
            elite_pool[i, :] = np.clip(res.x, lb, ub)

    elite_fitness = np.array([fobj(elite_pool[i, :]) for i in range(n_elites)], dtype=float)
    return elite_pool, elite_fitness


def peak_validation_and_supplement(elite_pool, elite_fitness, fobj, lb, ub, pop_size):
    """Explore sparse regions around elite clusters and inject global random candidates."""
    dim = lb.size
    span = ub - lb

    valid_elite = elite_pool[np.isfinite(elite_fitness), :]
    if valid_elite.shape[0] > 3:
        k_clusters = min(5, valid_elite.shape[0])
        centers, _ = kmeans2(valid_elite, k_clusters, minit="points")
        density = np.min(cdist(centers, valid_elite), axis=1)
        sparse_idx = np.argsort(-density)[: min(2, k_clusters)]

        for s_idx in sparse_idx:
            new_candidates = centers[s_idx, :] + 0.1 * span * np.random.randn(5, dim)
            new_candidates = np.clip(new_candidates, lb, ub)
            new_fitness = np.array([fobj(new_candidates[j, :]) for j in range(5)], dtype=float)
            for j in range(5):
                elite_pool, elite_fitness = enhanced_update_elite_pool(
                    elite_pool, elite_fitness, new_candidates[j, :], new_fitness[j], span, fobj
                )

    if np.random.rand() < 0.3:
        new_pos = lb + np.random.rand(dim) * span
        new_fit = float(fobj(new_pos))
        elite_pool, elite_fitness = enhanced_update_elite_pool(
            elite_pool, elite_fitness, new_pos, new_fit, span, fobj
        )

    return elite_pool, elite_fitness


def final_refinement(elite_pool, elite_fitness, fobj, lb, ub):
    """Perform final local refinement on all finite elite solutions."""
    bounds = list(zip(lb, ub))
    refined_pool = []
    refined_fitness = []

    for i in range(elite_pool.shape[0]):
        if np.isfinite(elite_fitness[i]):
            try:
                res = minimize(
                    fobj,
                    elite_pool[i, :],
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxfun": 200, "ftol": 1e-12},
                )
                opt_x = np.clip(res.x, lb, ub)
            except Exception:
                res = minimize(
                    fobj,
                    elite_pool[i, :],
                    method="Nelder-Mead",
                    options={"maxfev": 200, "xatol": 1e-10},
                )
                opt_x = np.clip(res.x, lb, ub)
            refined_pool.append(opt_x)
            refined_fitness.append(float(fobj(opt_x)))

    if refined_pool:
        return np.vstack(refined_pool), np.array(refined_fitness, dtype=float)
    return np.empty((0, lb.size), dtype=float), np.empty(0, dtype=float)


def remove_duplicate_solutions(solutions, fitness, span):
    """Deduplicate solutions within normalized Euclidean distance < 0.05, keeping best per cluster."""
    if solutions.size == 0:
        return np.empty((0, span.size), dtype=float), np.empty(0, dtype=float)

    norm_solutions = solutions / span
    dist_matrix = cdist(norm_solutions, norm_solutions)
    threshold = 0.05
    n = solutions.shape[0]
    to_keep = np.ones(n, dtype=bool)

    for i in range(n):
        if to_keep[i]:
            duplicates = np.flatnonzero(dist_matrix[i, :] < threshold)
            duplicates = duplicates[duplicates != i]
            to_keep[duplicates] = False
            if duplicates.size > 0:
                group = np.concatenate([[i], duplicates])
                best_idx = int(np.argmin(fitness[group]))
                if best_idx > 0:
                    to_keep[i] = False
                    to_keep[duplicates[best_idx - 1]] = True

    return solutions[to_keep, :], fitness[to_keep]


def update_elite_pool(pop, fitness, elite_pool, elite_fitness, elite_size, lb, ub):
    """Merge current population and elite pool, selecting up to `elite_size` well-separated elites."""
    candidate_pool = np.vstack([elite_pool, pop])
    candidate_fitness = np.concatenate([elite_fitness, fitness])

    sort_idx = np.argsort(candidate_fitness, kind="stable")
    sorted_pool = candidate_pool[sort_idx, :]
    sorted_fit = candidate_fitness[sort_idx]

    new_elite_pool = [sorted_pool[0, :]]
    new_elite_fitness = [float(sorted_fit[0])]
    min_sep = 0.1 * float(np.linalg.norm(ub - lb))

    for i in range(1, sorted_fit.size):
        if len(new_elite_pool) >= elite_size:
            break
        is_dominated = any(
            np.linalg.norm(sorted_pool[i, :] - existing) < min_sep
            for existing in new_elite_pool
        )
        if not is_dominated:
            new_elite_pool.append(sorted_pool[i, :])
            new_elite_fitness.append(float(sorted_fit[i]))

    return np.vstack(new_elite_pool), np.array(new_elite_fitness, dtype=float)


def enhanced_qpso(fobj, lb, ub, options):
    """Enhanced Quantum-behaved PSO (AMQPSO) for multimodal optimization."""
    eps = np.finfo(float).eps
    lb = np.asarray(lb, dtype=float).ravel()
    ub = np.asarray(ub, dtype=float).ravel()
    dim = lb.size
    pop_size = int(options["pop_size"])
    max_iter = int(options["max_iter"])

    elite_size = min(20, pop_size // 2)
    elite_pool = lb + np.random.rand(elite_size, dim) * (ub - lb)
    elite_fitness = np.full(elite_size, np.inf, dtype=float)
    last_improvement = 0

    pop = lb + np.random.rand(pop_size, dim) * (ub - lb)
    fitness = np.array([fobj(pop[i, :]) for i in range(pop_size)], dtype=float)

    pbest = pop.copy()
    pbest_fitness = fitness.copy()
    gidx = int(np.argmin(fitness))
    gbest_fitness = float(fitness[gidx])
    gbest = pop[gidx, :].copy()

    for iteration in range(1, max_iter + 1):
        beta = 0.6 * (1.0 - iteration / max_iter) + 0.1
        mbest, _ = enhanced_dynamic_mbest(pbest, pbest_fitness, iteration, max_iter, pop)

        for i in range(pop_size):
            phi = np.random.rand(dim)
            p = phi * pbest[i, :] + (1.0 - phi) * gbest
            u = np.random.rand(dim)
            step = beta * np.abs(mbest - pop[i, :]) * np.log(1.0 / (u + eps))
            new_pos = p + step if np.random.rand() < 0.5 else p - step
            new_pos = np.clip(new_pos, lb, ub)

            new_fit = float(fobj(new_pos))
            if new_fit < pbest_fitness[i]:
                pop[i, :] = new_pos
                fitness[i] = new_fit
                pbest[i, :] = new_pos
                pbest_fitness[i] = new_fit
                if new_fit < gbest_fitness:
                    gbest = new_pos.copy()
                    gbest_fitness = new_fit

        prev_best = float(np.min(elite_fitness))
        elite_pool, elite_fitness = update_elite_pool(
            pop, fitness, elite_pool, elite_fitness, elite_size, lb, ub
        )

        current_best = float(np.min(elite_fitness))
        if current_best < prev_best:
            last_improvement = iteration
            elite_size = min(pop_size, elite_size + math.ceil(pop_size * 0.05))
        elif (iteration - last_improvement) > max_iter * 0.1:
            elite_size = max(5, elite_size - math.ceil(pop_size * 0.03))
            last_improvement = iteration

        if iteration % 20 == 0 and iteration > 0.5 * max_iter:
            elite_pool, elite_fitness = enhanced_hybrid_optimize(
                elite_pool, elite_fitness, fobj, lb, ub, iteration / max_iter
            )

        if iteration % 100 == 0:
            elite_pool, elite_fitness = peak_validation_and_supplement(
                elite_pool, elite_fitness, fobj, lb, ub, pop_size
            )

    elite_pool, elite_fitness = final_refinement(elite_pool, elite_fitness, fobj, lb, ub)
    solutions, fitness_values = remove_duplicate_solutions(elite_pool, elite_fitness, ub - lb)

    stats = {}
    if fitness_values.size > 0:
        stats["best_fitness"] = float(np.min(fitness_values))
        stats["worst_fitness"] = float(np.max(fitness_values))
        stats["mean_fitness"] = float(np.mean(fitness_values))
        stats["rms_fitness"] = float(np.sqrt(np.mean(fitness_values ** 2)))
        stats["num_solutions"] = int(solutions.shape[0])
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
            [[np.nan, np.nan, np.nan, np.nan, 0]],
            columns=["Best", "Worst", "Mean", "RMS", "Count"],
        )

    return solutions, fitness_values, stats