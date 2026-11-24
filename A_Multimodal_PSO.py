import numpy as np
import pandas as pd


def compute_stats(fitness):
    """Compute summary statistics and output DataFrame for multimodal solutions."""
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


def a_multimodal_pso(func, lb, ub, options):
    """
    Multimodal PSO optimizer.
    Assumes `get_subswarm_guides(pop, fitness)` is imported/defined in scope.
    `options` is a dict with keys: 'pop_size', 'max_iter', 'w', 'c1', 'c2'.
    """
    lb = np.asarray(lb, dtype=float).ravel()
    ub = np.asarray(ub, dtype=float).ravel()
    dim = lb.size
    pop_size = int(options["pop_size"])
    max_iter = int(options["max_iter"])
    w = float(options["w"])
    c1 = float(options["c1"])
    c2 = float(options["c2"])

    # Population initialization
    pop = lb + np.random.rand(pop_size, dim) * (ub - lb)
    vel = np.zeros((pop_size, dim), dtype=float)
    fitness = np.array([func(pop[i, :]) for i in range(pop_size)], dtype=float)
    pbest = pop.copy()
    pbest_fitness = fitness.copy()
    idx = int(np.argmin(fitness))
    gbest_fitness = float(fitness[idx])
    gbest = pop[idx, :].copy()

    # Main optimization loop
    for _ in range(max_iter):
        guides, sub_best_pos, sub_best_fit = get_subswarm_guides(pop, fitness)

        for i in range(pop_size):
            fx = guides[i, :]  # Preserved from MATLAB (unused in velocity update; see Notes)

            r1 = np.random.rand(dim)
            r2 = np.random.rand(dim)
            vel[i, :] = (
                w * vel[i, :]
                + c1 * r1 * (pbest[i, :] - pop[i, :])
                + c2 * r2 * (gbest - pop[i, :])
            )

            pop[i, :] = np.clip(pop[i, :] + vel[i, :], lb, ub)
            new_fitness = float(func(pop[i, :]))

            if new_fitness < pbest_fitness[i]:
                pbest[i, :] = pop[i, :]
                pbest_fitness[i] = new_fitness
            if new_fitness < gbest_fitness:
                gbest = pop[i, :].copy()
                gbest_fitness = new_fitness

    guides, sub_best_pos, sub_best_fit = get_subswarm_guides(pop, fitness)

    solutions = sub_best_pos
    final_fitness = sub_best_fit
    stats = compute_stats(final_fitness)
    return solutions, final_fitness, stats