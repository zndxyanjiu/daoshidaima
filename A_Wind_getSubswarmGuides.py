import math
import numpy as np


def cal_dif(K, pop, i):
    """
    Compute topological and substation-position dissimilarity vector from particle `i`
    to all particles in `pop`. `K` is a list of (FJ+1)x(FJ+1) adjacency matrices.
    """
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
            with np.errstate(divide="ignore", invalid="ignore"):
                dif_matrix[j] = (dif1[j] - np.min(dif1)) / (np.max(dif1) - np.min(dif1)) + (
                    dp[j] - np.min(dp)
                ) / (np.max(dp) - np.min(dp))
    return dif_matrix


def a_wind_get_subswarm_guides(particles, fitness, K):
    """
    Group wind-farm cable-layout particles into niching subswarms and return
    per-particle guides, subswarm best positions, and subswarm best fitness values.
    """
    particles = np.asarray(particles, dtype=float)
    fitness = np.asarray(fitness, dtype=float).ravel()
    eps = np.finfo(float).eps
    N, dim = particles.shape

    # 1. Normalized fitness and diversity
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized_fitness = (fitness - np.min(fitness)) / (np.max(fitness) - np.min(fitness))

    dist_matrix = np.zeros((N, N), dtype=float)
    for i in range(N):
        dist_matrix[i, :] = cal_dif(K, particles, i)

    diversity = np.mean(dist_matrix, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized_diversity = (diversity - np.min(diversity)) / (
            np.max(diversity) - np.min(diversity)
        )

    # 2. Niche metric
    niche_metric = (1.0 - normalized_fitness) * normalized_diversity
    sorted_indices = np.argsort(-niche_metric, kind="stable")

    # 3. Initial seeds
    num_seeds = max(2, math.ceil(N * 0.1))
    seeds = sorted_indices[:num_seeds]

    # 4. Initialize subswarms
    subswarms = [[int(s)] for s in seeds]

    # 5. Assign remaining particles by attraction
    remaining = np.setdiff1d(np.arange(N, dtype=int), seeds)
    for current_particle in remaining:
        attraction = np.array(
            [
                niche_metric[s] / (dist_matrix[current_particle, s] + eps)
                for s in seeds
            ],
            dtype=float,
        )
        best_seed_idx = int(np.nanargmax(attraction)) if not np.all(np.isnan(attraction)) else 0
        subswarms[best_seed_idx].append(int(current_particle))

    # 6. Merge small subswarms
    min_swarm_size = math.ceil(N * 0.05)
    valid_swarms = [sw for sw in subswarms if len(sw) >= min_swarm_size]
    small_swarms = [sw for sw in subswarms if len(sw) < min_swarm_size]

    for current_small in small_swarms:
        if not valid_swarms:
            valid_swarms.append(list(current_small))
        else:
            min_dist = np.inf
            best_match = 0
            for j, v_swarm in enumerate(valid_swarms):
                sub_d = dist_matrix[np.ix_(current_small, v_swarm)]
                dist = float(np.nanmin(sub_d)) if not np.all(np.isnan(sub_d)) else np.inf
                if dist < min_dist:
                    min_dist = dist
                    best_match = j
            valid_swarms[best_match].extend(current_small)

    # 7. Determine subswarm guides
    num_groups = len(valid_swarms)
    subswarm_best_positions = np.zeros((num_groups, dim), dtype=float)
    subswarm_best_fitness = np.full(num_groups, np.inf, dtype=float)
    guides = np.zeros((N, dim), dtype=float)

    for i, swarm in enumerate(valid_swarms):
        swarm_arr = np.array(swarm, dtype=int)
        swarm_fitness = fitness[swarm_arr]
        best_idx = int(np.argmin(swarm_fitness))
        best_particle_idx = int(swarm_arr[best_idx])

        subswarm_best_positions[i, :] = particles[best_particle_idx, :]
        subswarm_best_fitness[i] = float(swarm_fitness[best_idx])
        guides[swarm_arr, :] = particles[best_particle_idx, :]

    # Ensure all particles have a guide
    unassigned = np.flatnonzero(np.all(guides == 0.0, axis=1))
    for u_idx in unassigned:
        row = dist_matrix[u_idx, :]
        closest = int(np.nanargmin(row)) if not np.all(np.isnan(row)) else 0
        guides[u_idx, :] = guides[closest, :]

    return guides, subswarm_best_positions, subswarm_best_fitness