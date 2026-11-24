import math
import numpy as np
from scipy.spatial.distance import cdist


def get_subswarm_guides(particles, fitness):
    """
    Partition particles into niching subswarms and return per-particle social guides,
    subswarm best positions, and subswarm best fitness values (minimization).
    """
    particles = np.asarray(particles, dtype=float)
    fitness = np.asarray(fitness, dtype=float).ravel()
    N, dim = particles.shape

    # 1. Normalized fitness and diversity
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized_fitness = (fitness - np.min(fitness)) / (np.max(fitness) - np.min(fitness))

    dist_matrix = cdist(particles, particles)
    diversity = np.mean(dist_matrix, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        normalized_diversity = (diversity - np.min(diversity)) / (
            np.max(diversity) - np.min(diversity)
        )

    # 2. Niche metric (ascending sort)
    niche_metric = 0.3 * normalized_fitness + 0.7 * normalized_diversity
    sorted_indices = np.argsort(niche_metric, kind="stable")

    # 3. Initial seeds
    num_seeds = max(2, math.ceil(N * 0.1))
    seeds = sorted_indices[:num_seeds]

    # 4. Initialize subswarms
    subswarms = [[int(s)] for s in seeds]

    # 5. Assign remaining particles
    remaining = np.setdiff1d(np.arange(N, dtype=int), seeds)
    for current_particle in remaining:
        attraction = np.array([niche_metric[s] for s in seeds], dtype=float)
        best_seed_idx = int(np.nanargmax(attraction)) if not np.all(np.isnan(attraction)) else 0
        subswarms[best_seed_idx].append(int(current_particle))

    # 6. Merge small subswarms (< 5% of N) into nearest valid subswarm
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
                dist = float(np.min(dist_matrix[np.ix_(current_small, v_swarm)]))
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
        closest = int(np.argmin(dist_matrix[u_idx, :]))
        guides[u_idx, :] = guides[closest, :]

    return guides, subswarm_best_positions, subswarm_best_fitness