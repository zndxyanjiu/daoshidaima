import numpy as np
from scipy.spatial.distance import cdist


def niche_pso(obj_func, dim, lb, ub, max_iter, pop_size=None):
    """
    NichePSO multimodal optimizer using `get_subswarm_guides` and reflective boundaries.
    Assumes `get_subswarm_guides` is imported/defined in scope.
    """
    if pop_size is None:
        pop_size = min(100, 50 * dim)

    lb_arr = np.broadcast_to(np.asarray(lb, dtype=float), (dim,)).copy()
    ub_arr = np.broadcast_to(np.asarray(ub, dtype=float), (dim,)).copy()
    span = ub_arr - lb_arr

    w = 0.729
    c1 = 1.49445
    c2 = 1.49445

    particles = lb_arr + span * np.random.rand(pop_size, dim)
    velocities = np.zeros((pop_size, dim), dtype=float)

    fitness = np.array([float(obj_func(particles[i, :])) for i in range(pop_size)], dtype=float)
    personal_best_positions = particles.copy()
    personal_best_fitness = fitness.copy()
    global_best_idx = int(np.argmin(fitness))
    global_best_fitness = float(fitness[global_best_idx])
    global_best_position = particles[global_best_idx, :].copy()

    elites = []  # list of dicts: {'positions': np.ndarray, 'fitness': float}
    domain_norm = float(np.linalg.norm(span))
    merge_threshold = 0.1 * domain_norm

    for iteration in range(1, max_iter + 1):
        w *= 0.99

        _, subswarm_best_pos, subswarm_best_fit = get_subswarm_guides(particles, fitness)

        # Update elite archive
        for i in range(subswarm_best_pos.shape[0]):
            new_optimum = True
            for elite in elites:
                if np.linalg.norm(subswarm_best_pos[i, :] - elite["positions"]) < merge_threshold:
                    if subswarm_best_fit[i] < elite["fitness"]:
                        elite["positions"] = subswarm_best_pos[i, :].copy()
                        elite["fitness"] = float(subswarm_best_fit[i])
                    new_optimum = False
                    break
            if new_optimum:
                elites.append(
                    {
                        "positions": subswarm_best_pos[i, :].copy(),
                        "fitness": float(subswarm_best_fit[i]),
                    }
                )

        # Re-obtain guides as in MATLAB before velocity update
        guides, _, _ = get_subswarm_guides(particles, fitness)

        # Velocity update using three guidance strategies
        for i in range(pop_size):
            r = np.random.rand()
            if r < 0.5:
                social_component = guides[i, :] - particles[i, :]
            elif r < 0.8:
                social_component = global_best_position - particles[i, :]
            else:
                if elites:
                    elite_idx = np.random.randint(0, len(elites))
                    social_component = elites[elite_idx]["positions"] - particles[i, :]
                else:
                    social_component = global_best_position - particles[i, :]

            velocities[i, :] = (
                w * velocities[i, :]
                + c1 * np.random.rand(dim) * (personal_best_positions[i, :] - particles[i, :])
                + c2 * np.random.rand(dim) * social_component
            )

        # Velocity clamping
        max_velocity = 0.2 * span
        velocities = np.clip(velocities, -max_velocity, max_velocity)

        # Position update and reflective boundary handling
        particles = particles + velocities
        for d in range(dim):
            below = particles[:, d] < lb_arr[d]
            particles[below, d] = 2.0 * lb_arr[d] - particles[below, d]
            velocities[below, d] = -velocities[below, d]

            above = particles[:, d] > ub_arr[d]
            particles[above, d] = 2.0 * ub_arr[d] - particles[above, d]
            velocities[above, d] = -velocities[above, d]

        # Evaluate new positions
        for i in range(pop_size):
            fitness[i] = float(obj_func(particles[i, :]))
            if fitness[i] < personal_best_fitness[i]:
                personal_best_fitness[i] = fitness[i]
                personal_best_positions[i, :] = particles[i, :].copy()

        current_best_idx = int(np.argmin(fitness))
        current_best_fitness = float(fitness[current_best_idx])
        if current_best_fitness < global_best_fitness:
            global_best_fitness = current_best_fitness
            global_best_position = particles[current_best_idx, :].copy()

        # Adaptive parameter adjustment (MATLAB std uses ddof=1)
        diversity = float(np.mean(np.std(particles, axis=0, ddof=1)))
        if diversity < 0.05 * domain_norm:
            c1 = min(2.0, c1 * 1.05)
            c2 = max(0.5, c2 * 0.95)
        elif diversity > 0.2 * domain_norm:
            c1 = max(0.5, c1 * 0.95)
            c2 = min(2.0, c2 * 1.05)

        if iteration % 20 == 0:
            print(
                f"迭代 {iteration}, 最佳适应度: {global_best_fitness:.4e}, "
                f"精英解数量: {len(elites)}, 多样性: {diversity:.4f}"
            )

    # Post-processing: merge close elites
    if elites:
        all_optima = np.vstack([e["positions"] for e in elites])
        fitness_values = np.array([e["fitness"] for e in elites], dtype=float)
    else:
        all_optima = np.empty((0, dim), dtype=float)
        fitness_values = np.empty(0, dtype=float)

    if all_optima.shape[0] > 0:
        merged = True
        while merged and all_optima.shape[0] > 1:
            merged = False
            dist_matrix = cdist(all_optima, all_optima)
            np.fill_diagonal(dist_matrix, np.inf)
            min_dist = float(np.min(dist_matrix))

            if min_dist < merge_threshold:
                flat_idx = int(np.argmin(dist_matrix.ravel(order="F")))
                i0, j0 = np.unravel_index(flat_idx, dist_matrix.shape, order="F")
                drop_idx = j0 if fitness_values[i0] < fitness_values[j0] else i0
                all_optima = np.delete(all_optima, drop_idx, axis=0)
                fitness_values = np.delete(fitness_values, drop_idx)
                merged = True

    sort_idx = np.argsort(fitness_values, kind="stable")
    fitness_values = fitness_values[sort_idx]
    all_optima = all_optima[sort_idx, :]

    print(f"最终找到 {all_optima.shape[0]} 个不同的最优解:")
    for i in range(all_optima.shape[0]):
        pos_str = " ".join(f"{val:.4f}" for val in all_optima[i, :])
        print(f"解 {i + 1}: 适应度={fitness_values[i]:.6f}, 位置=[{pos_str} ]")

    return all_optima, elites