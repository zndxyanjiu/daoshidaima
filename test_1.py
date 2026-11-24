import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN

# Assumes `plot1` (from `plot1.m`) is imported/defined in scope.


# ===================== Test Functions =====================
def rotated_rastrigin(x):
    T = np.array([[0.707, -0.707], [0.707, 0.707]], dtype=float)
    z = x @ T
    return np.sum(z ** 2 - 10.0 * np.cos(2.0 * np.pi * z) + 10.0, axis=1)


def layered_rosenbrock(x):
    return np.sum(100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (1.0 - x[:, :-1]) ** 2, axis=1) + 5.0 * np.sum(
        np.sin(np.pi * x) ** 2, axis=1
    )


def composite_schwefel(x):
    z = x + 420.9687 * np.sin(np.sqrt(np.abs(x)))
    return 418.9829 * x.shape[1] - np.sum(z * np.sin(np.sqrt(np.abs(z))), axis=1) + 0.01 * np.sum(x ** 2, axis=1)


def oscillated_ackley(x):
    sum1 = np.sum(x ** 2, axis=1)
    sum2 = np.sum(np.cos(2.5 * np.pi * x), axis=1)
    return (
        -20.0 * np.exp(-0.2 * np.sqrt(sum1 / 2.0))
        - np.exp(sum2 / 2.0)
        + 20.0
        + np.e
        + 0.1 * np.sum(np.sin(10.0 * np.pi * x) ** 2, axis=1)
    )


def shifted_griewank(x):
    x_shift = x - 2.5
    denom = np.sqrt(np.arange(1, x.shape[1] + 1, dtype=float))
    return (1.0 / 4000.0) * np.sum(x_shift ** 2, axis=1) - np.prod(np.cos(x_shift / denom), axis=1) + 1.0


def nested_sin_cos(x):
    return np.sum(np.sin(4.0 * np.pi * x) ** 3 - np.cos(2.0 * np.pi * x) ** 2 + 0.1 * (x ** 2), axis=1)


def fractured_landscape(x):
    return np.sum(np.abs(x) * np.sin(np.abs(x)), axis=1) + 0.1 * np.sum(x ** 2, axis=1)


# ===================== Helpers =====================
def _filter_solutions(solutions, fitness, options):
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


def _get_species_seeds(pop, fitness, radius):
    rem_pop = np.asarray(pop, dtype=float).copy()
    rem_fit = np.asarray(fitness, dtype=float).ravel().copy()
    seeds = []
    while rem_pop.shape[0] > 0:
        best_idx = int(np.argmin(rem_fit))
        seed = rem_pop[best_idx, :].copy()
        seeds.append(seed)
        keep = cdist(seed.reshape(1, -1), rem_pop).ravel() >= radius
        rem_pop = rem_pop[keep, :]
        rem_fit = rem_fit[keep]
    return np.vstack(seeds) if seeds else np.empty((0, pop.shape[1]), dtype=float)


def _compute_stats(fitness):
    fitness = np.asarray(fitness, dtype=float).ravel()
    stats = {}
    if fitness.size > 0:
        stats["best_fitness"] = float(np.min(fitness))
        stats["worst_fitness"] = float(np.max(fitness))
        stats["mean_fitness"] = float(np.mean(fitness))
        stats["rms_fitness"] = float(np.sqrt(np.mean(fitness ** 2)))
        stats["num_solutions"] = int(fitness.size)
        stats["output_table"] = pd.DataFrame(
            [[stats["best_fitness"], stats["worst_fitness"], stats["mean_fitness"], stats["rms_fitness"], stats["num_solutions"]]],
            columns=["Best", "Worst", "Mean", "RMS", "Count"],
        )
    else:
        stats["output_table"] = pd.DataFrame(
            [[np.nan, np.nan, np.nan, np.nan, np.nan]],
            columns=["Best", "Worst", "Mean", "RMS", "Count"],
        )
    return stats


# ===================== Algorithms =====================
def niche_pso_brits(func, lb, ub, options):
    """NichePSO (Brits et al. 2002) with KD-tree neighborhood search and DBSCAN extraction."""
    lb = np.asarray(lb, dtype=float).ravel()
    ub = np.asarray(ub, dtype=float).ravel()
    dim = lb.size
    pop_size = int(options["pop_size"])
    max_iter = int(options["max_iter"])
    radius = float(options["niche_radius"])

    pop = lb + np.random.rand(pop_size, dim) * (ub - lb)
    vel = np.zeros((pop_size, dim), dtype=float)
    fitness = np.atleast_1d(func(pop)).astype(float).ravel()
    pbest = pop.copy()
    pbest_fit = fitness.copy()

    for iteration in range(1, max_iter + 1):
        tree = cKDTree(pop)
        for i in range(pop_size):
            neighbors = tree.query_ball_point(pop[i, :], radius)
            if neighbors:
                best_local = neighbors[int(np.argmin(pbest_fit[neighbors]))]
                local_guide = pbest[best_local, :]
            else:
                local_guide = pbest[i, :]

            vel[i, :] = (
                options["w"] * vel[i, :]
                + options["c1"] * np.random.rand(dim) * (pbest[i, :] - pop[i, :])
                + options["c2"] * np.random.rand(dim) * (local_guide - pop[i, :])
            )
            pop[i, :] = np.clip(pop[i, :] + vel[i, :], lb, ub)
            current_fit = float(np.atleast_1d(func(pop[i : i + 1, :])).ravel()[0])
            if current_fit < pbest_fit[i]:
                pbest[i, :] = pop[i, :]
                pbest_fit[i] = current_fit

        if iteration % 10 == 0:
            idx = np.argsort(pbest_fit, kind="stable")
            to_reset = idx[(pop_size // 2 - 1) :]
            pbest[to_reset, :] = lb + np.random.rand(to_reset.size, dim) * (ub - lb)
            pbest_fit[to_reset] = np.atleast_1d(func(pbest[to_reset, :])).astype(float).ravel()

    labels = DBSCAN(eps=radius / 2.0, min_samples=3).fit_predict(pbest)
    sol_list, fit_list = [], []
    for k in np.unique(labels[labels >= 0]):
        mask = labels == k
        members = pbest[mask, :]
        member_fits = pbest_fit[mask]
        best_i = int(np.argmin(member_fits))
        sol_list.append(members[best_i, :])
        fit_list.append(float(member_fits[best_i]))

    solutions = np.vstack(sol_list) if sol_list else np.empty((0, dim), dtype=float)
    final_fit = np.array(fit_list, dtype=float)
    solutions, final_fit = _filter_solutions(solutions, final_fit, options)
    return solutions, final_fit, _compute_stats(final_fit)


def species_pso_li(func, lb, ub, options):
    """SpeciesPSO (Li et al. 2006)."""
    lb = np.asarray(lb, dtype=float).ravel()
    ub = np.asarray(ub, dtype=float).ravel()
    dim = lb.size
    pop_size = int(options["pop_size"])
    max_iter = int(options["max_iter"])
    radius = float(options["species_radius"])

    pop = lb + np.random.rand(pop_size, dim) * (ub - lb)
    vel = np.zeros((pop_size, dim), dtype=float)
    fitness = np.atleast_1d(func(pop)).astype(float).ravel()
    pbest = pop.copy()
    pbest_fit = fitness.copy()

    for _ in range(max_iter):
        seeds = _get_species_seeds(pbest, pbest_fit, radius)
        for i in range(pop_size):
            if seeds.shape[0] > 0:
                nearest_seed = int(np.argmin(cdist(pop[i : i + 1, :], seeds)))
                guide = seeds[nearest_seed, :]
            else:
                guide = pbest[i, :]

            vel[i, :] = (
                options["w"] * vel[i, :]
                + options["c1"] * np.random.rand(dim) * (pbest[i, :] - pop[i, :])
                + options["c2"] * np.random.rand(dim) * (guide - pop[i, :])
            )
            pop[i, :] = np.clip(pop[i, :] + vel[i, :], lb, ub)
            current_fit = float(np.atleast_1d(func(pop[i : i + 1, :])).ravel()[0])
            if current_fit < pbest_fit[i]:
                pbest[i, :] = pop[i, :]
                pbest_fit[i] = current_fit

    solutions = _get_species_seeds(pbest, pbest_fit, radius)
    final_fit = np.atleast_1d(func(solutions)).astype(float).ravel() if solutions.size > 0 else np.empty(0, dtype=float)
    solutions, final_fit = _filter_solutions(solutions, final_fit, options)
    return solutions, final_fit, _compute_stats(final_fit)


# ===================== Visualization & Export =====================
def safe_find_overlaps(points, radius):
    points = np.asarray(points, dtype=float)
    group_id = np.zeros(points.shape[0], dtype=int)
    centers = []
    if points.size == 0:
        return group_id, np.empty((0, 2), dtype=float)

    next_group = 1
    for i in range(points.shape[0]):
        if group_id[i] == 0:
            dists = np.linalg.norm(points - points[i, :], axis=1)
            neighbors = np.flatnonzero((dists < radius) & (dists > 0.0))
            if neighbors.size > 0:
                members = np.concatenate([[i], neighbors])
                group_id[members] = next_group
                centers.append(np.mean(points[members, :], axis=0))
                next_group += 1

    return group_id, (np.vstack(centers) if centers else np.empty((0, points.shape[1]), dtype=float))


def plot_multi_peak_results_1(func, lb, ub, solutions_list, fitness_list, func_name, alg_names):
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    X, Y = np.meshgrid(np.linspace(lb[0], ub[0], 200), np.linspace(lb[1], ub[1], 200))
    grid = np.column_stack([X.ravel(), Y.ravel()])
    Z = np.asarray(func(grid), dtype=float).reshape(X.shape)

    min_z = float(np.min(Z)) - 0.1 * (float(np.max(Z)) - float(np.min(Z)))
    ax.contourf(X, Y, Z, zdir="z", offset=min_z, cmap="viridis", alpha=0.3)
    ax.plot_surface(X, Y, Z, cmap="viridis", edgecolor="none", alpha=0.7)

    base_colors = np.array(
        [[0.0, 0.447, 0.741], [0.85, 0.325, 0.098], [0.929, 0.694, 0.125], [0.494, 0.184, 0.556]],
        dtype=float,
    )
    markers = ["o", "s", "^", "d", "v", ">", "<", "p", "h"]
    base_size = 70

    non_empty = [s for s in solutions_list if s is not None and len(s) > 0]
    all_pts = np.vstack(non_empty) if non_empty else np.empty((0, 2), dtype=float)
    group_id, _ = safe_find_overlaps(all_pts, 0.05 * float(np.linalg.norm(ub - lb)))

    for alg_idx, name in enumerate(alg_names):
        pts = solutions_list[alg_idx]
        fits = fitness_list[alg_idx]
        if pts is None or len(pts) == 0:
            continue
        col = base_colors[alg_idx % len(base_colors)]
        mkr = markers[alg_idx % len(markers)]

        ax.scatter(pts[:, 0], pts[:, 1], fits, s=base_size, color=col, marker=mkr, label=name, depthshade=False)
        for i in range(pts.shape[0]):
            pt = pts[i, :]
            matches = np.flatnonzero(np.all(all_pts == pt, axis=1))
            if matches.size == 0:
                continue
            g_idx = int(matches[0])
            if group_id[g_idx] > 0:
                g_members = np.flatnonzero(group_id == group_id[g_idx])
                pos_in_g = int(np.flatnonzero(g_members == g_idx)[0]) + 1
                angle = 2.0 * np.pi * pos_in_g / len(g_members)
                offset = 0.01 * float(np.linalg.norm(ub - lb))
                proj_pt = pt + offset * np.array([np.cos(angle), np.sin(angle)])
            else:
                proj_pt = pt

            ax.scatter([proj_pt[0]], [proj_pt[1]], [min_z], s=base_size - 10, color=col, marker=mkr, depthshade=False)
            ax.plot([pt[0], proj_pt[0]], [pt[1], proj_pt[1]], [fits[i], min_z], color=(*col, 0.4), linestyle="--", linewidth=1.2)

    ax.set_title(func_name, fontsize=12)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.view_init(elev=30, azim=-45)
    ax.legend(loc="best")


def save_results_to_excel(results, filename):
    if os.path.exists(filename):
        os.remove(filename)

    rows = []
    for func_res in results:
        fname = func_res["func_name"]
        for alg_key in ("NichePSO", "Multimodal_PSO", "SpeciesPSO"):
            for run_idx, stats in enumerate(func_res[alg_key], start=1):
                tbl = stats.get("output_table")
                if tbl is not None and not tbl.empty:
                    r0 = tbl.iloc[0]
                    rows.append([fname, alg_key, run_idx, r0["Best"], r0["Worst"], r0["Mean"], r0["RMS"], r0["Count"], stats["Runtime"]])

    df = pd.DataFrame(rows, columns=["Function", "Algorithm", "Run", "Best", "Worst", "Mean", "RMS", "Count", "Runtime"])
    df.to_excel(filename, index=False)
    print(f"结果已保存到 {filename}")


def run_test_1():
    test_functions = [
        (lambda x: np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x) + 10.0, axis=1), "Rastrigin Function"),
        (lambda x: 20.0 + np.sum(x ** 2, axis=1) - 10.0 * np.sum(np.cos(2.0 * np.pi * x), axis=1), "Ackley Function"),
        (lambda x: -20.0 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2, axis=1))) - np.exp(np.mean(np.cos(2.0 * np.pi * x), axis=1)) + 20.0 + np.e, "Griewank Function"),
        (lambda x: np.sum(np.abs(x) ** 2, axis=1) + np.prod(np.abs(x), axis=1), "Schwefel Function"),
        (lambda x: 0.5 + (np.sin(np.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2)) ** 2 - 0.5) / ((1.0 + 0.001 * (x[:, 0] ** 2 + x[:, 1] ** 2)) ** 2), "Drop-Wave Function"),
        (rotated_rastrigin, "Rotating Rastrigin"),
        (layered_rosenbrock, "Stratified Rosenbrock"),
        (composite_schwefel, "Composite Schwefel"),
        (oscillated_ackley, "Oscillating Ackley"),
        (shifted_griewank, "Panning Griewank"),
        (nested_sin_cos, "Nested Trigonometric Function"),
        (fractured_landscape, "Fractured Terrain Function"),
    ]

    lb = np.array([-10.0, -10.0])
    ub = np.array([10.0, 10.0])
    rad = 0.1 * float(np.linalg.norm(ub - lb))
    options = {
        "pop_size": 100,
        "max_iter": 200,
        "min_distance": 0.5,
        "tol": 1e-6,
        "w": 0.729,
        "c1": 1.49445,
        "c2": 1.49445,
        "niche_radius": rad,
        "species_radius": rad,
        "F": 0.5,
        "CR": 0.9,
    }

    num_runs = 1
    results = []
    for f_idx, (current_func, func_name) in enumerate(test_functions, start=1):
        print(f"\n=== 测试函数 {f_idx}/{len(test_functions)}: {func_name} ===")
        func_res = {"func_name": func_name, "Multimodal_PSO": [], "NichePSO": [], "SpeciesPSO": []}

        for run in range(1, num_runs + 1):
            print(f"运行 {run}/{num_runs}...")

            t0 = time.perf_counter()
            sol_mp, fit_mp, st_mp = plot1(current_func, lb, ub, options)
            st_mp["Runtime"] = time.perf_counter() - t0
            func_res["Multimodal_PSO"].append(st_mp)

            t0 = time.perf_counter()
            sol_np, fit_np, st_np = niche_pso_brits(current_func, lb, ub, options)
            st_np["Runtime"] = time.perf_counter() - t0
            func_res["NichePSO"].append(st_np)

            t0 = time.perf_counter()
            sol_sp, fit_sp, st_sp = species_pso_li(current_func, lb, ub, options)
            st_sp["Runtime"] = time.perf_counter() - t0
            func_res["SpeciesPSO"].append(st_sp)

        results.append(func_res)
        plot_multi_peak_results_1(
            current_func,
            lb,
            ub,
            [sol_mp, sol_np, sol_sp],
            [fit_mp, fit_np, fit_sp],
            func_name,
            ["NBMA-PSO", "Niche-PSO", "Species-PSO"],
        )

    save_results_to_excel(results, "optimization_results.xlsx")
    plt.show()


if __name__ == "__main__":
    run_test_1()