import math
import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist, pdist

# Assumes `get_subswarm_guides` (from `getSubswarmGuides.m`) is imported/defined in scope.


def _pca_scores(X):
    """Return PCA projection scores matching MATLAB's `[~, score] = pca(X)`."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ vt.T


def improved_nm_strategy(particles, fitness):
    """Improved Niche Metric (NM) subswarm grouping using PCA diversity."""
    eps = np.finfo(float).eps
    particles = np.asarray(particles, dtype=float)
    fitness = np.asarray(fitness, dtype=float).ravel()
    N, dim = particles.shape

    normalized_fitness = (fitness - np.min(fitness)) / (np.max(fitness) - np.min(fitness) + eps)
    scores = _pca_scores(particles)
    diversity = np.sqrt(np.sum(scores[:, : min(3, scores.shape[1])] ** 2, axis=1))
    normalized_diversity = (diversity - np.min(diversity)) / (np.max(diversity) - np.min(diversity) + eps)

    progress = float(np.sum(normalized_fitness) / N)
    alpha = 0.3 + 0.5 * progress
    niche_metric = alpha * (1.0 - normalized_fitness) + (1.0 - alpha) * normalized_diversity

    qualified = fitness <= float(np.median(fitness))
    niche_metric = np.where(qualified, niche_metric, -np.inf)

    sorted_idx = np.argsort(-niche_metric, kind="stable")
    num_seeds = max(2, math.ceil(N * 0.08))
    seeds = sorted_idx[:num_seeds]

    dist_matrix = cdist(particles, particles)
    subswarms = [[int(s)] for s in seeds]
    remaining = np.setdiff1d(np.arange(N, dtype=int), seeds)

    for p in remaining:
        attractions = niche_metric[seeds] / (dist_matrix[p, seeds] + eps)
        best_s = int(np.argmax(attractions))
        subswarms[best_s].append(int(p))

    guides = np.zeros((N, dim), dtype=float)
    sbp = np.zeros((num_seeds, dim), dtype=float)
    sbf = np.full(num_seeds, np.inf, dtype=float)

    for i, swarm in enumerate(subswarms):
        sw_arr = np.array(swarm, dtype=int)
        best_local = int(np.argmin(fitness[sw_arr]))
        best_pos = particles[sw_arr[best_local], :]
        sbp[i, :] = best_pos
        sbf[i] = float(fitness[sw_arr[best_local]])
        guides[sw_arr, :] = best_pos

    return guides, sbp, sbf


def rastrigin_fn(x):
    return 10.0 * x.shape[1] + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x), axis=1)


def shubert_fn(x):
    k = np.arange(1, 6, dtype=float).reshape(1, 5, 1)
    inner = np.sum(k * np.cos(x[:, None, :] * (k + 1.0)), axis=1)
    return -np.prod(inner, axis=1)


def vincent_fn(x):
    return -np.sum(np.sin(10.0 * np.log(np.maximum(x, 1e-6))), axis=1)


def katsuura_fn(x):
    n, d = x.shape
    prod_term = np.ones(n, dtype=float)
    for i in range(d):
        s = np.zeros(n, dtype=float)
        for k in range(1, 33):
            pow2 = 2.0 ** k
            s += np.abs(pow2 * x[:, i] - np.round(pow2 * x[:, i])) / pow2
        prod_term *= 1.0 + (i + 1) * s
    return prod_term ** (10.0 / d)


def lunacek_fn(x):
    d = x.shape[1]
    mu1 = np.full((1, d), 2.5)
    mu2 = np.full((1, d), -2.5)
    term1 = np.sum((x - mu1) ** 2, axis=1)
    term2 = d * 100.0 + np.sum((x - mu2) ** 2, axis=1)
    return np.minimum(term1, term2) + 10.0 * np.sum(1.0 - np.cos(2.0 * np.pi * (x - mu1)), axis=1)


def kmeans_based_grouping(particles, fitness):
    particles = np.asarray(particles, dtype=float)
    fitness = np.asarray(fitness, dtype=float).ravel()
    N, dim = particles.shape
    k = max(2, math.ceil(N * 0.1))

    _, labels = kmeans2(particles, k, minit="points")
    sbp = np.zeros((k, dim), dtype=float)
    sbf = np.full(k, np.inf, dtype=float)
    guides = np.zeros((N, dim), dtype=float)

    for i in range(k):
        sw_idx = np.flatnonzero(labels == i)
        if sw_idx.size == 0:
            continue
        best_local = int(np.argmin(fitness[sw_idx]))
        best_p = int(sw_idx[best_local])
        sbp[i, :] = particles[best_p, :]
        sbf[i] = float(fitness[best_p])
        guides[sw_idx, :] = particles[best_p, :]

    return guides, sbp, sbf


def fitness_distance_ranking(particles, fitness):
    particles = np.asarray(particles, dtype=float)
    fitness = np.asarray(fitness, dtype=float).ravel()
    N, dim = particles.shape
    dist_matrix = cdist(particles, particles)
    num_seeds = max(2, math.ceil(N * 0.1))

    seeds = np.argsort(fitness, kind="stable")[:num_seeds]
    subswarms = [[int(s)] for s in seeds]
    remaining = np.setdiff1d(np.arange(N, dtype=int), seeds)

    for p in remaining:
        best_seed_idx = int(np.argmin(dist_matrix[p, seeds]))
        subswarms[best_seed_idx].append(int(p))

    sbp = np.zeros((num_seeds, dim), dtype=float)
    sbf = np.full(num_seeds, np.inf, dtype=float)
    guides = np.zeros((N, dim), dtype=float)

    for i, swarm in enumerate(subswarms):
        sw_arr = np.array(swarm, dtype=int)
        best_local = int(np.argmin(fitness[sw_arr]))
        best_p = int(sw_arr[best_local])
        sbp[i, :] = particles[best_p, :]
        sbf[i] = float(fitness[best_p])
        guides[sw_arr, :] = particles[best_p, :]

    return guides, sbp, sbf


def run_untitled5():
    """Compare Improved NM (`get_subswarm_guides`) vs Fitness-Distance Ranking (`untitled5.m`)."""
    num_runs = 20
    num_particles = 80
    dim = 5
    max_iter = 200

    test_functions = [
        (rastrigin_fn, "Rastrigin"),
        (shubert_fn, "Shubert"),
        (vincent_fn, "Vincent"),
        (katsuura_fn, "Katsuura"),
        (lunacek_fn, "Lunacek"),
    ]
    bounds = [(-5.12, 5.12), (-10.0, 10.0), (0.25, 10.0), (0.0, 1.0), (-10.0, 10.0)]

    strategies = [get_subswarm_guides, fitness_distance_ranking]
    strategy_names = ["Improved NM", "Fitness-Distance"]

    for (func, func_name), (lb, ub) in zip(test_functions, bounds):
        convergence = np.zeros((max_iter, len(strategies)), dtype=float)
        diversity_trace = np.zeros((max_iter, len(strategies)), dtype=float)
        final_particles = None

        for s_idx, strategy in enumerate(strategies):
            for _ in range(num_runs):
                particles = lb + (ub - lb) * np.random.rand(num_particles, dim)
                velocity = np.zeros_like(particles)
                pbest = particles.copy()
                pfit = func(particles)
                gbest_fit = float(np.min(pfit))

                for it in range(max_iter):
                    guides, _, _ = strategy(particles, pfit)
                    w, c1, c2 = 0.7, 1.5, 1.5
                    r1 = np.random.rand(num_particles, dim)
                    r2 = np.random.rand(num_particles, dim)
                    velocity = w * velocity + c1 * r1 * (pbest - particles) + c2 * r2 * (guides - particles)
                    particles = np.clip(particles + velocity, lb, ub)

                    current_fit = func(particles)
                    improved = current_fit < pfit
                    pbest[improved, :] = particles[improved, :]
                    pfit[improved] = current_fit[improved]

                    iter_best = float(np.min(current_fit))
                    if iter_best < gbest_fit:
                        gbest_fit = iter_best

                    convergence[it, s_idx] += gbest_fit
                    diversity_trace[it, s_idx] += float(np.mean(pdist(particles)))

                final_particles = particles

            convergence[:, s_idx] /= num_runs
            diversity_trace[:, s_idx] /= num_runs

        fig = plt.figure(figsize=(10, 8))
        iters = np.arange(1, max_iter + 1)

        ax1 = fig.add_subplot(2, 2, (1, 2))
        ax1.semilogy(iters, convergence[:, 0], "r-", linewidth=2, label=strategy_names[0])
        ax1.semilogy(iters, convergence[:, 1], "b--", linewidth=2, label=strategy_names[1])
        ax1.set_title(f"{func_name} 收敛曲线")
        ax1.set_xlabel("迭代次数")
        ax1.set_ylabel("最佳适应度(log)")
        ax1.legend()
        ax1.grid(True)

        ax2 = fig.add_subplot(2, 2, 3)
        ax2.plot(iters, diversity_trace[:, 0], "r-", linewidth=2)
        ax2.plot(iters, diversity_trace[:, 1], "b--", linewidth=2)
        ax2.set_title("群体多样性变化")
        ax2.set_xlabel("迭代次数")
        ax2.set_ylabel("平均粒子间距")

        ax3 = fig.add_subplot(2, 2, 4)
        scores = _pca_scores(final_particles)
        ax3.scatter(scores[:, 0], scores[:, 1], s=30)
        ax3.set_title("最终种群分布(PCA降维)")
        ax3.set_xlabel("主成分1")
        ax3.set_ylabel("主成分2")
        plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    run_untitled5()