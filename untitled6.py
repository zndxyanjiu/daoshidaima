import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist


def run_untitled6():
    """Niche-attraction multimodal PSO (maximization) with contour visualization (`untitled6.m`)."""
    fun = lambda x: np.sum(np.abs(x) * np.sin(np.abs(x)), axis=1) + 0.1 * np.sum(x ** 2, axis=1)

    npeaks = 5
    n = 50
    dim = 2
    max_iter = 100
    w, c1, c2 = 0.7, 1.5, 1.5

    lb = np.full(dim, -5.0)
    ub = np.full(dim, 5.0)
    span = ub - lb

    pos = np.random.rand(n, dim) * span + lb
    vel = np.zeros((n, dim), dtype=float)
    pbest_pos = pos.copy()
    pbest_val = fun(pos)
    gbest_idx = int(np.argmax(pbest_val))
    gbest_val = float(pbest_val[gbest_idx])
    gbest_pos = pbest_pos[gbest_idx, :].copy()

    if dim == 2:
        X, Y = np.meshgrid(np.linspace(lb[0], ub[0], 100), np.linspace(lb[1], ub[1], 100))
        Z = fun(np.column_stack([X.ravel(), Y.ravel()])).reshape(X.shape)
        fig1, ax1 = plt.subplots()
        cf = ax1.contourf(X, Y, Z, levels=20)
        fig1.colorbar(cf, ax=ax1)
        h_swarm = ax1.scatter(pos[:, 0], pos[:, 1], c="w")
        ax1.set_title("粒子群优化过程")
        ax1.set_xlabel("x1")
        ax1.set_ylabel("x2")

    k_members = min(npeaks - 1, n - 1)
    for iteration in range(1, max_iter + 1):
        fit = fun(pos)
        better = fit > pbest_val
        pbest_pos[better, :] = pos[better, :]
        pbest_val[better] = fit[better]

        dist_matrix = cdist(pos, pos)
        max_dist = float(np.max(dist_matrix))
        norm_fit = (pbest_val - np.min(pbest_val)) / (np.max(pbest_val) - np.min(pbest_val) + 1e-10)

        niche_members = []
        for i in range(n):
            attraction = np.zeros(n, dtype=float)
            for j in range(n):
                if i == j:
                    continue
                norm_dist = 1.0 - (dist_matrix[i, j] / (max_dist + 1e-10))
                attraction[j] = norm_dist * norm_fit[j]
            niche_members.append(np.argsort(-attraction, kind="stable")[:k_members])

        for i in range(n):
            niche = niche_members[i]
            if niche.size == 0:
                social_best = gbest_pos
            else:
                model_idx = int(niche[np.random.randint(0, niche.size)])
                social_best = pbest_pos[model_idx, :]

            vel[i, :] = (
                w * vel[i, :]
                + c1 * np.random.rand(dim) * (pbest_pos[i, :] - pos[i, :])
                + c2 * np.random.rand(dim) * (social_best - pos[i, :])
            )
            vel[i, :] = np.clip(vel[i, :], -0.2 * span, 0.2 * span)
            pos[i, :] = np.clip(pos[i, :] + vel[i, :], lb, ub)

        idx_best = int(np.argmax(fit))
        if fit[idx_best] > gbest_val:
            gbest_val = float(fit[idx_best])
            gbest_pos = pos[idx_best, :].copy()

        if dim == 2:
            h_swarm.set_offsets(pos)
            plt.pause(0.001)

        print(f"迭代 {iteration}, 最优值: {gbest_val:.4f}")

    # Final peak extraction and visualization
    rounded_pos = np.round(pos * 100.0) / 100.0
    _, unique_idx = np.unique(rounded_pos, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)  # preserve 'stable' order
    peak_candidates = pos[unique_idx, :]
    peak_values = fun(peak_candidates)
    top_idx = np.argsort(-peak_values, kind="stable")[: min(npeaks, len(peak_values))]
    top_peaks = peak_candidates[top_idx, :]

    if dim == 2:
        fig2, ax2 = plt.subplots()
        cf2 = ax2.contourf(X, Y, Z, levels=20)
        fig2.colorbar(cf2, ax=ax2)
        ax2.scatter(pos[:, 0], pos[:, 1], c="w", label="粒子")
        ax2.scatter(top_peaks[:, 0], top_peaks[:, 1], s=100, c="r", marker="x", linewidths=2, label="找到的极值点")
        ax2.set_title("最终粒子分布")
        ax2.set_xlabel("x1")
        ax2.set_ylabel("x2")
        ax2.legend()
        plt.show()

    print("\n找到的峰值点坐标:")
    print(top_peaks)
    print("对应的适应度值:")
    print(fun(top_peaks))
    return top_peaks, fun(top_peaks)


if __name__ == "__main__":
    run_untitled6()