import matplotlib.pyplot as plt
import numpy as np

# Assumes `get_subswarm_guides` (converted from `getSubswarmGuides.m`) is imported in scope.


def _matlab_lines_colors(n):
    """Return `n` RGB colors matching MATLAB's `lines(n)` colormap."""
    base = np.array(
        [
            [0.0000, 0.4470, 0.7410],
            [0.8500, 0.3250, 0.0980],
            [0.9290, 0.6940, 0.1250],
            [0.4940, 0.1840, 0.5560],
            [0.4660, 0.6740, 0.1880],
            [0.3010, 0.7450, 0.9330],
            [0.6350, 0.0780, 0.1840],
        ],
        dtype=float,
    )
    return np.array([base[i % len(base)] for i in range(n)], dtype=float)


def run_plot_fractured_landscape():
    """Test and visualize `get_subswarm_guides` on the 2D Rastrigin multimodal landscape."""
    # 1. Generate test data (2D Rastrigin)
    dim = 2
    N = 100
    particles = 10.0 * np.random.rand(N, dim) - 5.0

    A = 10.0
    fitness = A * dim + np.sum(particles ** 2 - A * np.cos(2.0 * np.pi * particles), axis=1)

    # 2. Execute subswarm grouping
    guides, subswarm_best_pos, subswarm_best_fit = get_subswarm_guides(particles, fitness)

    # 3. Prepare 3D and 2D subplots
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.grid(True)
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Fitness")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.grid(True)
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")

    n_groups = subswarm_best_pos.shape[0]
    colors = _matlab_lines_colors(n_groups)
    subswarms = [[] for _ in range(n_groups)]

    # 4. Assign particles to subswarms and plot
    for i in range(N):
        guide_pos = guides[i, :]
        for j in range(n_groups):
            if np.array_equal(guide_pos, subswarm_best_pos[j, :]):
                subswarms[j].append(i)
                break

    for i, members in enumerate(subswarms):
        if not members:
            continue
        m_arr = np.array(members, dtype=int)
        best_local = int(np.argmin(fitness[m_arr]))
        best_global = int(m_arr[best_local])

        # 3D scatter
        ax1.scatter(
            particles[m_arr, 0],
            particles[m_arr, 1],
            fitness[m_arr],
            s=50,
            color=colors[i],
            edgecolors="k",
            depthshade=False,
        )
        ax1.scatter(
            [particles[best_global, 0]],
            [particles[best_global, 1]],
            [fitness[best_global]],
            s=100,
            color=colors[i],
            edgecolors="k",
            linewidths=2,
            depthshade=False,
        )

        # 2D scatter
        ax2.scatter(
            particles[m_arr, 0],
            particles[m_arr, 1],
            s=50,
            color=colors[i],
            edgecolors="k",
            label="粒子分布" if i == 0 else None,
        )
        ax2.scatter(
            [particles[best_global, 0]],
            [particles[best_global, 1]],
            s=100,
            color=colors[i],
            edgecolors="k",
            linewidths=2,
            label="引导粒子" if i == 0 else None,
        )

    # 5. Add 3D Rastrigin surface
    lin = np.linspace(-5.0, 5.0, 50)
    xg, yg = np.meshgrid(lin, lin)
    zg = A * 2.0 + (xg ** 2 - A * np.cos(2.0 * np.pi * xg)) + (yg ** 2 - A * np.cos(2.0 * np.pi * yg))

    surf = ax1.plot_surface(xg, yg, zg, cmap="viridis", alpha=0.3, edgecolor="none")
    fig.colorbar(surf, ax=ax1, shrink=0.7)
    ax1.set_title(f"3D分组效果 (共{n_groups}个子群)")

    ax2.set_title(f"2D投影 (共{n_groups}个子群)")
    ax2.legend(loc="best")

    # 6. Print statistics
    print("===== 分组结果统计 =====")
    print(f"粒子总数: {N}")
    print(f"形成的子群数量: {n_groups}")
    print("各子群大小:")
    print([len(sw) for sw in subswarms])

    original_avg_fitness = float(np.mean(fitness))
    grouped_avg_fitness = float(np.mean(subswarm_best_fit))
    improvement = (original_avg_fitness - grouped_avg_fitness) / original_avg_fitness * 100.0

    print(f"\n平均适应度改进: {improvement:.2f}%")
    print(f"最佳适应度: {float(np.min(fitness)):.4f}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_plot_fractured_landscape()