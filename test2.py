import matplotlib.pyplot as plt
import numpy as np

# Assumes `get_subswarm_guides` (from `getSubswarmGuides.m`) is imported/defined in scope.


def _plot_function(ax, func, search_range):
    lin = np.linspace(search_range[0], search_range[1], 50)
    xg, yg = np.meshgrid(lin, lin)
    zg = func(np.column_stack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
    ax.plot_surface(xg, yg, zg, cmap="jet", edgecolor="none")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("f(x)")


def _plot_contour(ax, func, search_range):
    lin = np.linspace(search_range[0], search_range[1], 50)
    xg, yg = np.meshgrid(lin, lin)
    zg = func(np.column_stack([xg.ravel(), yg.ravel()])).reshape(xg.shape)
    ax.contour(xg, yg, zg, levels=20, cmap="jet", linewidths=1)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")


def run_test2():
    """Multimodal PSO subswarm grouping benchmark & visualizer (`test2.m`)."""
    test_funcs = [
        (lambda x: np.sum(x ** 2, axis=1), "Unimodal Sphere"),
        (
            lambda x: np.minimum(
                np.sum((x - np.array([1.0, 1.0])) ** 2, axis=1),
                np.sum((x - np.array([-1.0, -1.0])) ** 2, axis=1) + 0.3,
            ),
            "Bimodal Valley",
        ),
        (lambda x: np.sum(x ** 4 - 16.0 * (x ** 2) + 5.0 * x, axis=1), "Multimodal Schwefel"),
        (lambda x: 20.0 + np.sum(x ** 2 - 10.0 * np.cos(2.0 * np.pi * x), axis=1), "Rastrigin"),
        (
            lambda x: -20.0 * np.exp(-0.2 * np.sqrt(0.5 * np.sum(x ** 2, axis=1)))
            - np.exp(0.5 * np.sum(np.cos(2.0 * np.pi * x), axis=1))
            + 20.0
            + np.e,
            "Ackley",
        ),
    ]

    n_particles = 80
    dim = 2
    search_range = (-5.0, 5.0)

    for func, func_name in test_funcs:
        particles = search_range[0] + (search_range[1] - search_range[0]) * np.random.rand(n_particles, dim)
        fitness = func(particles)

        guides, best_pos, best_fit = get_subswarm_guides(particles, fitness)

        fig = plt.figure(figsize=(12, 5), num=func_name)

        # Subplot 1: 3D surface
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        _plot_function(ax1, func, search_range)
        ax1.scatter(particles[:, 0], particles[:, 1], fitness, s=40, c="r", depthshade=False)
        ax1.set_title(f"Function: {func_name}")
        ax1.view_init(elev=60, azim=-30)

        # Subplot 2: 2D contour & guide vectors
        ax2 = fig.add_subplot(1, 2, 2)
        _plot_contour(ax2, func, search_range)
        sc = ax2.scatter(particles[:, 0], particles[:, 1], s=60, c=fitness, cmap="jet")
        fig.colorbar(sc, ax=ax2)

        for i in range(n_particles):
            ax2.plot(
                [particles[i, 0], guides[i, 0]],
                [particles[i, 1], guides[i, 1]],
                color=(0.3, 0.3, 1.0, 0.3),
                linewidth=0.5,
            )

        ax2.scatter(best_pos[:, 0], best_pos[:, 1], s=200, c="k", marker="x", linewidths=2)
        ax2.set_title(f"Subswarms Found: {len(best_fit)}")

        print(f"Test Function: {func_name}")
        print(f"Detected peaks: {len(best_fit)}")
        print("Best fitness values:")
        print(np.sort(best_fit))

    plt.show()


if __name__ == "__main__":
    run_test2()