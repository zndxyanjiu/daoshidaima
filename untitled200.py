import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run_untitled200():
    """Plot stair-step convergence curves for 3 modals from `测试数据.xlsx` rows 11-13 (`untitled200.m`)."""
    iterations = np.arange(1, 1001)
    df = pd.read_excel("测试数据.xlsx", usecols="A:ALL", skiprows=10, nrows=3, header=None)
    y1 = df.iloc[0, :1000].to_numpy(dtype=float)
    y2 = df.iloc[1, :1000].to_numpy(dtype=float)
    y3 = df.iloc[2, :1000].to_numpy(dtype=float)

    colors = [
        (0.49, 0.18, 0.56),  # Purple
        (0.00, 0.45, 0.74),  # Blue
        (0.47, 0.67, 0.19),  # Green
    ]

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="w")
    lw = 2.5
    ax.step(iterations, y1, where="post", color=colors[0], linewidth=lw, label="Modal 1 ")
    ax.step(iterations, y2, where="post", color=colors[1], linewidth=lw, label="Modal 2 ")
    ax.step(iterations, y3, where="post", color=colors[2], linewidth=lw, label="Modal 3 ")

    final_values = [y1[-1], y2[-1], y3[-1]]
    ax.scatter([1000, 1000, 1000], final_values, s=100, c=colors, edgecolors="k", zorder=5)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(labelsize=12)
    ax.minorticks_on()
    ax.grid(True, which="both", linestyle=":", alpha=0.3)

    ax.set_xlabel("Iteration", fontsize=14, fontweight="bold", fontname="Arial")
    ax.set_ylabel("Fitness(million yuan)", fontsize=14, fontweight="bold", fontname="Arial")
    ax.legend(loc="upper right", fontsize=12, frameon=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_untitled200()