import matplotlib.pyplot as plt
import numpy as np


def run_untitled100(Y):
    """Plot fitness vs wind deflection angle for Modals 1-3 (`untitled100.m`)."""
    Y = np.asarray(Y, dtype=float)
    x = np.array([-40, -35, -30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30], dtype=float)
    y1 = Y[0, :]
    y3 = Y[2, :]
    y4 = Y[3, :]

    colors = [
        (0.00, 0.45, 0.74),  # Blue
        (0.85, 0.33, 0.10),  # Orange
        (0.49, 0.18, 0.56),  # Purple
        (0.47, 0.67, 0.19),  # Green
    ]

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="w")
    lw = 2.5
    ax.plot(x, y3, "-d", color=colors[2], linewidth=lw, markersize=8, markerfacecolor=colors[2], label="Modal 1")
    ax.plot(x, y1, "-o", color=colors[0], linewidth=lw, markersize=8, markerfacecolor=colors[0], label="Modal 2")
    ax.plot(x, y4, "-^", color=colors[3], linewidth=lw, markersize=8, markerfacecolor=colors[3], label="Modal 3")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(labelsize=12)
    ax.minorticks_on()
    ax.grid(True, which="both", linestyle=":", alpha=0.3)

    ax.set_xlabel("Wind deflection angle(°)", fontsize=14, fontweight="bold", fontname="Arial")
    ax.set_ylabel("Fitness(million yuan)", fontsize=14, fontweight="bold", fontname="Arial")
    leg = ax.legend(loc="best", fontsize=12, frameon=True, facecolor=(0.95, 0.95, 0.95), edgecolor="none")
    plt.tight_layout()
    plt.show()