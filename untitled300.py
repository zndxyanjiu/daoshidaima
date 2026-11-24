import matplotlib.pyplot as plt
import numpy as np


def run_untitled300():
    """Plot fitness vs degree of wind speed change (%) for 3 modals (`untitled300.m`)."""
    wind_change = np.arange(-10, 11, dtype=float)
    fitness1 = np.array([115.69, 116.2, 116.4, 116.6, 116.8, 117.0, 117.3, 117.6, 117.9, 118.2, 119.5, 120.0, 120.5, 121.0, 122.0, 125.0, 126.0, 127.0, 128.0, 129.0, 131.0])
    fitness2 = np.array([116.23, 116.3, 116.9, 117.1, 117.3, 118.2, 118.3, 119.0, 119.5, 120.0, 122.0, 123.0, 124.0, 125.0, 126.0, 132.0, 133.0, 134.0, 135.0, 135.5, 136.0])
    fitness3 = np.array([117.0, 117.2, 117.8, 118.3, 118.6, 119.3, 119.7, 119.8, 120.2, 120.6, 123.0, 124.0, 125.0, 126.0, 127.0, 128.0, 128.5, 129.0, 129.5, 130.0, 130.5])

    colors = [
        (0.49, 0.18, 0.56),  # Purple
        (0.00, 0.45, 0.74),  # Blue
        (0.47, 0.67, 0.19),  # Green
    ]

    fig, ax = plt.subplots(figsize=(8, 6), facecolor="w")
    lw = 2.5
    ax.plot(wind_change, fitness1, "-", color=colors[0], linewidth=lw, markersize=8, markerfacecolor=colors[0], label="Modal 1")
    ax.plot(wind_change, fitness2, "-", color=colors[1], linewidth=lw, markersize=8, markerfacecolor=colors[1], label="Modal 2")
    ax.plot(wind_change, fitness3, "-", color=colors[2], linewidth=lw, markersize=8, markerfacecolor=colors[2], label="Modal 3")

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(labelsize=12)
    ax.minorticks_on()
    ax.grid(True, which="both", linestyle=":", alpha=0.3)

    ax.set_xlabel("Degree of Wind Speed Change (%)", fontsize=14, fontweight="bold", fontname="Arial")
    ax.set_ylabel("Fitness (million yuan)", fontsize=14, fontweight="bold", fontname="Arial")
    ax.legend(loc="upper left", fontsize=12, frameon=False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_untitled300()