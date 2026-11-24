import matplotlib.pyplot as plt
import numpy as np


def run_rose_pic():
    """Plot dual-branch and four-branch radial 4x4 wind farm cable topologies (`rose_pic.m`)."""
    D = 400.0
    n = 4
    turbine_coords = np.zeros((n * n, 2), dtype=float)
    for i in range(n):
        for j in range(n):
            turbine_coords[i * n + j, :] = [j * D, i * D]

    substation = np.array([1.5 * D, 1.5 * D], dtype=float)

    # Find 4 turbines closest to the substation
    distances = np.linalg.norm(turbine_coords - substation, axis=1)
    closest_indices = np.argsort(distances, kind="stable")[:4]
    closest_turbines = turbine_coords[closest_indices, :]

    def _draw_edge(ax, p1, p2, color, label=None):
        (ln,) = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=1.5, label=label)
        return ln

    # Figure 1: Dual-branch radial topology
    fig1, ax1 = plt.subplots()
    ax1.set_xlim(-D, n * D)
    ax1.set_ylim(-D, n * D)

    (h_wt,) = ax1.plot(turbine_coords[:, 0], turbine_coords[:, 1], "o", mfc="b", mec="b", ms=8)
    (h_sub,) = ax1.plot(substation[0], substation[1], "o", mfc="g", mec="g", ms=8)

    # Left group (cols 1-2 -> indices 0..3 to 4..7)
    h_thin = _draw_edge(ax1, turbine_coords[0], turbine_coords[n], "#4DBEEE")
    for row in range(1, n):
        _draw_edge(ax1, turbine_coords[row], turbine_coords[row + n], "#4DBEEE")

    h_thick = _draw_edge(ax1, turbine_coords[4], turbine_coords[5], "#77AC30")
    _draw_edge(ax1, turbine_coords[6], turbine_coords[7], "#77AC30")

    # Right group (cols 3-4 -> indices 8..11 to 12..15)
    for row in range(n):
        _draw_edge(ax1, turbine_coords[row + 2 * n], turbine_coords[row + 3 * n], "#4DBEEE")
    _draw_edge(ax1, turbine_coords[8], turbine_coords[9], "#77AC30")
    _draw_edge(ax1, turbine_coords[10], turbine_coords[11], "#77AC30")

    # Substation connections to 4 closest turbines
    h_thickest = None
    for i in range(4):
        ln = _draw_edge(ax1, closest_turbines[i], substation, "#EDB120")
        if h_thickest is None:
            h_thickest = ln

    ax1.legend(
        [h_wt, h_sub, h_thin, h_thick, h_thickest],
        ["wind turbines", "substation", "thin cable", "thick cable", "thickest cable"],
    )

    # Figure 2: Four-branch radial topology
    fig2, ax2 = plt.subplots()
    ax2.set_xlim(-D, n * D)
    ax2.set_ylim(-D, n * D)

    (h2_wt,) = ax2.plot(turbine_coords[:, 0], turbine_coords[:, 1], "o", mfc="b", mec="b", ms=8)
    (h2_sub,) = ax2.plot(substation[0], substation[1], "o", mfc="g", mec="g", ms=8)

    # 0-based indices for MATLAB's {[1 2 5 6], [3 4 7 8], [9 10 13 14], [11 12 15 16]}
    branch_groups = [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]
    for b in range(2):
        g = branch_groups[b]
        _draw_edge(ax2, turbine_coords[g[0]], turbine_coords[g[1]], "#4DBEEE")
    for b in range(2, 4):
        g = branch_groups[b]
        _draw_edge(ax2, turbine_coords[g[0]], turbine_coords[g[1]], "#77AC30")

    h2_thinest = _draw_edge(ax2, turbine_coords[4], turbine_coords[8], "#4DBEEE")
    _draw_edge(ax2, turbine_coords[7], turbine_coords[11], "#4DBEEE")
    h2_thin = _draw_edge(ax2, turbine_coords[1], turbine_coords[5], "#77AC30")
    _draw_edge(ax2, turbine_coords[2], turbine_coords[6], "#77AC30")
    _draw_edge(ax2, turbine_coords[12], turbine_coords[13], "#4DBEEE")
    _draw_edge(ax2, turbine_coords[14], turbine_coords[15], "#4DBEEE")
    _draw_edge(ax2, turbine_coords[9], turbine_coords[13], "#77AC30")
    _draw_edge(ax2, turbine_coords[10], turbine_coords[14], "#77AC30")

    h2_thick = _draw_edge(ax2, closest_turbines[0], substation, "#EDB120")
    _draw_edge(ax2, closest_turbines[1], substation, "#EDB120")
    h2_thickest = _draw_edge(ax2, closest_turbines[2], substation, "#A2142F")
    _draw_edge(ax2, closest_turbines[3], substation, "#A2142F")

    ax2.legend(
        [h2_wt, h2_sub, h2_thinest, h2_thin, h2_thick, h2_thickest],
        ["wind turbines", "substation", "thinest cable", "thin cable", "thick cable", "thickest cable"],
    )

    # Cable length calculation (dual-branch example)
    left_horizontal_len = float(np.sum(np.linalg.norm(turbine_coords[0:n] - turbine_coords[n : 2 * n], axis=1)))
    right_horizontal_len = float(np.sum(np.linalg.norm(turbine_coords[2 * n : 3 * n] - turbine_coords[3 * n : 4 * n], axis=1)))
    direct_len = float(np.sum(np.linalg.norm(closest_turbines - substation, axis=1)))
    total_len = left_horizontal_len + right_horizontal_len + direct_len
    print(f"双分支方案电缆总长度: {total_len:g} 米")

    plt.show()


if __name__ == "__main__":
    run_rose_pic()