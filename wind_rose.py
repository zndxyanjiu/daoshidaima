import math
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator
import numpy as np


def caxcolor(val, cax, cmap):
    """
    Find the interpolated RGB color for `val` within color axis limits `cax` [cmin, cmax]
    from an (n, 3) colormap array `cmap`.
    """
    cmap = np.asarray(cmap, dtype=float)
    n = cmap.shape[0]
    span = float(cax[1] - cax[0])
    if span == 0.0:
        return cmap[0, :3].copy()

    idx_f = (val - cax[0]) / span * (n - 1)
    i = int(math.floor(idx_f))
    a = idx_f - i

    i = min(max(i, 0), n - 1)
    if i == n - 1:
        return cmap[n - 1, :3].copy()
    elif i == 0:
        return cmap[0, :3].copy()
    return cmap[i, :3] * (1.0 - a) + cmap[i + 1, :3] * a


def _place_wr(ax, ax2, x, y, width=1.0 / 5.0):
    """Position wind rose inset axes `ax2` centered at data coordinates (x, y) of `ax`."""
    pax = ax.get_position()
    ax_xlim = ax.get_xlim()
    ax_ylim = ax.get_ylim()

    x_ax2 = pax.x0 + pax.width * (x - ax_xlim[0]) / (ax_xlim[1] - ax_xlim[0])
    y_ax2 = pax.y0 + pax.height * (y - ax_ylim[0]) / (ax_ylim[1] - ax_ylim[0])

    pax2 = ax2.get_position()
    new_w = pax.width * width
    new_h = pax2.height * new_w / pax2.width if pax2.width > 0 else new_w

    ax2_xlim = ax2.get_xlim()
    ax2_ylim = ax2.get_ylim()
    dx = (0.0 - ax2_xlim[0]) / (ax2_xlim[1] - ax2_xlim[0]) * new_w
    dy = (0.0 - ax2_ylim[0]) / (ax2_ylim[1] - ax2_ylim[0]) * new_h

    ax2.set_position([x_ax2 - dx, y_ax2 - dy, new_w, new_h])


def wind_rose_mma(D, F, *args, **kwargs):
    """
    Wind rose of direction `D` and intensity `F` (Python conversion of MMA's `wind_rose.m`).

    Options can be passed as MATLAB-style key-value positional arguments or Python kwargs:
    dtype, n, ri, quad, legtype, percbg, labtitle, lablegend, cmap, colors, di, ci,
    lcolor, bcolor, ax, iflip.

    Returns
    -------
    list
        Matplotlib artist handles (patches, lines, texts).
    """
    D = np.asarray(D, dtype=float).ravel()
    F = np.asarray(F, dtype=float).ravel()

    # Parse paired positional args and kwargs
    opts = {}
    if len(args) % 2 != 0:
        raise ValueError("Optional arguments must be key-value pairs.")
    for idx in range(0, len(args), 2):
        opts[str(args[idx]).lower()] = args[idx + 1]
    for k, v in kwargs.items():
        opts[k.lower()] = v

    dtype = opts.get("dtype", "standard")
    n_angles = int(opts.get("n", 36))
    ri = float(opts.get("ri", 1.0 / 30.0))
    quad = int(opts.get("quad", 1))
    leg_type = int(opts.get("legtype", 2))
    perc_bg = opts.get("percbg", "w")
    tit_str = opts.get("labtitle", "")
    leg_str = opts.get("lablegend", "")
    cmap = opts.get("cmap", plt.get_cmap("jet")(np.linspace(0.0, 1.0, 256))[:, :3])
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)(np.linspace(0.0, 1.0, 256))[:, :3]
    else:
        cmap = np.asarray(cmap, dtype=float)
    colors = opts.get("colors", None)
    Ag = opts.get("di", None)
    ci = opts.get("ci", None)
    line_colors = opts.get("lcolor", "k")
    border_color = opts.get("bcolor", "none")
    iflip = int(opts.get("iflip", 0))

    on_axes = None
    on_axes_x = on_axes_y = 0.0
    on_axes_r = 1.0 / 5.0
    if "ax" in opts:
        ax_arg = opts["ax"]
        try:
            on_axes = ax_arg[0]
            on_axes_x = float(ax_arg[1])
            on_axes_y = float(ax_arg[2])
            on_axes_r = float(ax_arg[3]) if len(ax_arg) >= 4 else 1.0 / 5.0
        except Exception:
            print(":: cannot place wind rose on axes, bad argument for ax")
            return []

    handles = []
    rs = 1.2
    rl = 1.7

    # Direction conversion
    if dtype == "meteo":
        D = np.mod(-90.0 - D, 360.0)
    D = np.mod(D, 360.0)
    Ay = np.linspace(0.0, 360.0, n_angles + 1) - 0.5 * 360.0 / n_angles

    # Intensity subdivisions
    if Ag is None or len(Ag) == 0:
        locator = MaxNLocator(nbins=6)
        yl = locator.tick_values(float(np.min(F)), float(np.max(F)))
        dyl = float(yl[1] - yl[0]) if len(yl) > 1 else 1.0
        if np.min(F) > yl[0]:
            yl = np.concatenate([[yl[0] - dyl], yl])
        if np.max(F) > yl[-1]:
            yl = np.concatenate([yl, [yl[-1] + dyl]])
        Ag = yl
    else:
        Ag = np.asarray(Ag, dtype=float).ravel()

    inc_hi_low = True
    n_dir_bins = len(Ay) - 1
    n_int_bins = len(Ag) - 1
    E = np.zeros((n_dir_bins, n_int_bins), dtype=float)

    for i in range(n_dir_bins):
        if i == 0:
            mask = ((D >= Ay[i]) & (D < Ay[i + 1])) | (D >= Ay[-1])
        else:
            mask = (D >= Ay[i]) & (D < Ay[i + 1])
        b_vals = F[mask]

        for j in range(n_int_bins):
            E[i, j] = float(np.sum((b_vals >= Ag[j]) & (b_vals < Ag[j + 1])))

        if inc_hi_low:
            E[i, 0] = float(np.sum(b_vals < Ag[1]))
            E[i, -1] = float(np.sum(b_vals >= Ag[-2]))

    b_pct = np.sum(E, axis=1) / len(D) * 100.0
    has_h = int(np.sum(F >= Ag[-1]))
    has_l = int(np.sum(F < Ag[0]))

    # Percentage circles
    if ci is None or len(ci) == 0:
        dcircles = np.array([1, 2, 5, 10, 15, 20, 25, 30, 50], dtype=float)
        ncircles = 3
        max_b = float(np.max(b_pct)) if b_pct.size else 1.0
        d_diff = np.abs(1.0 / (dcircles / max_b) - ncircles)
        d_step = float(dcircles[int(np.argmin(d_diff))])
        if d_step * ncircles < max_b:
            ncircles += 1
        ci = np.arange(1, ncircles + 1, dtype=float) * d_step
        g = ncircles * d_step
    else:
        ci = np.asarray(ci, dtype=float).ravel()
        ncircles = len(ci)
        g = max(float(np.max(ci)), float(np.max(b_pct)))

    # Create axes
    if on_axes is not None:
        fig = on_axes.figure
        wr_ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
    else:
        fig = plt.gcf() if plt.get_fignums() else plt.figure()
        wr_ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])

    ri_abs = g * ri
    bg_face = "none" if on_axes is not None else "w"
    bg_poly = Polygon(
        [[-rs * g, -rs * g], [rl * g, -rs * g], [rl * g, rs * g], [-rs * g, rs * g]],
        closed=True,
        facecolor=bg_face,
        edgecolor=border_color,
        zorder=0,
    )
    wr_ax.add_patch(bg_poly)
    handles.append(bg_poly)

    # Axes crosshair
    (cross_line,) = wr_ax.plot(
        [-g - ri_abs, -ri_abs, np.nan, ri_abs, g + ri_abs, np.nan, 0, 0, np.nan, 0, 0],
        [0, 0, np.nan, 0, 0, np.nan, -g - ri_abs, -ri_abs, np.nan, ri_abs, g + ri_abs],
        ":",
        color=line_colors,
        zorder=1,
    )
    handles.append(cross_line)

    # Percentage circles & labels
    t0 = np.deg2rad(np.arange(0, 361, dtype=float))
    ang_quad = np.array([1 / 4, 3 / 4, 5 / 4, 7 / 4]) * np.pi
    valign = ["top", "top", "bottom", "bottom"]
    halign = ["right", "left", "left", "right"]
    q_idx = quad - 1

    labs = []
    for i in range(ncircles):
        xc = (ci[i] + ri_abs) * np.cos(t0)
        yc = (ci[i] + ri_abs) * np.sin(t0)
        (c_line,) = wr_ax.plot(xc, yc, ":", color=line_colors, zorder=1)
        handles.append(c_line)

        bbox_props = None if perc_bg == "none" else {"facecolor": perc_bg, "edgecolor": "none", "pad": 1}
        lbl = wr_ax.text(
            (ci[i] + ri_abs) * math.cos(ang_quad[q_idx]),
            (ci[i] + ri_abs) * math.sin(ang_quad[q_idx]),
            f"{ci[i]:g}%",
            va=valign[q_idx],
            ha=halign[q_idx],
            bbox=bbox_props,
            fontsize=8,
            zorder=10,
        )
        labs.append(lbl)
    handles.extend(labs)

    # Colors per intensity bin
    if colors is None or len(colors) == 0:
        cor = [caxcolor(Ag[j], [Ag[0], Ag[-2]], cmap) for j in range(n_int_bins)]
    else:
        cor = list(colors)

    # Fill sectors
    n_per_dir = np.sum(E, axis=1)
    E_plot = np.fliplr(E) if iflip else E

    for i in range(n_dir_bins):
        if n_per_dir[i] > 0:
            t = np.deg2rad(np.linspace(Ay[i], Ay[i + 1], 20))
            r1 = ri_abs
            for j in range(n_int_bins):
                r2 = E_plot[i, j] / n_per_dir[i] * b_pct[i] + r1
                xp = np.concatenate([[r1 * math.cos(t[0])], r2 * np.cos(t), r1 * np.cos(t[::-1])])
                yp = np.concatenate([[r1 * math.sin(t[0])], r2 * np.sin(t), r1 * np.sin(t[::-1])])
                jcor = (n_int_bins - 1 - j) if iflip else j

                if E_plot[i, j] > 0:
                    poly = Polygon(
                        np.column_stack([xp, yp]),
                        closed=True,
                        facecolor=cor[jcor],
                        edgecolor="k",
                        linewidth=0.5,
                        zorder=3,
                    )
                    wr_ax.add_patch(poly)
                    handles.append(poly)
                r1 = r2

    wr_ax.set_aspect("equal", adjustable="box")
    wr_ax.axis("off")

    # Cardinal labels
    handles.append(wr_ax.text(-g - ri_abs, 0, "WEST", va="top", ha="left", fontsize=8, zorder=10))
    handles.append(wr_ax.text(g + ri_abs, 0, "EAST", va="top", ha="right", fontsize=8, zorder=10))
    handles.append(wr_ax.text(0, -g - ri_abs, "SOUTH", va="bottom", ha="left", fontsize=8, zorder=10))
    handles.append(wr_ax.text(0, g + ri_abs, "NORTH", va="top", ha="left", fontsize=8, zorder=10))

    # Scale legend
    L = (g * rl - g - ri_abs) / 7.0
    h_box = (g + ri_abs) / 10.0
    dy = h_box / 3.0
    x0 = g + ri_abs + (g * rl - g - ri_abs) / 7.0
    x1 = x0 + L
    y0 = -g - ri_abs
    y1 = y0

    if leg_type == 1:  # continuous
        for j in range(n_int_bins):
            lab = "" if (j == 0 and has_l and not inc_hi_low) else f"{Ag[j]:g}"
            y1 = y0 + h_box
            box = Polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], closed=True, facecolor=cor[j], edgecolor="k", linewidth=0.5, zorder=5)
            wr_ax.add_patch(box)
            handles.append(box)
            handles.append(wr_ax.text(x1 + L / 4.0, y0, lab, va="center", fontsize=8, zorder=10))
            y0 = y1
        if not (has_h and not inc_hi_low):
            handles.append(wr_ax.text(x1 + L / 4.0, y0, f"{Ag[-1]:g}", va="center", fontsize=8, zorder=10))
    elif leg_type == 2:  # separated boxes
        for j in range(n_int_bins):
            lab = f"{Ag[j]:g} - {Ag[j + 1]:g}"
            if j == 0 and has_l and not inc_hi_low:
                lab = f"<{Ag[1]:g}"
            if j == n_int_bins - 1 and has_h and not inc_hi_low:
                lab = f">={Ag[j]:g}"
            y1 = y0 + h_box
            box = Polygon([[x0, y0 + dy], [x1, y0 + dy], [x1, y1], [x0, y1]], closed=True, facecolor=cor[j], edgecolor="k", linewidth=0.5, zorder=5)
            wr_ax.add_patch(box)
            handles.append(box)
            handles.append(wr_ax.text(x1 + L / 4.0, (y0 + dy + y1) / 2.0, lab, va="center", fontsize=8, zorder=10))
            y0 = y1

    # Title and legend label
    handles.append(
        wr_ax.text(0.5 * (-g * rs + g * rl), 0.5 * (g + ri_abs + g * rs), tit_str, ha="center", zorder=10)
    )
    handles.append(
        wr_ax.text(x0, y1 + dy, leg_str, ha="left", va="bottom", zorder=10)
    )

    wr_ax.set_xlim(-rs * g, rl * g)
    wr_ax.set_ylim(-rs * g, rs * g)

    if on_axes is not None:
        _place_wr(on_axes, wr_ax, on_axes_x, on_axes_y, on_axes_r)

    return handles