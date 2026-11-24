import colorsys
import math
import warnings

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator
import numpy as np


def _parse_wr3_options(args, kwargs):
    opts = {}
    if len(args) == 1 and isinstance(args[0], dict):
        for k, v in args[0].items():
            opts[k.lower()] = v
    elif len(args) == 1 and isinstance(args[0], (list, tuple)):
        seq = args[0]
        if len(seq) % 2 != 0:
            raise ValueError("Inputs must be paired.")
        for i in range(0, len(seq), 2):
            opts[str(seq[i]).lower()] = seq[i + 1]
    elif len(args) % 2 == 0:
        for i in range(0, len(args), 2):
            opts[str(args[i]).lower()] = args[i + 1]
    else:
        raise ValueError("Inputs must be paired.")
    for k, v in kwargs.items():
        opts[k.lower()] = v
    return opts


def _resolve_wr3_cmap(colorfun, n_speeds, colors_arg, colormap_set):
    if colors_arg is not None and len(colors_arg) > 0:
        return np.asarray(colors_arg, dtype=float)
    if colormap_set:
        arr = np.asarray(colorfun, dtype=float)
        src = np.linspace(0, arr.shape[0] - 1, arr.shape[0])
        dst = np.linspace(0, arr.shape[0] - 1, n_speeds)
        return np.column_stack([np.interp(dst, src, arr[:, c]) for c in range(3)])

    name = str(colorfun)
    inv = name.startswith("inv")
    if inv:
        name = name[4:] if name.startswith("inv_") else name[3:]
    if name == "parula" and "parula" not in plt.colormaps():
        name = "viridis"

    base = plt.get_cmap(name)(np.linspace(0.0, 1.0, 256))[:, :3]
    idx = np.linspace(0, 255, n_speeds)
    out = np.column_stack([np.interp(idx, np.arange(256), base[:, c]) for c in range(3)])
    return np.flipud(out) if inv else out


def wind_rose_3(direction, speed, *args, **kwargs):
    """
    Standalone Python conversion of `WindRose_3.m` (2021-04-20 release).
    Returns 5-tuple: `(figure_handle, count, speeds, directions, Table)`.
    """
    direction = np.asarray(direction, dtype=float)
    speed = np.asarray(speed, dtype=float)
    if direction.shape != speed.shape:
        raise ValueError("Speed and Direction must be the same size.")

    opts = _parse_wr3_options(args, kwargs)

    centered_in_0 = opts.get("centeredin0", True)
    ndirections = int(opts.get("ndirections", 36))
    freq_round = opts.get("freqround", 1.0)
    n_freq = int(opts.get("nfreq", 5))
    speed_round = opts.get("speedround", None)
    n_speeds = opts.get("nspeeds", None)
    circlemax = opts.get("maxfrequency", None)
    freq_label_angle = opts.get("freqlabelangle", None)
    title_string = opts.get("titlestring", "Wind Rose")
    lab_legend = opts.get("lablegend", "Wind Speeds in m/s")
    height = opts.get("height", 600)
    width = opts.get("width", 600)
    figcolor = opts.get("figcolor", "w")
    text_color = opts.get("textcolor", "k")
    title_font_weight = opts.get("titlefontweight", "bold")
    legend_variable = opts.get("legendvariable", "W_S")
    min_radius = float(opts.get("min_radius", 1.0 / 15.0))
    legend_type = int(opts.get("legendtype", 2))
    colors_arg = opts.get("colors", None)
    inverse = bool(opts.get("inverse", False))
    vwinds = opts.get("vwinds", None)
    scalefactor = float(opts.get("scalefactor", 1.0))
    axs = opts.get("axes", None)
    consider_zero_neg = bool(opts.get("zeroandnegative", False))
    title_font_name = opts.get("titlefontname", "Helvetica")
    text_font_name = opts.get("textfontname", "Helvetica")
    legend_font_name = opts.get("legendfontname", "Helvetica")

    colorfun = opts.get("cmap", "parula")
    colormap_set = not isinstance(colorfun, str)

    if ("anglenorth" in opts) != ("angleeast" in opts):
        raise ValueError("Reference angles need to be specified for both AngleEast and AngleNorth.")
    ref_n = float(opts.get("anglenorth", 90.0))
    ref_e = float(opts.get("angleeast", 0.0))
    if abs(ref_n - ref_e) != 90.0:
        raise ValueError("The angles specified for north and east must differ by 90 degrees.")

    labels_opt = opts.get("labels", None)
    lots_of_labels = False
    n_grid_radius = int(opts.get("radialgridnumber", 12))
    if labels_opt is not None:
        if isinstance(labels_opt, str):
            lots_of_labels = True
            label = [labels_opt] if labels_opt else []
        elif len(labels_opt) == 4:
            label = {"N": labels_opt[0], "E": labels_opt[1], "S": labels_opt[2], "W": labels_opt[3]}
        else:
            lots_of_labels = True
            label = list(labels_opt)
            if "radialgridnumber" not in opts:
                n_grid_radius = len(label)
    else:
        label = {
            "N": opts.get("labelnorth", "N"),
            "E": opts.get("labeleast", "E"),
            "S": opts.get("labelsouth", "S"),
            "W": opts.get("labelwest", "W"),
        }

    radial_grid_color = opts.get("radialgridcolor", opts.get("gridcolor", "k"))
    circular_grid_color = opts.get("circulargridcolor", opts.get("gridcolor", "k"))
    radial_grid_style = opts.get("radialgridstyle", opts.get("gridstyle", "-"))
    circular_grid_style = opts.get("circulargridstyle", opts.get("gridstyle", "-"))
    radial_grid_width = opts.get("radialgridwidth", opts.get("gridwidth", 0.5))
    circular_grid_width = opts.get("circulargridwidth", opts.get("gridwidth", 0.5))
    radial_grid_alpha = opts.get("radialgridalpha", opts.get("gridalpha", 0.3))
    circular_grid_alpha = opts.get("circulargridalpha", opts.get("gridalpha", 0.3))

    xy_set = any(k in opts for k in ("x", "y", "centerlocation"))
    if "centerlocation" in opts:
        center_x, center_y = float(opts["centerlocation"][0]), float(opts["centerlocation"][1])
    else:
        center_x, center_y = float(opts.get("x", 0.0)), float(opts.get("y", 0.0))

    if vwinds is not None:
        vwinds = np.unique(np.asarray(vwinds, dtype=float).ravel())
        n_speeds = len(vwinds)

    if inverse:
        if isinstance(colorfun, str):
            colorfun = f"inv{colorfun}" if not colorfun.startswith("inv") else colorfun[3:]
        if colors_arg is not None:
            colors_arg = np.flipud(np.asarray(colors_arg, dtype=float))

    speed = speed.ravel()
    direction = direction.ravel()
    num_elements = direction.size
    dir_conv = np.mod((ref_n - direction) / (ref_n - ref_e) * 90.0, 360.0)
    if not consider_zero_neg:
        valid = speed > 0.0
        dir_conv = dir_conv[valid]
        speed = speed[valid]

    # Bin directions
    N = np.linspace(0.0, 360.0, ndirections + 1)[:-1]
    n = 180.0 / ndirections
    if not centered_in_0:
        N = N + n

    # Bin intensities (WindRose_3.m retains full ytick range)
    if vwinds is None:
        if speed_round is not None:
            if n_speeds is None:
                n_speeds = 6
            vmax = math.ceil(float(np.max(speed)) / speed_round) * speed_round if speed.size else speed_round
            if vmax == 0.0:
                vmax = speed_round
            vwinds = np.linspace(0.0, vmax, n_speeds)
        else:
            locator = MaxNLocator(nbins=7)
            ticks = locator.tick_values(float(np.min(speed)) if speed.size else 0.0, float(np.max(speed)) if speed.size else 1.0)
            vwinds = ticks[ticks >= 0.0] if not consider_zero_neg else ticks
            if n_speeds is not None:
                vwinds = np.linspace(float(np.min(vwinds)), float(np.max(vwinds)), int(n_speeds))

    # Cumulative histogram per direction
    count = np.zeros((len(N), len(vwinds)), dtype=float)
    upper_edges = np.append(vwinds[1:], np.inf)
    for i, center in enumerate(N):
        d1 = (center - n) % 360.0
        d2 = center + n
        cond = ((dir_conv >= d1) | (dir_conv < d2)) if d1 > d2 else ((dir_conv >= d1) & (dir_conv < d2))
        spd_in = speed[cond]
        counter = np.array([np.sum((spd_in >= lo) & (spd_in < hi)) for lo, hi in zip(vwinds, upper_edges)], dtype=float)
        count[i, :] = np.cumsum(counter)
    count = count / num_elements * 100.0

    # Frequency label angle
    ruler = False
    if isinstance(freq_label_angle, str):
        fla = freq_label_angle.lower()
        if fla == "auto":
            freq_label_angle = 90.0 - N[int(np.argmin(count[:, -1]))]
        elif fla == "none":
            freq_label_angle = np.nan
        elif fla in ("ruler", "rulerright"):
            ruler = "right"
            freq_label_angle = None
        elif fla == "rulerleft":
            ruler = "left"
            freq_label_angle = None

    if circlemax is None:
        circlemax = math.ceil(float(np.max(count)) / freq_round) * freq_round if count.size else freq_round
        if circlemax == 0.0:
            circlemax = freq_round

    circles = np.linspace(0.0, circlemax, n_freq + 1)[1:]
    min_radius_abs = min_radius * circlemax
    radius = circles + min_radius_abs
    radiusmax = circlemax + min_radius_abs
    escala = scalefactor / radiusmax

    is_axis_empty = axs is None
    if not xy_set:
        if is_axis_empty:
            figure_handle, axs = plt.subplots(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor=figcolor)
        else:
            figure_handle = axs.figure
    else:
        axs = plt.gca() if axs is None else axs
        figure_handle = axs.figure
    axs.set_facecolor(figcolor)

    color_rgb = _resolve_wr3_cmap(colorfun, len(vwinds), colors_arg, colormap_set)
    plot_count = count.copy()
    if inverse:
        non_cum = np.column_stack([plot_count[:, 0], np.diff(plot_count, axis=1)])
        plot_count = np.cumsum(np.fliplr(non_cum), axis=1)

    # Draw patches
    legend_handles = [None] * len(vwinds)
    for i in range(len(N)):
        for j in range(len(vwinds) - 1, -1, -1):
            r0 = (plot_count[i, j - 1] if j > 0 else 0.0) + min_radius_abs
            r1 = plot_count[i, j] + min_radius_abs
            alpha_rad = np.deg2rad(np.linspace(-n, n, 100) + N[i])
            xp = np.concatenate([r0 * np.sin(alpha_rad[::-1]), r1 * np.sin(alpha_rad)]) * escala + center_x
            yp = np.concatenate([r0 * np.cos(alpha_rad[::-1]), r1 * np.cos(alpha_rad)]) * escala + center_y

            fc = color_rgb[j]
            h_c, s_c, v_c = colorsys.rgb_to_hsv(*fc)
            ec = colorsys.hsv_to_rgb(h_c, s_c, v_c * 0.7)
            poly = Polygon(np.column_stack([xp, yp]), closed=True, facecolor=fc, edgecolor=ec, linewidth=0.8, zorder=2)
            axs.add_patch(poly)
            if legend_handles[j] is None:
                legend_handles[j] = poly

    # Circular and radial grid (radial angles start at 0 deg as in WindRose_3.m)
    theta_c = np.linspace(0.0, 2.0 * np.pi, 401)
    cx, cy = np.cos(theta_c), np.sin(theta_c)
    for r_c in radius[:-1]:
        axs.plot(cx * r_c * escala + center_x, cy * r_c * escala + center_y, linestyle=circular_grid_style, color=circular_grid_color, linewidth=circular_grid_width, alpha=circular_grid_alpha, zorder=3)
    axs.plot(cx * radiusmax * escala + center_x, cy * radiusmax * escala + center_y, "-", color=circular_grid_color, linewidth=circular_grid_width, zorder=3)

    axis_angles = np.linspace(0.0, 360.0, n_grid_radius + 1)[:-1]
    r_pair = np.array([min_radius_abs, radiusmax]) * escala
    for ang in axis_angles:
        rad = math.radians(ang)
        axs.plot(r_pair * math.cos(rad) + center_x, r_pair * math.sin(rad) + center_y, linestyle=radial_grid_style, color=radial_grid_color, linewidth=radial_grid_width, alpha=radial_grid_alpha, zorder=3)

    # Frequency labels
    if freq_label_angle is not None and not np.isnan(freq_label_angle):
        s_a, c_a = math.sin(math.radians(freq_label_angle)), math.cos(math.radians(freq_label_angle))
        ha = "left" if c_a > 0 else ("right" if c_a < 0 else "center")
        va = "bottom" if s_a > 0 else ("top" if s_a < 0 else "center")
        for c_val, r_val in zip(circles, radius):
            axs.text(r_val * c_a * escala + center_x, r_val * s_a * escala + center_y, f"{c_val:g}%", ha=ha, va=va, color=text_color, fontname=text_font_name, zorder=6)
        if min_radius_abs > 0:
            ha0 = "right" if c_a > 0 else ("left" if c_a < 0 else "center")
            va0 = "top" if s_a > 0 else ("bottom" if s_a < 0 else "center")
            axs.text(min_radius_abs * c_a * escala + center_x, min_radius_abs * s_a * escala + center_y, "0%", ha=ha0, va=va0, color=text_color, fontname=text_font_name, zorder=6)

    # Ruler
    if ruler:
        k_dir = -1.0 if ruler == "left" else 1.0
        circle_lab = np.concatenate([[0.0], circles])
        circle_pos = np.concatenate([[min_radius_abs], radius]) * escala
        max_cp = float(np.max(circle_pos))
        axs.plot(k_dir * np.array([np.min(circle_pos), max_cp]) + center_x, [center_y, center_y], "k", zorder=6)
        for idx_r, (lab_v, pos_v) in enumerate(zip(circle_lab, circle_pos)):
            axs.plot([k_dir * pos_v + center_x] * 2, [center_y, center_y + 0.05 * max_cp], "-k", zorder=6)
            if idx_r > 0:
                mid_p = 0.5 * (circle_pos[idx_r - 1] + pos_v)
                axs.plot([k_dir * mid_p + center_x] * 2, [center_y, center_y + 0.025 * max_cp], "-k", zorder=6)
            axs.text(k_dir * pos_v + center_x, center_y + 0.05 * max_cp, f"{lab_v:g}%", ha="center", va="bottom", zorder=6)

    # Cardinal labels
    if not lots_of_labels and isinstance(label, dict):
        axs.text(radiusmax * escala + center_x, center_y, f" {label['E']}", ha="left", va="center", color=text_color, fontname=text_font_name, zorder=6)
        axs.text(-radiusmax * escala + center_x, center_y, f"{label['W']} ", ha="right", va="center", color=text_color, fontname=text_font_name, zorder=6)
        axs.text(center_x, radiusmax * escala + center_y, label["N"], ha="center", va="bottom", color=text_color, fontname=text_font_name, zorder=6)
        axs.text(center_x, -radiusmax * escala + center_y, label["S"], ha="center", va="top", color=text_color, fontname=text_font_name, zorder=6)
    elif label:
        angles = np.linspace(0.0, 2.0 * np.pi, len(label) + 1)[:-1]
        for ang_rad, txt in zip(angles, label):
            if not txt:
                continue
            lx, ly = math.sin(ang_rad), math.cos(ang_rad)
            ha = "left" if lx > 1e-5 else ("right" if lx < -1e-5 else "center")
            va = "bottom" if ly > 1e-5 else ("top" if ly < -1e-5 else "center")
            axs.text(abs(radiusmax) * lx * escala + center_x, abs(radiusmax) * ly * escala + center_y, txt, ha=ha, va=va, color=text_color, fontname=text_font_name, zorder=6)

    axs.set_aspect("equal", adjustable="box")
    if not xy_set:
        axs.axis("off")
        axs.set_xlim(-1.25, 1.25)
        axs.set_ylim(-1.25, 1.25)

    title_txt = "\n".join(title_string) if isinstance(title_string, (list, tuple)) else str(title_string)
    axs.set_title(title_txt, color=text_color, fontweight=title_font_weight, fontname=title_font_name, pad=15)

    if legend_type == 2:
        order_idx = range(len(vwinds) - 1, -1, -1) if inverse else range(len(vwinds))
        labels_leg, handles_leg = [], []
        for j in reversed(list(order_idx)):
            if j == len(vwinds) - 1:
                s_txt = rf"${legend_variable} \geq {vwinds[j]:g}$"
            else:
                op = "<" if vwinds[j] == 0 else r"\leq"
                s_txt = rf"${vwinds[j]:g} {op} {legend_variable} < {vwinds[j + 1]:g}$"
            labels_leg.append(s_txt)
            handles_leg.append(legend_handles[j])
        leg = axs.legend(handles_leg, labels_leg, title=lab_legend, loc="upper left", frameon=False, prop={"family": legend_font_name})
        for txt in leg.get_texts():
            txt.set_color(text_color)
        if leg.get_title():
            leg.get_title().set_color(text_color)
    elif legend_type == 1:
        cmap_cb = LinearSegmentedColormap.from_list("wr3_cb", color_rgb, N=256)
        sm = cm.ScalarMappable(cmap=cmap_cb, norm=plt.Normalize(vmin=float(vwinds[0]), vmax=float(vwinds[-1])))
        sm.set_array([])
        cb = figure_handle.colorbar(sm, ax=axs, ticks=vwinds)
        cb.set_label(lab_legend)

    # Outputs
    count_out = np.column_stack([count[:, 0], np.diff(count, axis=1)])
    speeds_out = np.asarray(vwinds, dtype=float)
    directions_out = np.mod(ref_n - N / 90.0 * (ref_n - ref_e), 360.0)
    ord_d = np.argsort(directions_out, kind="stable")
    directions_out = directions_out[ord_d]
    count_out = count_out[ord_d, :]

    edges = np.append(speeds_out, np.inf)
    wspeeds = [f"{'(' if edges[i] == 0 else '['}{edges[i]:g} , {edges[i + 1]:g})" for i in range(len(speeds_out))]
    wdirs = [f"[{(d - n) % 360.0:g} , {d + n:g})" for d in directions_out]
    wind_zero_freq = 100.0 - float(np.sum(count_out))
    if wind_zero_freq / 100.0 <= np.finfo(float).eps:
        wind_zero_freq = 0.0

    table = [
        ["Frequencies (%)", "", "Wind Speed Interval"] + [""] * len(wspeeds),
        ["Direction Interval (°)", "Avg. Direction"] + wspeeds + ["TOTAL"],
    ]
    for idx in range(len(directions_out)):
        table.append([wdirs[idx], float(directions_out[idx])] + [float(v) for v in count_out[idx, :]] + [float(np.sum(count_out[idx, :]))])
    table.append(["[0 , 360)", "TOTAL"] + [float(v) for v in np.sum(count_out, axis=0)] + [float(np.sum(count_out))])
    table.append(["No Direction", "Wind Speed = 0"] + [""] * len(wspeeds) + [wind_zero_freq])

    return figure_handle, count_out, speeds_out, directions_out, table