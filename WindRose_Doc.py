import matplotlib.pyplot as plt
import numpy as np

# Assumes `wind_random_distrib_3` (from `WindRandomDistrib_3.m`) and
# `wind_rose_3` (from `WindRose_3.m`) are imported/defined in scope.


def _matlab_round(val):
    """Round half away from zero to match MATLAB's round()."""
    return np.sign(val) * np.floor(np.abs(val) + 0.5)


def run_windrose_doc_3():
    """
    Complete Python conversion of `WindRose_Doc_3.m` demonstrating all WindRose options.
    """
    # DATA
    np.random.seed(31081987)
    spd, d = wind_random_distrib_3(8760, 21.15)

    # SIMPLE USAGE
    figure_handle, count, speeds, directions, Table = wind_rose_3(d, spd)

    # REFERENCE ANGLES - 'AngleNorth' and 'AngleEast'
    wind_rose_3(d, spd, AngleNorth=0, AngleEast=90)
    wind_rose_3(d, spd, AngleNorth=180, AngleEast=270)

    # FREQUENCY LABELS - 'FreqLabelAngle'
    wind_rose_3(d, spd, FreqLabelAngle=60)
    wind_rose_3(d, spd, FreqLabelAngle="auto")
    wind_rose_3(d, spd, FreqLabelAngle="none")
    wind_rose_3(d, spd, FreqLabelAngle="ruler")

    # NUMBER OF DIRECTIONS - 'nDirections'
    wind_rose_3(d, spd, nDirections=8)
    wind_rose_3(
        d,
        spd,
        nDirections=8,
        labels=["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
    )

    # BIN ALIGNMENT - 'CenteredIn0'
    wind_rose_3(d, spd, nDirections=8, CenteredIn0=False)

    # SPEED/INTENSITY RANGES NUMBER - 'nSpeeds'
    wind_rose_3(d, spd, nSpeeds=4)

    # SPEED/INTENSITY RANGES VALUES - 'vWinds'
    wind_rose_3(d, spd, vWinds=[0, 0.5, 1, 1.2, 2, 5])

    # ROUND MAXIMUM SPEED/INTENSITY - 'SpeedRound'
    wind_rose_3(d, spd, SpeedRound=40, nSpeeds=6)

    # MAXIMUM FREQUENCY - 'MaxFrequency'
    wind_rose_3(d, spd, MaxFrequency=6, FreqLabelAngle="auto")

    # FREQUENCY/CIRCULAR GRID LINES - 'nFreq'
    wind_rose_3(d, spd, nFreq=10, FreqLabelAngle=90)

    # RADIAL GRID NUMBER OF DIVISIONS - 'radialGridNumber'
    wind_rose_3(d, spd, radialgridnumber=24)

    # ROUND MAXIMUM FREQUENCY VALUE - 'FreqRound'
    wind_rose_3(d, spd, FreqRound=2, FreqLabelAngle=45)

    # LOWEST SPEED BIN OUTSIDE - 'inverse'
    wind_rose_3(d, spd, inverse=True)

    # TITLE, LEGEND LABEL AND LEGEND MAGNITUDE (+ NEGATIVE AND ZERO VALUES)
    d_r = np.linspace(0.0, 350.0, 36)
    intensity = 3.0 * np.sin(np.deg2rad(-d_r)) + 3.5
    intensity = intensity / np.max(intensity)
    DIR_list = []
    INT_list = []
    for val_d, val_i in zip(d_r, intensity):
        reps = int(_matlab_round(100.0 * val_i))
        DIR_list.append(np.full(reps, val_d, dtype=float))
        INT_list.append(np.full(reps, 100.0 * val_i - 130.0, dtype=float))
    DIR = np.concatenate(DIR_list)
    INT = np.concatenate(INT_list)

    wind_rose_3(
        DIR,
        INT,
        TitleString=["COMTREND R252a", ""],
        LabLegend="Signal strength in dBm",
        LegendVariable="I_0",
        zeroAndNegative=True,
    )

    # MINIMUM RADIUS - 'min_radius'
    wind_rose_3(d, spd, Min_Radius=0, TitleString="Min Radius = 0")
    wind_rose_3(d, spd, min_radius=0.5, TitleString="Min Radius = 0.5")
    wind_rose_3(d, spd, min_radius=9, TitleString="Min Radius = 9")

    # COLORMAP - 'cMap'
    wind_rose_3(d, spd, cMap="invcopper")
    wind_rose_3(d, spd, cMap="magma")
    wind_rose_3(d, spd, cMap="invmagma")

    mycolormap = np.array(
        [[0, 0, 1], [0, 1, 1], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
        dtype=float,
    )
    wind_rose_3(d, spd, cMap=mycolormap)

    # COLORS - 'colors' + 'nSpeeds'
    wind_rose_3(d, spd, nSpeeds=5, colors=mycolormap)
    wind_rose_3(d, spd, nSpeeds=5, cMap=mycolormap)

    mycolormap_bone = plt.get_cmap("bone")(np.linspace(0.0, 1.0, 5))[:, :3]
    mycolormap_bone[2, :] = [1.0, 0.0, 0.0]
    wind_rose_3(d, spd, nSpeeds=5, colors=mycolormap_bone)

    # LEGEND - 'LegendType'
    wind_rose_3(d, spd, LegendType=1)

    # FIGURE SIZE - 'width' and 'height'
    wind_rose_3(d, spd, height=256, width=512)

    # SCALE FACTOR - 'scalefactor'
    wind_rose_3(d, spd, scalefactor=0.5)

    # FIGURE, TEXT AND GRID COLORS
    wind_rose_3(d, spd, figColor="k", textColor=[1, 1, 0.5], gridColor="w")

    # AXIS LABELS - 'labels'
    wind_rose_3(
        d,
        spd,
        labelNorth="North",
        labelSouth="South",
        labelEast="East",
        labelWest="West",
    )
    wind_rose_3(
        d,
        spd,
        labels=["North (90°)", "East (0°)", "South (270°)", "West (180°)"],
    )
    wind_rose_3(
        d,
        spd,
        labels=[
            "N",
            "",
            "This is North-East",
            "ENE",
            "E",
            "ESE",
            "SE - Note!",
            "SSE",
            "S",
            "SSW",
            "This is not North-East",
            "WSW",
            "W",
            "",
            "NW",
            "NNW",
        ],
    )

    # GRID LINE STYLES
    Options1 = {
        "gridstyle": ":",
        "gridcolor": "b",
        "gridwidth": 2,
        "gridalpha": 0.5,
    }
    wind_rose_3(d, spd, Options1)

    Options2 = {
        "radialgridstyle": "-.",
        "circulargridstyle": "--",
        "radialgridcolor": "r",
        "circulargridcolor": [0, 0.7, 0],
        "radialgridwidth": 1,
        "circulargridwidth": 2,
        "radialgridalpha": 0.75,
        "circulargridalpha": 0.25,
    }
    wind_rose_3(d, spd, Options2)

    # SUBPLOT - 'axes'
    np.random.seed(22081983)
    spd2, dir2 = wind_random_distrib_3(8760, 20)
    np.random.seed(2062020)
    spd3, dir3 = wind_random_distrib_3(8760, 20)

    Options = {
        "anglenorth": 0,
        "angleeast": 90,
        "labels": ["N (0°)", "E (90°)", "S (180°)", "W (270°)"],
        "freqlabelangle": 45,
        "legendtype": 0,
    }

    fig_sub = plt.figure(figsize=(12, 9))
    ax_sub1 = fig_sub.add_subplot(2, 2, 1)
    wind_rose_3(d, spd, {**Options, "axes": ax_sub1, "cmap": "jet"})

    ax_sub2 = fig_sub.add_subplot(2, 2, 2)
    wind_rose_3(dir2, spd2, {**Options, "axes": ax_sub2, "cmap": "parula"})

    ax_sub3 = fig_sub.add_subplot(2, 2, 3)
    wind_rose_3(dir3, spd3, {**Options, "axes": ax_sub3, "cmap": "invbone"})

    # TEXT FONT FACE
    Options4 = {
        "textfontname": "Arial Black",
        "titlefontname": "Courier New",
        "legendfontname": "Calibri Light",
        "cmap": "spring",
    }
    wind_rose_3(d, spd, Options4)

    # TITLE FONT WEIGHT
    wind_rose_3(d, spd, TitleFontWeight="demi")

    # PLOT WINDROSES IN CURRENT AXIS GIVEN X, Y COORDINATES
    fig_xy, ax_xy = plt.subplots(figsize=(12, 8))
    Options5 = {
        "freqlabelangle": "auto",
        "nfreq": 1,
        "labels": "",
        "radialgridnumber": 12,
        "axes": ax_xy,
    }

    wind_rose_3(d, spd, {**Options5, "X": 5, "Y": 6})
    wind_rose_3(d, spd, {**Options5, "X": -1, "Y": -2, "scalefactor": 2})
    wind_rose_3(d, spd, {**Options5, "X": 4, "Y": 1, "scalefactor": 0.75})

    ax_xy.grid(True)
    ax_xy.set_facecolor(fig_xy.get_facecolor())
    ax_xy.set_ylim(-5, 8)
    for spine in ax_xy.spines.values():
        spine.set_visible(True)

    # PLOT EXTRA STUFF ON AN EXISTING WINDROSE
    fig_extra, _, _, _, _ = wind_rose_3(d, spd, {"freqlabelangle": "auto"})
    ax_extra = fig_extra.axes[0]

    x_line = np.linspace(0.0, 1.0, 150) * 2.0 - 1.0
    y_line = np.cos((x_line + 1.0) * 2.0 * np.pi)
    ax_extra.plot(x_line, y_line, "k", linewidth=3, label="_nolegend_")

    ax_extra.quiver(
        0.0,
        0.0,
        0.6084,
        -0.4987,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="r",
        linewidth=3,
        label="VECTOR!",
    )
    ax_extra.legend(loc="upper left", frameon=False)

    plt.show()


if __name__ == "__main__":
    run_windrose_doc_3()