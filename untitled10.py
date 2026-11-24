import numpy as np
import pandas as pd

# Assumes `current1`, `fit_ao`, and `zbest` (shape >= (4, 56)) are imported/defined in scope.


def run_untitled10(zbest):
    FJ = 27
    x = np.zeros(FJ + 1, dtype=float)
    y = np.zeros(FJ + 1, dtype=float)
    x[1 : FJ + 1] = pd.read_excel("桂山数据.xlsx", usecols="A", skiprows=1, nrows=FJ, header=None).iloc[:, 0].to_numpy(float)
    y[1 : FJ + 1] = pd.read_excel("桂山数据.xlsx", usecols="B", skiprows=1, nrows=FJ, header=None).iloc[:, 0].to_numpy(float)

    r = 0  # 0-based equivalent of MATLAB r = 1
    _, Ir, _ = current1()
    fitfp = np.zeros((4, 1), dtype=float)
    for j in range(4):
        _, _, fitfp[j, r], _, _, _, _, _ = fit_ao(zbest[j, :], Ir, x, y)
    return fitfp