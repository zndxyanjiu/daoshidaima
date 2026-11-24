import math
import numpy as np


def current1_from_data(X, Y, VCpCt, data, r):
    """
    Parameterized version of Current1 (from Current.m).
    Assumes `area` and `jensen` are imported/defined in scope.

    Parameters
    ----------
    X, Y : array-like, length 27
        Turbine coordinates.
    VCpCt : np.ndarray
        Wind speed / Cp / Ct lookup table.
    data : np.ndarray
        Column 0 is wind direction angles; column `r` (1-based `r+1` in MATLAB) is wind hours.
    r : int
        1-based wind-rose scenario index (selects column `r` in 0-based `data`).
    """
    FJ = 27
    X = np.asarray(X, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    VCpCt = np.asarray(VCpCt, dtype=float)
    data = np.asarray(data, dtype=float)

    x = np.concatenate([[0.0], X])
    y = np.concatenate([[0.0], Y])

    GSFX = data[:, r]         # MATLAB: data(:, r+1)
    the = data[:, 0].copy()   # MATLAB: data(:, 1)

    Ur = 35.0          # kV
    Vo = 9.0           # m/s
    R1 = 178.3 / 2.0
    R2 = 178.3 / 2.0   # Rotor radius (m), DTU-10MW
    h = 8760.0         # hr

    VV = np.zeros(FJ, dtype=float)
    PZ = 0.0
    Ir = np.zeros(FJ, dtype=float)

    the = np.where(the <= 270.0, 270.0 - the, 630.0 - the)

    for i1 in range(len(the)):
        t = GSFX[i1]
        Pz = 0.0
        for i in range(1, FJ + 1):
            Vs = 0.0
            for j in range(1, FJ + 1):
                if i != j:
                    S, r1 = area(x[j], y[j], x[i], y[i], the[i1], R1, R2)
                    v = jensen(R1, R2, r1, S, Vo, VCpCt)
                    Vs += (1.0 - (v / Vo)) ** 2

            VV[i - 1] = Vo * (1.0 - math.sqrt(Vs))
            rounded_v = math.floor(VV[i - 1] + 0.5)
            matches = np.flatnonzero(VCpCt[:, 0] == rounded_v)
            Cp = float(VCpCt[matches[0], 1])

            power = 0.5 * 1.205 * Cp * math.pi * (R2 ** 2) * (VV[i - 1] ** 3)
            Pz += power
            Ir[i - 1] += power / (math.sqrt(3.0) * Ur * 1000.0) * t  # Ah

        PZ += t * Pz  # Wh

    PZ1 = PZ / h  # W
    Ir = Ir / h   # A
    return PZ, Ir, PZ1