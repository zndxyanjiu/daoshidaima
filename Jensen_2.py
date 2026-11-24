import math
import numpy as np


def jensen(R1, R2, r1, S, Vo, VCpCt):
    """
    Calculate downstream wind speed V using the Jensen wake model (from Jensen_2.m).
    """
    VCpCt = np.asarray(VCpCt, dtype=float)
    Vo = math.floor(Vo + 0.5) if Vo >= 0 else math.ceil(Vo - 0.5)
    idx = np.flatnonzero(VCpCt[:, 0] == Vo)
    Ct = float(VCpCt[idx[0], 2])
    V = Vo - Vo * (1.0 - math.sqrt(1.0 - Ct)) * ((R1 / r1) ** 2) * (
        S / (math.pi * (R2 ** 2))
    )
    return V