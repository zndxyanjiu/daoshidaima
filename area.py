import math


def area(x1, y1, x2, y2, theta, R1, R2):
    """
    Calculate wake overlap area S and expanded wake radius r1 between two wind turbines.
    Assumes identical rotor areas, distinct positions, and no overlap on the same horizontal line
    (turbine 2 as reference, angle theta in degrees).

    Returns
    -------
    tuple of (float, float)
        (S, r1)
    """
    alpha = (270.0 - theta) * math.pi / 180.0

    # Match MATLAB's IEEE 754 division-by-zero behavior (atan(±Inf) = ±pi/2) when y1 == y2
    if y1 == y2:
        if x2 == x1:
            raise ValueError("Turbines cannot be at the same position (x1 == x2 and y1 == y2).")
        beita = math.copysign(math.pi / 2.0, x2 - x1)
    else:
        beita = math.atan((x2 - x1) / (y1 - y2))

    L = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
    d = L * abs(math.sin(alpha + beita))
    k = 0.04
    r1 = R1 + k * L * abs(math.cos(alpha + beita))

    if x2 == x1 and y2 > y1:
        gama = math.pi / 2.0
    elif x2 == x1 and y2 < y1:
        gama = 3.0 * math.pi / 2.0
    elif x2 < x1 and y2 == y1:
        gama = math.pi
    elif x2 > x1 and y2 == y1:
        gama = 0.0
    elif x2 > x1 and y2 > y1:
        gama = math.atan((y2 - y1) / (x2 - x1))
    elif x2 > x1 and y2 < y1:
        gama = math.atan((y2 - y1) / (x2 - x1)) + 2.0 * math.pi
    elif x2 < x1 and y2 > y1:
        gama = math.atan((y2 - y1) / (x2 - x1)) + math.pi
    elif x2 < x1 and y2 < y1:
        gama = math.atan((y2 - y1) / (x2 - x1)) + math.pi
    else:
        raise ValueError("Turbines cannot be at the same position (x1 == x2 and y1 == y2).")

    q = abs(gama - theta * math.pi / 180.0)

    if d >= r1 + R2 or q >= (math.pi / 2.0):
        S = 0.0
    elif d <= r1 - R2:
        S = math.pi * (R2 ** 2)
    else:
        cos_u = max(-1.0, min(1.0, (R2 ** 2 + d ** 2 - r1 ** 2) / (2.0 * R2 * d)))
        cos_v = max(-1.0, min(1.0, (r1 ** 2 + d ** 2 - R2 ** 2) / (2.0 * r1 * d)))
        u = 2.0 * math.acos(cos_u)
        v = 2.0 * math.acos(cos_v)
        h = 2.0 * R2 * abs(math.sin(u / 2.0))
        S1 = v * (r1 ** 2) / 2.0
        S2 = u * (R2 ** 2) / 2.0
        S = S1 + S2 - h * d / 2.0

    return S, r1
```[cite: 40]