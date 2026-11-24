import numpy as np


def fuzzyclassification(f, ind_1):
    """
    Fuzzy state classification with hysteresis persistence and cyclic priority S1 > S2 > S3 > S4 > S1.
    Assumes membership functions `s1`, `s2`, `s3`, `s4` are imported/defined in scope.
    Returns 1-based state index in {1, 2, 3, 4}.
    """
    queen = [1, 2, 3, 4]
    state = np.array([s1(f), s2(f), s3(f), s4(f)], dtype=float)

    nonzero_count = int(np.count_nonzero(state != 0))
    if nonzero_count == 1:
        return int(np.argmax(state)) + 1

    record = np.flatnonzero(state > 0) + 1  # 1-based active state indices
    if record.size >= 1 and record[0] == ind_1:
        return int(ind_1)
    if record.size >= 2 and record[1] == ind_1:
        return int(ind_1)

    for i in range(1, 5):
        j = (ind_1 + i) % 4
        if j == 0:
            j = 4
        q_val = queen[j - 1]
        if record.size >= 1 and q_val == record[0]:
            return int(record[0])
        if record.size >= 2 and q_val == record[1]:
            return int(record[1])

    return int(ind_1)