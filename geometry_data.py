"""Paired above/below examples. Rasterized lines are targets, not inputs."""
import numpy as np


SIZE = 25

# Index by absolute endpoint gap; entries are the smaller endpoint heights.
# This fixed split gives each height 3 or 4 test partners and covers gaps
# 0..15 in both sets. The only gap-16 pair stays in training.
_TEST_LOW = (
    (5, 8, 11, 18), (7, 13, 16), (5, 8, 13), (10, 11, 16),
    (9, 14), (7, 14), (4, 12), (5, 9), (8, 9), (6, 11),
    (5,), (9,), (6,), (4,), (6,), (4,), (),
)


def dataset():
    """Return int64 rows (yA, yB, xC, yC, above), target lines and train cut."""
    endpoints = np.array([(a, b) for a in range(4, 21) for b in range(4, 21)],
                         dtype=np.int64)
    test = np.array([min(a, b) in _TEST_LOW[abs(a-b)] for a, b in endpoints])

    # Integer interpolation: ties round toward the larger screen y.
    width = SIZE - 1
    x = np.arange(SIZE, dtype=np.int64)
    a, b = endpoints.T
    targets = (a[:, None] * (width-x) + b[:, None] * x + width//2) // width

    # Shuffle whole (line, column, distance) blocks, never the two signs.
    blocks = np.indices((len(endpoints), width-1, 3), dtype=np.int64).reshape(3, -1).T
    held_out = test[blocks[:, 0]]
    train, check = blocks[~held_out], blocks[held_out]
    rng = np.random.default_rng(2531)
    rng.shuffle(train)
    rng.shuffle(check)
    line, column, distance = np.concatenate((train, check)).T
    line = np.repeat(line, 2)
    xc = np.repeat(column + 1, 2)
    d = distance + 1
    offset = np.column_stack((-d, d)).ravel()
    yc = targets[line, xc] + offset
    rows = np.column_stack((a[line], b[line], xc, yc, offset < 0))
    return rows, targets[line], 2 * len(train)
