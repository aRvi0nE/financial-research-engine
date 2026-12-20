"""Find robust rectangular regions on a tested two-parameter grid.

No price, signal or trading assumptions. Rows and columns must represent
ordered parameter values. Missing or unsuccessful tests are False.
"""
import numpy as np


def rectangular_plateaus(passed, min_points=3):
    """Return all inclusion-maximal all-True rectangles (inclusive bounds).

    Each rectangle needs at least min_points consecutive values on BOTH
    axes. Overlapping maximal rectangles may occur; no ranking by test score.
    """
    mask = np.asarray(passed, dtype=bool)
    if mask.ndim != 2 or not isinstance(min_points, int) or min_points < 2:
        raise ValueError("Expected a two-dimensional grid and min_points >= 2.")
    nr, nc = mask.shape
    candidates = []
    for r0 in range(nr - min_points + 1):
        for r1 in range(r0 + min_points - 1, nr):
            for c0 in range(nc - min_points + 1):
                for c1 in range(c0 + min_points - 1, nc):
                    if mask[r0:r1+1, c0:c1+1].all():
                        candidates.append((r0, r1, c0, c1))
    return [a for a in candidates if not any(
        b != a and b[0] <= a[0] and b[1] >= a[1]
        and b[2] <= a[2] and b[3] >= a[3] for b in candidates)]


def midpoint_index(values, first, last):
    """Tested value closest to the arithmetic midpoint; ties prefer larger."""
    mid = (values[first] + values[last]) / 2
    return min(range(first, last+1), key=lambda i: (abs(values[i]-mid), -values[i]))
