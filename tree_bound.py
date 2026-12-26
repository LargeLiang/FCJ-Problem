"""Lower bound for interval trees with a different tree per predecessor.

Entry z=0 is the first draw. For z>0 the draw cannot equal z, although
each selected tree must be valid even on z. Startup and layout are free.
"""

from fractions import Fraction
from math import isqrt

import numpy as np

from optimize import arithmetic, best


def oracle():
    # Axis 0 = lower endpoint, axis 1 = upper endpoint, axis 2 = predecessor.
    dp = np.full((100, 100, 100), 30000, dtype=np.int32)
    z = np.arange(100)
    for n in range(1, 100):
        for l in range(1, 101-n):
            h = l+n-1
            w = n - ((l <= z) & (z <= h))
            row = dp[l, h]
            if isqrt(l) == isqrt(h):
                row[:] = (len(arithmetic(l, h))-1)*w
            if n >= 2:
                binary = dp[l, l:h]+dp[l+1:h+1, h]
                np.minimum(row, 2*w+binary.min(axis=0), out=row)
            if n >= 3:
                t = np.arange(l+1, h)[:, None]
                # The first jump goes to the larger of the two outer intervals.
                a = t-l+1 - ((l <= z) & (z <= t))
                b = h-t+1 - ((t <= z) & (z <= h))
                three = dp[l, l:h-1]+dp[l+2:h+1, h]+np.minimum(a, b)
                np.minimum(row, 2*w+three.min(axis=0), out=row)
    return dp[1, 99].tolist()


if __name__ == "__main__":
    costs = oracle()
    assert costs[0] == best(1, 99)
    print("One universal tree, no layout cost:", 297+costs[0])
    print("Universal trees selected by preceding input, no layout cost:",
          297 + Fraction(sum(costs), 99))
