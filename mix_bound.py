"""Monotone one-register classification, including arithmetic before branches.

Each entry loads A from N. An entry must correctly handle all 99 x, even
if chosen based on the previous value. There are no other data registers.
On each path, at every comparison A is monotone (either direction) on
the incoming interval. Comparisons are ordinary two-way threshold splits
or three-way splits of that interval, with the same M used for both
conditional jumps. The two-way split may not leave a hole in the interval.
No reuse of an old M to distinguish merged x later is allowed outside its
classification block. Equal-first with an immediate second test is fine.

The logical path determines X. X can be emitted as soon as it is constant.
Y can be emitted in either physical order once X is determined. Stop the
logical path when Y has been produced and X is determined. An input cannot
affect later costs except through the next entry chosen by that input.

Unfold shared code into a tree, giving jumps between code blocks and
layout for free. This cannot increase dynamic cost. After a monotone
transform, the equal bucket of a comparison is a contiguous interval.
Inputs in it have the same A and M and the same control location, so
they must have the same still-needed answer. Any already printed X is
constant on this path. Consequently a middle bucket spans at most two
adjacent x with identical answers. A pair requires at least one transform
because A=x at input. Charge just this one to each member of the pair.
Their constant leaf outputs would otherwise have zero arithmetic charge.

For each leaf, collect ALL arithmetic along the root-to-leaf path, ignoring
comparisons. On that interval the resulting straight-line sequence must
compute Y. Its cost is at least the single-register optimum from optimize.
Charge that lower bound once per x, not once per comparison. This includes
pre-branch arithmetic without double charging common prefixes. Control
cost is separate: binary costs 2*w, ternary at least 3*w-largest_child.

This is not a bound for nonmonotone splits, general cross-input state,
or classifications retaining a second register such as a copy of x.
"""

from fractions import Fraction
from itertools import groupby
from math import isqrt

import numpy as np

from optimize import arithmetic


def monotone_bound(leaf_cost=None):
    # dp[l,h,z]: total for the interval, with z excluded from scoring only.
    # z=0 is the startup case. Every x is still required to be correct.
    dp = np.full((100, 100, 100), 30000, dtype=np.int32)
    z = np.arange(100)
    target = [isqrt(100*x) for x in range(100)]
    assert max(len(list(run)) for _, run in groupby(target[1:])) == 2
    for n in range(1, 100):
        for l in range(1, 101-n):
            h = l+n-1
            w = n - ((l <= z) & (z <= h))
            row = dp[l, h]
            if isqrt(l) == isqrt(h):
                length = len(arithmetic(l, h))-1 if leaf_cost is None else leaf_cost(l, h)
                row[:] = length*w
            if n >= 2:
                binary = dp[l, l:h]+dp[l+1:h+1, h]
                np.minimum(row, 2*w+binary.min(axis=0), out=row)
            for size in (1, 2):
                # Midpoint bucket [a,b] has one common output pair.
                a = np.arange(l+1, h+1-size)
                if size == 2:
                    a = np.array([i for i in a if target[i] == target[i+1]], dtype=int)
                if not len(a):
                    continue
                a = a[:, None]
                b = a+size-1
                left = a-l - ((l <= z) & (z < a))
                right = h-b - ((b < z) & (z <= h))
                middle = w-left-right
                largest = np.maximum(np.maximum(left, right), middle)
                costs = dp[l, a[:, 0]-1]+dp[b[:, 0]+1, h]+3*w-largest
                if size == 2:
                    costs += middle
                np.minimum(row, costs.min(axis=0), out=row)
    costs = dp[1, 99].tolist()
    return 297+costs[0], 297+Fraction(sum(costs), 99)


if __name__ == "__main__":
    fixed, adaptive = monotone_bound()
    print("Fixed monotone tree", fixed)
    print("Predecessor-selected monotone trees", adaptive, float(adaptive))
