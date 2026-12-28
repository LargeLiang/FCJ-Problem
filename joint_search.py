"""Joint synthesis of the biased remainder and its two FCJ programs.

Run from the repository root with 'python joint_search.py'. The script
checks the FCJ files without rewriting them. Requires NumPy for the
vectorized sieve. The six-parameter digit search uses integer arithmetic.
"""
from collections import Counter
from math import isqrt
from pathlib import Path
from typing import NamedTuple

import numpy as np

from affine_search import affine, short_forms
from rational_search import ALL, LIMIT
from stage7_verify import certify

ROOT = Path(__file__).resolve().parent


class Root(NamedTuple):
    """k = (x+v) // (c + m//(x+u))."""
    u: int
    m: int
    c: int
    v: int


class Tail(NamedTuple):
    """z = x+u-k*k and Y = trunc((a*z+b)/(d*k+z))."""
    u: int
    a: int
    b: int
    d: int


def roots():
    """All allowed parameters with m >= 0 and both divisors positive.

    For the change to output j, set P[j] = j*q(j^2)-j^2 and
    E[j] = j*q(j^2-1)-j^2, where q(x) = m//(x+u).
    The admissible interval is j*c + P[j] <= v <= j*c + E[j].
    The first band only contributes P[1], the last only E[10].
    """
    m = np.arange(LIMIT+1, dtype=np.int64)
    for u in range(LIMIT-99+1):
        # Positive D(99), representable D(1), and 9*D(81) <= LIMIT.
        lo = 1 - m//(99+u)
        hi = np.minimum(LIMIT-m//(1+u), LIMIT//9-m//(81+u))
        # Use two pairs of thresholds as a cheap necessary condition.
        for j, h in ((2, 5), (5, 9)):
            gap = h-j
            p_j = j*(m//(j*j+u))-j*j
            e_j = j*(m//(j*j-1+u))-j*j
            p_h = h*(m//(h*h+u))-h*h
            e_h = h*(m//(h*h-1+u))-h*h
            lo = np.maximum(lo, (p_j-e_h+gap-1)//gap)
            hi = np.minimum(hi, (e_j-p_h)//gap)
            if not np.any(lo <= hi):
                break
        for index in np.flatnonzero(lo <= hi):
            num = int(index)
            for c in range(int(lo[index]), int(hi[index])+1):
                # x+v increases and D(x) never increases. The endpoints
                # are therefore both necessary and sufficient in each band.
                lower = max(j*(c+num//(j*j+u))-j*j for j in range(1, 10))
                upper = min(j*(c+num//(j*j-1+u))-j*j for j in range(2, 11))
                for v in range(max(0, lower), min(LIMIT-99, upper)+1):
                    yield Root(u, num, c, v)


def tails():
    """Select the affine fractions that fit the five arithmetic slots."""
    for formula, u in short_forms(affine()):
        yield Tail(u, formula.a, formula.c-formula.a*u, formula.d)


def compatible(prefixes, endings):
    for p in prefixes:
        for tail in endings:
            if p.u == tail.u and abs(p.v-p.u) <= LIMIT:
                yield p, tail


def validate(prefixes, endings):
    """Pointwise check independent of the sieve, including every product."""
    for u, m, c, v in prefixes:
        assert 0 <= m <= LIMIT and abs(c) <= LIMIT and abs(u) <= LIMIT
        for x in ALL:
            q = m//(x+u)
            assert 1 <= q+c <= LIMIT and 1 <= x+u <= LIMIT
            assert max(abs(q), abs(v-u), x+v) <= LIMIT
            assert (x+v)//(q+c) == isqrt(x)
    for u, a, b, d in endings:
        assert max(abs(u), abs(a), abs(b), abs(d)) <= LIMIT
        for x in ALL:
            k = isqrt(x)
            z = x+u-k*k
            n, den = a*z+b, d*k+z
            assert max(abs(a*z), abs(n), d*k, den) <= LIMIT and den > 0
            assert (abs(n)//den)*(-1 if n < 0 else 1) == isqrt(100*x) % 10


def suffix(tail, reg):
    return f"""ply to {reg} from {tail.d}
add to {reg} from A
ply to A from {tail.a}
mns to A from {-tail.b}
dvd to A from {reg}
sgn to Y from A
go to 0
"""


def straight(root, tail):
    assert root.u == tail.u
    return f"""0 then
sgn to A from N
add to A from {root.u}
sgn to B from {root.m}
dvd to B from A
add to B from {root.c}
sgn to C from A
add to C from {root.v-root.u}
dvd to C from B
sgn to X from C

sgn to B from C
ply to B from C
mns to A from B
""" + suffix(tail, "C")


def descending(tail):
    return f"""0 then
sgn to A from N
mns to A from {100-tail.u}
sgn to B from 21
1 then
mns to B from 2
add to A from B
cmp to A from {tail.u}
small then go to 1
dvd to B from 2
sgn to X from B
""" + suffix(tail, "B")


if __name__ == "__main__":
    prefixes, endings = list(roots()), list(tails())
    validate(prefixes, endings)
    matches = list(compatible(prefixes, endings))
    print("Integer solutions:", len(prefixes), "by shift:", Counter(p.u for p in prefixes))
    print("Translated tails:", endings)
    print("Joint solutions:", len(matches))
    for p, t in matches:
        print(" ", p, t)
    p, t = min(matches, key=lambda pair: pair[0].m)
    for name, code in (("rational19.fcj", straight(p, t)), ("compact16.fcj", descending(t))):
        assert (ROOT/name).read_text(encoding="utf-8").split() == code.split()
        certify(name)
