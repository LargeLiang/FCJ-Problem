"""Relaxed leaf search with arbitrary, preloaded constant registers B and C.

Before the first instruction A=x. A register initially independent of x can
hold any constant for free. For length <=2 even allow x to survive after the
first arithmetic operation, and allow the use of ANY constant afterwards.
The relaxation gives a lower bound. Check all subintervals, not just bands.
"""
from functools import cache
from math import isqrt

import numpy as np

from optimize import arithmetic, LIMIT, Y, cold_sets, leaves, layout, emit


def trunc(a, b):
    return abs(a)//abs(b)*np.sign(a)*np.sign(b)


@cache
def transforms(k):
    x = np.arange(k*k, (k+1)**2, dtype=np.int64)[None, :]
    c = np.arange(-LIMIT, LIMIT+1, dtype=np.int64)[:, None]
    nz = c[c[:, 0] != 0]
    v = np.vstack([x+c, c-x, x*c, trunc(x, nz), trunc(c, x), x*x])
    return x, v


@cache
def bound(l, h):
    n = len(arithmetic(l, h))-1
    if n <= 1:
        return n
    k = isqrt(l)
    a, values = transforms(k)
    sl = slice(l-k*k, h-k*k+1)
    x = a[:, sl]
    v = values[:, sl]
    y = np.asarray(Y[l:h+1])
    v = v[(abs(v) <= LIMIT).all(axis=1)]

    def exact(m):
        return (m == y).all(axis=1).any()

    if exact(v):
        return 1
    if n == 2:
        return 2
    if any(exact(m) for m in (x+v, x-v, v-x, x*v, v*v, trunc(v, x))):
        return 2
    # Invert the constant-operand second operations at the final position.
    # Since y is nonconstant and nondecreasing, y[-1] > 0.
    u = v[:, -1:]
    for c, sign in ((y[-1]-u, 1), (y[-1]+u, -1)):
        if ((abs(c[:, 0]) <= LIMIT) & (sign*v+c == y).all(axis=1)).any():
            return 2
    if exact(v*(y[-1]//np.where(u == 0, 1, u))):
        return 2
    d = (abs(v)//(y+1)).max(axis=1, keepdims=True)+1
    if exact(trunc(v, d)*np.sign(u)):
        return 2
    w = v[(v != 0).all(axis=1)]
    if exact(trunc(x, w)):
        return 2
    # For trunc(c/w)=y, choose the smallest possible |c|.
    c = (y*abs(w)).max(axis=1, keepdims=True)*np.sign(w[:, -1:])
    if ((abs(c[:, 0]) <= LIMIT) & (trunc(c, w) == y).all(axis=1)).any():
        return 2
    return 3


def build_program():
    """Realize the 1143-line ideal tree and pay for the two numerators."""
    def leaf(a, b=None):
        return a, b if b else a, ()

    def split(*children):
        return min(c[0] for c in children), max(c[1] for c in children), children

    # In a three-way node, children are ordered first jump, equal, remainder.
    e = split(leaf(4, 8), leaf(3), leaf(1, 2))
    f = split(e, leaf(9), leaf(10, 15))
    a = split(f, split(leaf(16, 24), leaf(25)))
    b = split(leaf(37, 48), leaf(36), leaf(26, 35))
    c = split(split(leaf(49, 63), leaf(64, 80)), leaf(81, 99))
    tree = split(split(a, b), c)
    custom = {}
    for l, h, reg, num, offset in [(10, 15, "B", 192, 20), (37, 48, "C", 1386, 37)]:
        assert all(offset-num//x == Y[x] for x in range(l, h+1))
        custom[l, h] = [f"dvd to {reg} from A", f"add to {reg} from {offset}",
                        f"sgn to Y from {reg}", f"sgn to {reg} from -{num}"]
    cap, winner = 100, None
    for cold in cold_sets(sorted(leaves(tree)), 30):
        charge = sum(h-l+1 for l, h in cold)
        if charge >= cap:
            continue
        for initial in (1, 0):
            config = layout(tree, cold, initial, custom)
            if config and config[0]+2 <= 100 and charge+1-initial < cap:
                winner = tree, cold, initial, config
                cap = charge+1-initial
    assert winner
    code = "sgn to B from -192\nsgn to C from -1386\n" + emit(winner)
    return code, cap


def compare():
    changes = []
    for l in range(1, 100):
        for h in range(l, (isqrt(l)+1)**2):
            old, new = len(arithmetic(l, h))-1, bound(l, h)
            if old != new:
                changes.append((l, h, old, new))
    return changes


if __name__ == "__main__":
    print("Full bands:", [bound(k*k, k*(k+2)) for k in range(1, 10)])
    changes = compare()
    print("Changed interval count:", len(changes))
    from mix_bound import monotone_bound
    print("With free constants, middle bucket at most one equal-answer pair:", monotone_bound(bound))
    from stage7_verify import BASE, certify
    code, charge = build_program()
    (BASE/"reciprocal.fcj").write_text(code, encoding="utf-8")
    assert certify("reciprocal.fcj", "BC")[1] == 1143+18+2+charge
