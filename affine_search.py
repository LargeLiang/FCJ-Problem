"""Exact search of the affine numerator and denominator in (r, k).

Normalize the denominator to be positive. The proof that its sign is
constant, and the argument about four linear instructions, are in
docs/affine-tails.md. No numerical fitting or third-party packages.
"""
from collections import Counter
from math import isqrt
from typing import NamedTuple

LIMIT = 1727
K_VALUES = (9, 1, 5, 2, 7, 3, 4, 6, 8)
DIGITS = {k: [isqrt(100*(k*k+r)) % 10 for r in range(2*k+1)] for k in K_VALUES}


class Formula(NamedTuple):
    """N=a*r+b*k+c, D=d*k+g*r+h."""
    a: int
    b: int
    c: int
    d: int
    g: int
    h: int


def lines(k, base, g):
    """Allowable values of N(k,r), in order of increasing r."""
    low, high = [], []
    for r, y in enumerate(DIGITS[k]):
        D = base+g*r
        if not 1 <= D <= LIMIT or y*D > LIMIT:
            return None
        low.append(y*D if y else 1-D)
        high.append(min(LIMIT, (y+1)*D-1))
    return low, high


def fit(rows):
    """Integer slopes and intercepts through vertical intervals (x, lo, hi)."""
    rows = sorted(rows)
    first, l0, h0 = rows[0]
    last, l1, h1 = rows[-1]
    gap = last-first
    assert gap > 0
    mn, mx = (l1-h0+gap-1)//gap, (h1-l0)//gap
    for i, (x, l, h) in enumerate(rows):
        for z, u, v in rows[:i]:
            mn = max(mn, (l-v+x-z-1)//(x-z))
            mx = min(mx, (h-u)//(x-z))
            if mn > mx:
                return
    for slope in range(mn, mx+1):
        start = max(l-slope*x for x,l,h in rows)
        stop = min(h-slope*x for x,l,h in rows)
        yield slope, start, stop


def affine():
    """Return (a,b,c,d,g,h) for N=a*r+b*k+c, D=d*k+g*r+h, D positive."""
    # D(9,0) in [1,1727] and D(9,18) in [1,191] bound g.
    for g in range((1-LIMIT+17)//18, (LIMIT//9-1)//18+1):
        for final in range(1, LIMIT//9+1):
            base = final-18*g
            ends = lines(9, base, g)
            if ends is None:
                continue
            low, high = ends
            for a, ln, hn in fit(list(zip(range(19), low, high))):
                # D(1,0)=base-8*d, and D(1,2)<=LIMIT/7.
                for d in range((base+2*g-LIMIT//7+7)//8, (base-1)//8+1):
                    h = base-9*d
                    rows = [(9,ln,hn)]
                    for k in K_VALUES[1:]:
                        ends = lines(k,d*k+h,g)
                        if ends is None:
                            break
                        low, high = ends
                        l = max(value-r*a for r,value in enumerate(low))
                        u = min(value-r*a for r,value in enumerate(high))
                        if l > u:
                            break
                        rows.append((k,l,u))
                    else:
                        for b, start, stop in fit(rows):
                            for c in range(start,stop+1):
                                yield Formula(a, b, c, d, g, h)


def short_forms(formulas, t=0):
    """Four affine updates from (r+t*k+u, k), followed by one division.

    The determinant argument requires one mixed row, one translation,
    and at least two constant multiplications. In the four-instruction
    case the numerator must depend on the first register alone.
    """
    assert t in (0, -1)
    for f in formulas:
        a, b, c, d, g, h = f
        entries = (a, b-a*t, g, d-g*t)
        assert a > 0 and g > 0 and d-g*t > 0
        assert c*g != a*h
        assert a*d-b*g > 3*max(map(abs, entries))
        if b != a*t:
            continue
        # No solution with both rows pure, or with the numerator constant
        # term divisible by a, survives the full-domain inequalities.
        assert c % a and g == 1 and t == 0
        u = h
        assert max(abs(a*u), abs(a*(18+u)), abs(c-a*u), 9*d) <= LIMIT
        yield f, u


def verify(formulas):
    """Recheck every point, including zero digits and signed truncation."""
    for a, b, c, d, g, h in formulas:
        for x in range(1, 100):
            k = isqrt(x)
            r = x-k*k
            num, den = a*r+b*k+c, d*k+g*r+h
            assert 1 <= den <= LIMIT and abs(num) <= LIMIT
            assert (abs(num)//den)*(-1 if num < 0 else 1) == isqrt(100*x) % 10


if __name__ == "__main__":
    formulas = list(affine())
    verify(formulas)
    print("Positive-denominator formulas:", len(formulas))
    print("By numerator coefficient of k:", dict(sorted(Counter(f.b for f in formulas).items())))
    print("By denominator coefficient of r:", dict(sorted(Counter(f.g for f in formulas).items())))
    determinants = [a*d-b*g for a,b,c,d,g,h in formulas]
    print("Determinant range:", min(determinants), max(determinants))
    print("From r+u, k:", list(short_forms(formulas)))
    print("From r-k+u, k:", list(short_forms(formulas, -1)))
