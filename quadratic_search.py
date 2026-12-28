"""Allow k*k in both parts of the fraction, after preserving k.

See docs/reusing-divisor.md for the coefficient argument. All inequalities
are integer inequalities. No restrictions on the signs in the first
eight bands are used to generate the candidates.
"""
from collections import Counter
from math import isqrt
from typing import NamedTuple

from affine_search import DIGITS, K_VALUES, LIMIT, affine, fit, lines


class Quadratic(NamedTuple):
    """N=a*r+b*k+c+e*k*k, D=d*k+g*r+h+f*k*k."""
    a: int
    b: int
    c: int
    d: int
    g: int
    h: int
    e: int
    f: int


def ninth_band():
    """For (a,g), map D(9,0) to possible intervals of N(9,0)."""
    table = {}
    for g in range((1-LIMIT+17)//18, (LIMIT//9-1)//18+1):
        for final in range(1, LIMIT//9+1):
            base = final-18*g
            ends = lines(9, base, g)
            if ends is None:
                continue
            for a, low, high in fit(list(zip(range(19), *ends))):
                table.setdefault((a,g), {})[base] = (low, high)
    return table


def options(k, a, g):
    """For fixed slopes in r, enumerate both possible signs in this band."""
    intervals = {}
    for sign in (1,-1):
        for final in range(1, LIMIT//DIGITS[k][-1]+1):
            # Work with sign*D > 0, then map both constants back.
            base = final-2*k*sign*g
            if not 1 <= base <= LIMIT:
                continue
            low, high = -LIMIT, LIMIT
            for r, y in enumerate(DIGITS[k]):
                den = base+sign*g*r
                low = max(low, (1-den if y == 0 else y*den)-r*a*sign)
                high = min(high, min(LIMIT, (y+1)*den-1)-r*a*sign)
                if low > high:
                    break
            else:
                intervals[base*sign] = (low, high) if sign == 1 else (-high, -low)
    return intervals


def denominators(table):
    """A quadratic is fixed by its values at 1,5,9."""
    for p in table[1]:
        for q in table[5]:
            for j in table[9]:
                f, rem = divmod(j+p-2*q, 32)
                if rem:
                    continue
                d, rem = divmod(q-p-24*f, 4)
                if rem:
                    continue
                h = p-d-f
                values = {k: f*k*k+d*k+h for k in K_VALUES}
                if all(v in table[k] for k,v in values.items()):
                    yield d, h, f, {k: table[k][v] for k,v in values.items()}


def quadratic():
    for (a,g), ninth in ninth_band().items():
        table = {9: ninth}
        for k in K_VALUES[1:]:
            table[k] = options(k, a, g)
            if not table[k]:
                break
        else:
            for d, h, f, box in denominators(table):
                lo = (box[1][0]+box[9][0]-2*box[5][1]+31)//32
                hi = (box[1][1]+box[9][1]-2*box[5][0])//32
                for e in range(lo, hi+1):
                    rows = [(k, l-e*k*k, u-e*k*k) for k,(l,u) in box.items()]
                    for b, start, stop in fit(rows):
                        for c in range(start, stop+1):
                            yield Quadratic(a,b,c,d,g,h,e,f)


def verify(formulas):
    for a,b,c,d,g,h,e,f in formulas:
        # Two additions/subtractions between distinct registers are needed
        # to mix the three variables in D. A translation is also necessary.
        assert a >= 48 and a != e and d >= 8 and 0 < g <= 2 and f == 0
        assert c*g != a*h
        for x in range(1,100):
            k = isqrt(x)
            r = x-k*k
            num = a*r+b*k+c+e*k*k
            den = d*k+g*r+h+f*k*k
            assert abs(num) <= LIMIT and 1 <= abs(den) <= LIMIT
            actual = (abs(num)//abs(den))*(-1 if num*den < 0 else 1)
            assert actual == isqrt(100*x) % 10
    assert [p for p in formulas if p.b == 0] == [Quadratic(71,0,-3,13,1,3,0,0)]
    assert {p[:6] for p in formulas if p.e == p.f == 0} == set(affine())


if __name__ == "__main__":
    formulas = list(quadratic())
    verify(formulas)
    print("Formulas with k*k available:", len(formulas))
    print("By square coefficients:", Counter((p.e,p.f) for p in formulas))
    print("Example using k*k:", next(p for p in formulas if p.e or p.f))
