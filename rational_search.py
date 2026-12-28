"""Exact parameter intervals for the two rational approximants.

All test targets use integer square roots. No floating-point fitting.
"""
from math import isqrt

LIMIT = 1727
ALL = tuple(range(1, 100))
LOW = tuple(x for x in ALL if x < 35 and x != 3)
HIGH = tuple(x for x in ALL if x >= 35 and x != 36)


def truth(x):
    k = isqrt(x)
    return k, x - k*k, isqrt(100*x) % 10


def x_limits(xs, a, c):
    """Tight lower and upper bounds on b and their input witnesses."""
    lo = max(((a-isqrt(x))*(x+c), x) for x in xs)
    hi = min(((a-isqrt(x)+1)*(x+c)-1, x) for x in xs)
    return lo, hi


def x_params(xs):
    """a - floor(b/(x+c)), positive a,b and nonnegative c."""
    first, last = min(xs), max(xs)
    # k is constant on each band. Only band endpoints can bind b.
    bands = {}
    for x in sorted(xs):
        bands.setdefault(isqrt(x), []).append(x)
    for c in range(LIMIT-last+1):
        for a in range(isqrt(last), min(LIMIT, isqrt(first)+LIMIT//(first+c))+1):
            lo = max(1, max((a-k)*(band[-1]+c) for k, band in bands.items()))
            hi = min(LIMIT, min((a-k+1)*(band[0]+c)-1 for k, band in bands.items()))
            if lo > LIMIT:
                break
            for b in range(lo, hi+1):
                yield a, b, c


def y_limits(xs, e, f):
    """Bounds on d from y*f*k <= d*r+e*k < (y+1)*f*k."""
    rows = [(x, *truth(x)) for x in xs if isqrt(x)**2 != x]
    lo = max((((y*f-e)*k+r-1)//r, x) for x, k, r, y in rows)
    hi = min((((y+1)*f*k-e*k-1)//r, x) for x, k, r, y in rows)
    return lo, hi


def y_params(xs):
    """floor((d*r + e*k)/(f*k)), d,f positive and e nonnegative.

    All domains tested here contain a perfect square, implying e < f.
    """
    rows = [truth(x) for x in xs]
    assert any(r == 0 for k, r, y in rows)
    for f in range(1, LIMIT//isqrt(max(xs))+1):
        for e in range(f):
            lo, hi = 1, LIMIT
            for k, r, y in rows:
                if not r:
                    continue
                lo = max(lo, ((y*f-e)*k+r-1)//r)
                hi = min(hi, ((y+1)*f*k-e*k-1)//r, (LIMIT-e*k)//r)
                if lo > hi:
                    break
            for d in range(lo, hi+1):
                yield d, e, f


def check_friend():
    exceptions = {}
    for x in ALL:
        a, b, c, d, e, f = (11, 476, 44, 84, 2, 19) if x < 35 else (17, 1570, 94, 28, 1, 6)
        k = a-b//(x+c)
        y = (d*(x-k*k)+e*k)//(f*k)
        if (k, y) != divmod(isqrt(100*x), 10):
            exceptions[x] = k, y
    assert exceptions == {3: (1, 8), 36: (5, 10)}
    print("Without special cases:", exceptions)
    for xs, a, c, e, f in [(LOW, 11, 44, 2, 19), (HIGH, 17, 94, 1, 6)]:
        print("b bounds (value, witness):", x_limits(xs, a, c))
        print("d bounds (value, witness):", y_limits(xs, e, f))
    for label, xs in [("low", LOW), ("high", HIGH), ("all", ALL)]:
        xp, yp = sorted(x_params(xs)), sorted(y_params(xs))
        print(label, "X:", len(xp), xp[:2], "Y:", len(yp), yp[:2])
        assert all(a-b//(x+c) == isqrt(x) for a,b,c in xp for x in xs)
        assert all((d*r+e*k)//(f*k) == y for d,e,f in yp for k,r,y in map(truth, xs))
        if xs == ALL:
            assert not xp and not yp
    for start, end in [(1,48),(1,49),(1,63),(1,64),(37,99),(36,99)]:
        xp = sorted(x_params(range(start, end+1)))
        print((start,end), "X:", len(xp), xp[:1])


def nested():
    """All nonnegative shifts and positive parameters under the register limit.

    p = (x+u)//s, w = x-m//p, k = (w+v)//t.  w is strictly increasing.
    """
    import numpy as np

    # t>=19 since x=81..99 has just one k. For j=2..8, w must increase
    # by >=t+1 between j^2-1 and (j+1)^2. Thus p must increase there too.
    # Two distinct increases are needed in 4..9 and 16..25, so s<=21.
    j = np.arange(1, 10)
    start, end = j*j, j*j+2*j
    for s in range(1, 22):
        for u in range(s-1, LIMIT-99+1):
            def p(x):
                return (x+u)//s
            if any(p(i*i-1) == p((i+1)**2) for i in range(2, 9)):
                continue
            # floor(m/p(3)) - floor(m/p(9)) >= 14 implies a real gap >13.
            first = 13*p(3)*p(9)//(p(9)-p(3)) + 1
            if first > LIMIT:
                continue
            m = np.arange(first, LIMIT+1)[:, None]
            left = start - m//p(start)
            right = end - m//p(end)
            # w(99)-w(1) is between 7t+1 and 9t-1. Also w(99)-w(81)<t.
            delta = right[:, -1]-left[:, 0]
            low = np.maximum(delta//9+1, (right-left).max(axis=1)+1)
            high = np.minimum((delta-1)//7, (left[:, 2:]-right[:, :-2]).min(axis=1)-1)
            high = np.minimum(high, LIMIT//9)
            for i in np.flatnonzero(low <= high):
                for t in range(int(low[i]), int(high[i])+1):
                    # For each band, the left endpoint supplies the lower bound
                    # on v, the right endpoint the upper bound.
                    lo = max(0, int((j*t-left[i]).max()))
                    hi = min(LIMIT, LIMIT-int(right[i, -1]), int(((j+1)*t-1-right[i]).min()))
                    for v in range(lo, hi+1):
                        yield u, s, int(m[i, 0]), v, t


def check_nested():
    from collections import Counter
    params = list(nested())
    print("Nested X solutions:", len(params), "by s:", Counter(row[1] for row in params))
    print("First five (u,s,m,v,t):", params[:5])
    print("Smallest m:", min(params, key=lambda row: row[2]))
    for u, s, m, v, t in params:
        for x in ALL:
            p = (x+u)//s
            assert 1 <= p <= x+u <= LIMIT
            assert 0 <= x-m//p+v <= LIMIT
            assert (x-m//p+v)//t == isqrt(x)
    return params


def fractional(*, translated=False):
    """All trunc((a*r+b)/(c*k+g*r+h)), positive denominator, c,g >= 0.

    Normally the product a*r must fit. With translated=True, allow a
    different origin for r and bound only the final numerator. Callers
    must check their own intermediate values. Coefficients returned
    in both cases refer to the unshifted r. The partial sum c*k+g*r is
    at most 9*190/8.
    """
    import numpy as np

    k, r, y = np.array([truth(x) for x in ALL]).T
    # r=18 forces a<=95.  At x=99 the result is 9, so D<=191.
    # D(99)-D(1)=8*c+18*g <=190 since D(1)>=1.
    cap = LIMIT//9
    # In the translated case b >= 1-D(1) >= 1-cap and 18*a+b <= LIMIT.
    a_max = (LIMIT + (cap-1 if translated else 0))//18
    a = np.arange(1, a_max+1)[:, None]
    product = a*r
    for g in range((cap-1)//18+1):
        for c in range((cap-1-18*g)//8+1):
            for h in range(1-c, cap-9*c-18*g+1):
                den = c*k+g*r+h
                # A zero digit also permits a negative numerator, since
                # the instruction truncates toward zero, unlike Python //.
                low = (np.where(y == 0, 1-den, y*den)-product).max(axis=1)
                high = (np.minimum(LIMIT, (y+1)*den-1)-product).min(axis=1)
                for row in np.flatnonzero(low <= high):
                    for b in range(int(low[row]), int(high[row])+1):
                        yield int(a[row, 0]), b, c, g, h


def check_fractional():
    params = list(fractional())
    print("Fractional Y solutions (a,b,c,g,h):", params)
    for a, b, c, g, h in params:
        for k, r, y in map(truth, ALL):
            n, den = a*r+b, c*k+g*r+h
            assert max(a*r, abs(n), c*k+g*r, den) <= LIMIT and den > 0
            assert (abs(n)//den)*(-1 if n < 0 else 1) == y
    return params


if __name__ == "__main__":
    check_friend()
    check_nested()
    check_fractional()
