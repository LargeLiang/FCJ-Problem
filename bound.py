"""Reproduce the all-program lower bound in 全局下界.md (standard library only)."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import comb, factorial, isqrt, log10, perm


TARGET = {x: isqrt(100 * x) for x in range(1, 100)}
STATES = 100 * 4 * 3456**3


def coefficients(weights):
    """[z^m] product_i sum_{j=0}^n_i (n_i)_j z^j."""
    a = [1]
    for n in weights:
        b = [0] * (len(a) + n)
        for i, v in enumerate(a):
            for j in range(n + 1):
                b[i + j] += v * perm(n, j)
        a = b
    return a


def digit_caps():
    # The nonconstant affine cases contribute at most 10 possibilities.
    caps = [10] * 100
    for k in range(990):
        buckets = defaultdict(list)
        for x, digit_pair in TARGET.items():
            buckets[k // x].append(digit_pair)
        w = {d: 1 + (len(set(a)) < len(a)) for d, a in buckets.items()}
        digits = sum(v for d, v in w.items() if d < 10)
        for m in range(26, sum(w.values()) + 1):
            caps[m] = max(caps[m], digits)
    return caps


def main():
    pairs = Counter(TARGET.values())
    assert Counter(pairs.values()) == {1: 49, 2: 25}
    x = coefficients(Counter(d // 10 for d in TARGET.values()).values())
    y = coefficients(Counter(d % 10 for d in TARGET.values()).values())
    cap = digit_caps()
    bad = Fraction()
    free = Fraction()
    for m in range(26, 100):
        p = min(1, Fraction(STATES * (x[m] + y[m]), factorial(m - 2) * comb(99, m)))
        good_max = Fraction(cap[m], m)
        bad += p
        free += good_max + p * (1 - good_max)
        if cap[m] != cap[m - 1]:
            print(f"D_m = {cap[m]} starting at m = {m}")
    h = log10(factorial(99)) - 25 * log10(2)
    gamma = log10(9)
    base = h + 198 + 74 - float(free) - 9 / 91
    print(f"sum of bad-set bounds <= {float(bad):.10f}")
    print(f"early free writes <= {float(free):.10f}")
    print(f"output information = {h:.10f} decimal digits")
    print(f"lower bound without jump credit = {base:.10f}")
    print(f"lower bound with jump credit = {(base - gamma) / (1 - gamma / 100):.10f}")


if __name__ == "__main__":
    main()
