"""Integer certificates for reusing the divisor after the X output.

For each input, an exact ratio lies between two known numbers. A
nonnegative weighted sum of the corresponding quadratic inequalities
is positive definite in the unknown coefficients, hence impossible.
See docs/reusing-divisor.md. Requires NumPy only to enumerate the roots.
"""
from collections import Counter
from math import isqrt

from joint_search import roots

# All unlisted inputs have weight 1. The other cases use the uniform sum.
SQUARE_WEIGHTS = {1: 709, 2: 1895, 8: 1683, 24: 481, 28: 28, 46: 69, 99: 42}
TAGS = ("unchanged", "C*=C", "A*=C", "C*=A", "B*=C", "C*=B")


def rows(root, tag):
    """The three actual stored variables after zero or one multiplication."""
    u, m, c, _ = root
    for x in range(1, 100):
        d = isqrt(100*x)
        regs = {"A": x+u, "B": c+m//(x+u), "C": d//10}
        if tag != "unchanged":
            a, b = tag.split("*=")
            regs[a] *= regs[b]
        yield x, d % 10, (1, *regs.values())


def form(data, weights):
    """Accumulate 2*(N-lo*D)*(N-hi*D) in the eight coefficients."""
    matrix = [[0]*8 for _ in range(8)]
    for x, y, values in data:
        w = weights.get(x, 1)
        lo, hi = y if y else -1, y+1
        assert w >= 0
        for i, a in enumerate(values):
            for j, b in enumerate(values):
                v = w*a*b
                matrix[i][j] += 2*v
                matrix[i+4][j+4] += 2*lo*hi*v
                matrix[i][j+4] -= (lo+hi)*v
                matrix[i+4][j] -= (lo+hi)*v
    return matrix


def leading_minors(matrix):
    """Exact leading minors by fraction-free symmetric elimination."""
    a = [row[:] for row in matrix]
    prev = 1
    for i, row in enumerate(a):
        pivot = row[i]
        yield pivot
        if not pivot:
            return
        for j in range(i+1, len(a)):
            for k in range(i+1, len(a)):
                a[j][k], rem = divmod(a[j][k]*pivot-a[j][i]*row[k], prev)
                assert rem == 0
        prev = pivot


def certify():
    counts = Counter()
    divisors = set()
    for root in roots():
        start = list(rows(root, "unchanged"))
        divisors.add(tuple(v[2] for _, _, v in start))
        # Overwriting A to keep k and B cannot work either. For this
        # prefix some (B,k) is shared by inputs with distinct tenths.
        triples = {(v[2], v[3], y) for _, y, v in start}
        assert len(triples) > len({(q, k) for q, k, _ in triples})
        # The three products not involving C each overflow somewhere.
        for i, j in ((1, 1), (1, 2), (2, 2)):
            assert any(abs(v[i]*v[j]) > 1727 for _, _, v in start)
        for tag in TAGS:
            data = list(rows(root, tag))
            assert all(max(map(abs, v)) <= 1727 for _, _, v in data)
            m = form(data, SQUARE_WEIGHTS if tag == "C*=C" else {})
            minors = list(leading_minors(m))
            assert len(minors) == 8 and min(minors) > 0, (root, tag, minors)
            counts[tag] += 1
    return len(divisors), counts


if __name__ == "__main__":
    distinct, counts = certify()
    print("Distinct divisor sequences:", distinct)
    for tag, count in counts.items():
        print(tag, count, "positive definite matrices")
    print("Verified using integer arithmetic:", sum(counts.values()), "matrices")
