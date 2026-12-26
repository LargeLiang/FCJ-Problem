"""Reproduce the nine formulas and the two ordered decision trees."""

from functools import cache
from math import isqrt


def formula(k):
    left, right = k*k, (k+1)**2 - 1
    pairs = [(x, isqrt(100*x) % 10) for x in range(left, right+1)]
    for c in range(1, 1728):
        for a in range(1, 1727 // right + 1):
            # c*y <= a*x - b <= c*(y+1)-1
            low = max(0, a*right - 1727, *(a*x-c*(y+1)+1 for x, y in pairs))
            high = min(1727, *(a*x-c*y for x, y in pairs))
            if low <= high:
                return a, high, c
    raise ValueError(k)


@cache
def tree(i, j, special):
    if i == j:
        return 0, str(i)
    best = []
    for m in range(i, j):
        left, lt = tree(i, m, special)
        right, rt = tree(m+1, j, special)
        best.append((2*((j+1)**2-i*i) + left + right, f"({lt} {rt})"))
    if special and (i, j) == (4, 5):
        # Two tests on 20 values, another jump on 10, 23 arithmetic lines saved.
        best.append((40 + 10 - 23, "(4 5*)"))
    return min(best)


if __name__ == "__main__":
    base = 0
    for k in range(1, 10):
        a, b, c = formula(k)
        print(k, (a, b, c))
        base += (2*k+1) * (4 + (a != 1) + (b != 0) + (c != 1))
    for special in (False, True):
        cost, structure = tree(1, 9, special)
        print(structure, "with returns:", base + cost)
    print("after fall-through layout:", base + cost - (99-8-1) + 1)
