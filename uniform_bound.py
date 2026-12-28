"""Exact minimax depth in the ordered, constant-X leaf model.

The input read and the two writes to X,Y are charged outside the recurrence.
A leaf receives the unchanged input in A. Return jumps are free in the bound.
"""
from functools import cache
from math import isqrt

from optimize import arithmetic


@cache
def minimax(lo, hi):
    """Smallest worst path of comparisons, tested jumps and leaf arithmetic."""
    best = len(arithmetic(lo, hi))-1 if isqrt(lo) == isqrt(hi) else 10**6
    for t in range(lo, hi):
        # Two contiguous children. Either branch costs a comparison and a test.
        best = min(best, 2+max(minimax(lo, t), minimax(t+1, hi)))
        if t > lo:
            # A single comparison with t and two tests of the same M.
            # Equality is a singleton with zero leaf arithmetic cost.
            left, right = minimax(lo, t-1), minimax(t+1, hi)
            best = min(best, max(2+left, 3, 3+right),
                       max(3+left, 3, 2+right), max(3+left, 2, 3+right))
    return best


def check_uniform(verbose=True):
    """Exhaust both read positions, including the entry after k=5."""
    from stage7_verify import DOMAIN, VM, certify

    name = "uniform13.fcj"
    vm = VM(name)
    starts = [pc for pc, op in enumerate(vm.code) if op == ("sgn", "A", "N")]
    assert starts[0] == 0 and len(starts) == 2
    cost = minimax(1, 99)+3
    for pc in starts:
        for x in DOMAIN:
            lines, (dest, _) = vm.run([x], (pc, ()))
            assert lines == cost
            assert dest == starts[int(isqrt(x) == 5)]
    size, total = certify(name, verbose=verbose)
    assert total == len(DOMAIN)*cost
    if verbose:
        print("Ordered-tree bound:", minimax(1, 99), "+ 3 =", cost)
        print("Verified entry/input pairs:", len(starts)*len(DOMAIN))
    return size, cost, total


if __name__ == "__main__":
    check_uniform()
