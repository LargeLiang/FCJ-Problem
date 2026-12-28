"""Reproduce the finite witnesses for the unrestricted source-size bound.

All sizes below count executable statements only. See the proof notes for
the control-flow and first-read arguments.
"""
from collections import Counter
from math import factorial, isqrt

DOMAIN = range(1, 100)


def digits(x):
    return divmod(isqrt(100*x), 10)


def port_sequences(n):
    """Lower bound for one port on all permutations of any n inputs."""
    whole, rest = divmod(n, 19)
    return factorial(n)//(factorial(19)**whole*factorial(rest))


def witnesses():
    pairs = set(map(digits, DOMAIN))
    assert len(pairs) == 74
    assert max(max(Counter(row).values()) for row in zip(*map(digits, DOMAIN))) == 19
    states = 8*4*3456**3
    assert port_sequences(48) > states
    assert 73*72*71*70 > 8*4*3456
    surviving = min(sum(c not in pair for pair in pairs) for c in range(10))
    assert surviving > 30 and len(pairs) > 57

    # No fixed divisor of magnitude >= 2 can reach 9 from all 19 inputs
    # with X=9, even allowing any number of applications and ignoring signs.
    def can_reach(n, d):
        while n > 9:
            n //= d
        return n == 9

    sources = max(sum(can_reach(x, d) for x in DOMAIN) for d in range(2, 1728))
    assert sources == 15
    assert digits(51)[1] == 1 and digits(59)[1] == 6
    for c in range(1728):
        available = {0, c} | {c//x for x in range(50, 100)}
        assert not {1, 6}.issubset(available)

    # A block of high inputs needs an output before its 16th read for
    # at least one order. Choose a set with pairwise different answers.
    high = {}
    for x in range(50, 100):
        high.setdefault(digits(x), x)
    block = list(high.values())[:16]
    assert len(set(map(digits, block))) == 16 and factorial(16) > states
    return states, port_sequences(48), surviving, sources, block


if __name__ == "__main__":
    states, ways, surviving, sources, block = witnesses()
    print("At most eight instructions:", states, "states vs", ways, "port sequences")
    print("Pairs avoiding one fixed digit:", surviving, "vs at most 30 first events")
    print("Maximum sources of 9 for iterated constant division:", sources)
    print("High inputs with pairwise distinct answers:", block)
