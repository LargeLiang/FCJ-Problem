"""Exact relaxed bound for 8-entry threshold programs with the given leaf bodies.

This is NOT a lower bound for all programs. Fix the 43 arithmetic/output/return
instructions of adaptive.fcj, one physical copy of each body. Keep all 8 reads
immediately after bodies 2..9. Each read may independently use any ordered
full binary threshold tree on E,3,F,6,7,8,9. A binary node is an indivisible
cmp and conditional jump. Its children cover exactly the two subintervals.
A chain starting at a read can end early via an unconditional jump before
any node or terminal classifier. Startup can jump to an existing read or
start at a separate read. E and F are indivisible terminal classifiers:

* E = 1..8 compares at 3, sends 4..8 to body 2 and falls through to body 1.
* F = 16..35 compares at 25, executes two conditional jumps and falls through
  to one of 4, X (the singleton 25), or 5. Both jump orders are allowed.

Relax physical constraints except a single inline predecessor per body,
absence of a direct self-loop, and availability of an E and a 36..99 node.
Longer physical cycles and other missing jump targets are permitted here.
All comparisons use integer numerators with denominator 99, no MILP solver.
"""
from functools import cache

WEIGHTS = dict(zip('E3F6789', (8, 7, 20, 13, 15, 17, 19)))
PREV = dict(zip('023456789', '0E3FF6789'))
COUNT = dict(zip('023456789', (1, 5, 7, 9, 11, 13, 15, 17, 19)))
BODIES = '134X56789'
I = '6789'
NEED, HAVE = 1, 2
# X=25 jumps to X=5 output. E's 1..2 jump to Y, 3 jumps to a read.
FIXED = sum((7, 4, 5, 3, 3, 5, 5, 5, 4, 2))
# 99 reads, 552 binary classification instructions, 16 for E, 50 for F,
# then leaf execution costs including jumps and any shared suffixes.
BASE = 99 + 552 + 16 + 50 + sum(
    n*k for n,k in ((2,6), (1,4), (5,4), (7,5), (9,3), (11,3),
                    (13,5), (15,5), (17,5), (19,4))
)


def weight(items):
    return sum(WEIGHTS[i] for i in items)


@cache
def trees(items):
    """Yield (weighted cost, depths by class, paths, intervals) for all trees."""
    if len(items) == 1:
        return [(0, {items: 0}, [(0, items, False)], frozenset())]
    out = []
    for i in range(1, len(items)):
        for a, x, p, u in trees(items[:i]):
            for b, y, q, v in trees(items[i:]):
                depths = {k: d+1 for k,d in (x | y).items()}
                paths = [(d+1, t, hit or items == I) for d, t, hit in p + q]
                paths.append((0, items, False))
                out.append((a+b+2*weight(items), depths, paths, u | v | {items}))
    return out


def candidates(src, all_trees):
    """For one read, remove changes dominated at same destination and flags."""
    previous = PREV[src]
    freq = COUNT[src]
    best = {}
    def keep(dest, length, penalty, flags):
        mask = 1 << BODIES.index(dest) if dest else 0
        key = mask, flags, length
        best[key] = min(best.get(key, 10**9), penalty)
    # Pre-existing first tree when entered by a jump. No cheaper classification
    # exists on the full set (before removing a preceding x).
    if src == '0':
        keep('', 1, 99, 0)
    old, profile = min(all_trees, key=lambda t:t[0])[:2]
    for cost, depths, paths, nodes in all_trees:
        # Every ordered pair of distinct inputs is adjacent with prob 1/99.
        # A fixed preceding x excludes its own contribution to the tree cost.
        delta = cost - old - 2*(depths.get(previous,0)-profile.get(previous,0))
        # Even the best tree excluding a fixed x cannot improve on the
        # reference. In particular we may safely ignore additional penalties
        # for the three previous inputs 1,2,3 (also covered by previous=E).
        assert delta >= 0
        for depth, group, hit in paths:
            flags = (NEED if I in nodes else 0) | (HAVE if hit else 0)
            extra = weight(group) - int(previous in group)
            # depth zero is a read immediately followed by an unconditional
            # jump. For positive depth we pay two instructions per ancestor.
            keep('', 2+2*depth, (delta+extra)*freq, flags)
            if len(group) == 1:
                tail = {'E': 2, 'F': 3}.get(group, 0)
                for dest in {'E': '1', 'F': '4X5'}.get(group, group):
                    if dest == src:
                        continue  # Cannot fall through into the source body.
                    # If body 5 is inline, first jump at most 9 of 20 inputs
                    # away, versus 10 normally. With previous=4 only 8 of 19
                    # can jump away. Source 5 to body 5 was already excluded.
                    adjust = (1 + (src == '4')) if dest == '5' else 0
                    keep(dest, 1+2*depth+tail, (delta+adjust)*freq, flags)
    for (dest,flags,n), penalty in best.items():
        if all(best.get((dest,flags,m), 10**9) > penalty for m in range(n)):
            yield dest, flags, n, penalty


def bound(budget=100):
    all_trees = trees('E3F6789')
    assert len(all_trees)==132 and min(t[0] for t in all_trees)==552
    states = {(0,0,0): 0}
    for src in PREV:
        choices = list(candidates(src, all_trees))
        after = {}
        for (mask,flags,lines), value in states.items():
            for bit, mark, n, extra in choices:
                if bit & mask or FIXED + lines+n > budget:
                    continue
                key = mask | bit, flags | mark, lines+n
                after[key] = min(after.get(key,10**9), value+extra)
        states = after
    # An interval I used somewhere but never implemented on an inline path
    # needs a separate cmp+jump. The same holds for E if body 1 isn't inline.
    return min(value for (mask,flags,lines),value in states.items()
               if FIXED + lines + 2*(flags==NEED) + 2*(not mask & 1) <= budget)


if __name__=='__main__':
    value = bound()
    print(BASE, '+', value, '/ 99 =', BASE + value/99)
