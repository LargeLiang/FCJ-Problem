"""Interval synthesis and code-size DP for the order-independent program."""

from functools import cache
from itertools import product
from math import isqrt
from pathlib import Path

import numpy as np

LIMIT = 1727
Y = [isqrt(100 * x) % 10 for x in range(100)]
READ = "sgn to A from N"
OUT = "sgn to Y from A"


def op(name, n):
    if name == "add" and n < 0:
        name, n = "mns", -n
    return f"{name} to A from {n}"


@cache
def band(k):
    """All nonconstant first arithmetic operations on A, before range tests."""
    x = np.arange(k*k, (k+1)**2, dtype=np.int32)[None, :]
    b = np.arange(-LIMIT, LIMIT+1, dtype=np.int32)[:, None]
    m = b[(b[:, 0] != 0) & (abs(b[:, 0]) <= LIMIT // (k*k))]
    d = b[(b[:, 0] != 0) & (abs(b[:, 0]) <= k*(k+2))]
    # A/A and A-A are constant. A+A is covered by multiplication.
    values = np.vstack((x, x+b, x*m, x//abs(d)*np.sign(d), x*x))
    names = [()] + [(op(s, int(v)),) for s, a in
                    (("add", b), ("ply", m), ("dvd", d)) for v in a[:, 0]]
    names.append((op("ply", "A"),))
    return values, names


@cache
def arithmetic(l, h):
    """Return a shortest arithmetic sequence and Y output for a single X."""
    k = isqrt(l)
    assert k == isqrt(h)
    if Y[l] == Y[h]:
        return (f"sgn to Y from {Y[l]}",)
    values, names = band(k)
    v = values[:, l-k*k:h-k*k+1]
    y = np.asarray(Y[l:h+1], dtype=np.int32)
    ok = np.all(abs(v) <= LIMIT, axis=1)
    direct = np.flatnonzero(ok & np.all(v == y, axis=1))
    if direct.size:
        return names[direct[0]] + (OUT,)

    # Invert each possible last operation. Include signed truncation to zero.
    delta = y[-1]-v[:, -1]
    match = np.flatnonzero(ok & (abs(delta) <= LIMIT)
                           & np.all(v+delta[:, None] == y, axis=1))
    if match.size:
        i = match[0]
        return names[i] + (op("add", delta[i]), OUT)
    match = np.flatnonzero(ok & np.all(v*v == y, axis=1))
    if match.size:
        return names[match[0]] + (op("ply", "A"), OUT)
    # y[-1] is positive since the required sequence is nonconstant.
    factor = y[-1] // np.where(v[:, -1] != 0, v[:, -1], 1)
    match = np.flatnonzero(ok & np.all(v*factor[:, None] == y, axis=1))
    if match.size:
        i = match[0]
        return names[i] + (op("ply", factor[i]), OUT)
    # For |v|//d = y, the smallest possible d is max(|v|//(y+1))+1.
    # If that fails an upper bound, every larger divisor fails too.
    div = np.max(abs(v)//(y+1), axis=1)+1
    sign = np.sign(v[:, -1])
    match = np.flatnonzero(ok & (div <= LIMIT)
                           & np.all((abs(v)//div[:, None])*np.sign(v)*sign[:, None] == y, axis=1))
    if match.size:
        i = match[0]
        return names[i] + (op("dvd", div[i]*sign[i]), OUT)

    # The full-band three-instruction certificate also works on any subinterval.
    from search import formula
    a, b, c = formula(k)
    assert all((x*a-b)//c == Y[x] for x in range(l, h+1))
    return op("ply", a), op("mns", b), op("dvd", c), OUT


def options(l, h):
    """(local cost, children) for consecutive integer thresholds.

    For three children, jump to child 0 first, then distinguish 1 and 2.
    """
    n = h-l+1
    if isqrt(l) == isqrt(h):
        yield n*(len(arithmetic(l, h))-1), ()
    for t in range(l, h):
        yield 2*n, ((l, t), (t+1, h))
        if l < t:
            yield 2*n+h-t+1, ((l, t-1), (t, t), (t+1, h))
            yield 2*n+t-l+1, ((t+1, h), (t, t), (l, t-1))


@cache
def best(l, h):
    return min(c + sum(best(*s) for s in parts) for c, parts in options(l, h))


@cache
def trees(l, h, slack):
    """Enumerate only trees competitive even if all returns were free."""
    target = best(l, h)+slack
    results = []
    for c, parts in options(l, h):
        gap = target-c-sum(best(*s) for s in parts)
        if gap < 0:
            continue
        if not parts:
            if gap == 0:
                results.append((l, h, ()))
            continue
        for a in range(gap+1):
            # The middle child of a ternary split is a singleton.
            costs = (a, gap-a) if len(parts) == 2 else (a, 0, gap-a)
            for subs in product(*(trees(*s, z) for s, z in zip(parts, costs))):
                results.append((l, h, subs))
    return results


def leaves(tree):
    if tree[2]:
        for child in tree[2]:
            yield from leaves(child)
    else:
        yield tree[:2]


def cold_sets(items, allowance, start=0):
    yield ()
    for i in range(start, len(items)):
        l, h = items[i]
        if h-l+1 <= allowance:
            for rest in cold_sets(items, allowance-(h-l+1), i+1):
                yield ((l, h),) + rest


def constant_x(t):
    return isqrt(t[0]) == isqrt(t[1])


def headers(t, printed):
    """Hoist identical X outputs, including between two tests of M."""
    pre, mid = [], []
    flags = [printed] * len(t[2])
    if not printed and constant_x(t):
        pre = [f"sgn to X from {isqrt(t[0])}"]
        flags = [True] * len(t[2])
    elif not printed and len(t[2]) == 3:
        _, a, b = t[2]
        if constant_x(b) and isqrt(a[0]) == isqrt(b[0]):
            mid = [f"sgn to X from {isqrt(a[0])}"]
            flags[1:] = [True, True]
    return pre, mid, flags


def leaf_blocks(tree, cold, custom=None):
    """A cold block can jump into an identical suffix of a hot block."""
    blocks = {}

    def descend(t, printed):
        l, h, parts = t
        if parts:
            for child, flag in zip(parts, headers(t, printed)[2]):
                descend(child, flag)
        else:
            y = list((custom or {}).get((l, h), arithmetic(l, h)))
            x = [] if printed else [f"sgn to X from {isqrt(l)}"]
            blocks[l, h] = y+x if isqrt(l) == 5 else x+y

    descend(tree, False)
    for item in cold:
        buf = blocks[item]
        suffix, dest = 0, "start"
        for other, target in blocks.items():
            if other in cold:
                continue
            for n in range(suffix+1, min(len(buf), len(target))+1):
                if buf[-n:] == target[-n:]:
                    suffix, dest = n, ("out", other, len(target)-n)
        blocks[item] = buf[:len(buf)-suffix]+[("go", dest)]
    return blocks


def layout(tree, cold, initial, custom=None):
    """Minimize static lines for given cold leaves and startup choice.

    p incoming fall-through paths require max(1,p) physical node copies.
    Each copy must continue to one child. A cold endpoint on at least one
    root path allows linearizing all paths without a physical cycle.
    """
    blocks = leaf_blocks(tree, cold, custom)
    roots = len(blocks)-len(cold)+initial
    if roots == 0:
        return None

    def visit(t, printed):
        l, h, parts = t
        if not parts:
            cost = len(blocks[l, h])
            return {(0, False): (cost, ()), (1, (l, h) in cold): (cost, ())}
        pre, mid, flags = headers(t, printed)
        sub = [visit(a, f) for a, f in zip(parts, flags)]
        front = {}
        for states in product(*(s.items() for s in sub)):
            counts = tuple(key[0] for key, _ in states)
            if len(parts) == 3 and counts[0]:
                continue
            copies = sum(counts)
            if copies < 1 or copies > roots:
                continue
            cost = sum(val[0] for _, val in states)+copies*(len(parts)+len(pre)+len(mid))
            spec = (counts, tuple(val[1] for _, val in states))
            for p in ((1, 0) if copies == 1 else (copies,)):
                key = p, bool(p and any(key[1] for key, _ in states))
                if key not in front or front[key][0] > cost:
                    front[key] = cost, spec
        return front

    result = visit(tree, False).get((roots, True))
    if result is not None:
        return result[0]+roots+1-initial, result[1], blocks


def search(budget=100, ceiling=1157):
    base = 3*99 + best(1, 99)
    print("Without startup and return overhead:", base)
    incumbent = ceiling+1
    winner = None
    for slack in range(ceiling-base+1):
        if base+slack >= incumbent:
            break
        for tree in trees(1, 99, slack):
            items = sorted(leaves(tree))
            for cold in cold_sets(items, incumbent-base-slack-1):
                if not cold:
                    continue
                for initial in (1, 0):
                    cost = base+slack+sum(h-l+1 for l, h in cold)+1-initial
                    if cost >= incumbent:
                        continue
                    result = layout(tree, cold, initial)
                    if result and result[0] <= budget:
                        incumbent = cost
                        winner = tree, cold, initial, result
                        print("Runtime", cost, "lines", result[0], "cold", cold)
    return winner


def emit(solution):
    tree, cold, initial, (size, spec, blocks) = solution
    # A segment is (list of instructions with symbolic labels, terminal leaf).
    detached = []

    def descend(t, plan, printed, incoming):
        l, h, parts = t
        if not parts:
            buf = [([t[:2], ("out", (l, h), 0)], blocks[l, h][0])]
            for i, inst in enumerate(blocks[l, h][1:], 1):
                buf.append(([("out", (l, h), i)], inst))
            segments = [(buf, (l, h))]
        else:
            pre, mid, flags = headers(t, printed)
            counts, plans = plan
            segments = []
            for child, p, f, n in zip(parts, plans, flags, counts):
                for tail, end in descend(child, p, f, n):
                    head = list(pre)
                    if len(parts) == 2:
                        a, b = parts
                        if child == a:
                            head.extend((f"cmp to A from {a[1]}", ("large", b[:2])))
                        else:
                            head.extend((f"cmp to A from {b[0]}", ("small", a[:2])))
                    else:
                        a, b, c = parts
                        j, k = ("small", "large") if a[0] < b[0] else ("large", "small")
                        head.extend((f"cmp to A from {b[0]}", (j, a[:2]), *mid))
                        head.append((k, c[:2]) if child == b else ("equal", b[:2]))
                    prefix = [([], inst) for inst in head]
                    if not segments:
                        prefix[0][0].append(t[:2])
                    segments.append((prefix+tail, end))
        assert len(segments) == max(incoming, 1)
        if not incoming:
            detached.extend(segments)
            return []
        return segments

    roots = descend(tree, spec, False, len(blocks)-len(cold)+initial)
    # Consume all root paths ending in hot leaves first, then a cold sink.
    # With a startup jump there must be at least one detached hot source.
    roots.sort(key=lambda pair: pair[1] in cold)
    ordered = [] if initial else [([], ("go", "start"))]
    if initial:
        detached.insert(0, ([], None))
    first = True
    for body, end in detached:
        ordered.extend(body)
        while end not in cold:
            body, end = roots.pop(0)
            ordered.append((["start"] if first else [], READ))
            first = False
            ordered.extend(body)
    assert not roots and len(ordered) == size
    labels = {key: i for i, (keys, _) in enumerate(ordered) for key in keys}
    targets = {labels[inst[1]] for _, inst in ordered if isinstance(inst, tuple)}
    lines = []
    for i, (_, inst) in enumerate(ordered):
        if i in targets:
            lines += ["", f"{i} then"]
        if isinstance(inst, tuple):
            j, target = inst
            inst = ("" if j == "go" else j+" then ")+f"go to {labels[target]}"
        lines.append(inst)
    return "\n".join(lines).strip()+"\n"


if __name__ == "__main__":
    solution = search()
    Path(__file__).with_name("fixed.fcj").write_text(emit(solution), encoding="utf-8")
