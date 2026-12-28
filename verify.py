"""Check the instruction subset and loop structure used by sqrt*.fcj."""

from collections import Counter
from fractions import Fraction
from math import isqrt
from pathlib import Path


def load(path, *, three_registers=False, line_limit=100):
    code, labels = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.split()
        if not w:
            continue
        if w[0].isdigit():
            n = int(w[0])
            assert w[1] == "then" and n <= 1727 and n not in labels
            labels[n] = len(code)
            w = w[2:]
        if not w:
            continue
        if w[:2] == ["go", "to"]:
            assert len(w) == 3
            code.append(("go", int(w[-1])))
        elif w[0] in ("small", "large", "equal"):
            assert len(w) == 5 and w[1:4] == ["then", "go", "to"]
            code.append((w[0], int(w[-1])))
        else:
            op, to, p, src, q = w
            assert to == "to" and src == "from"
            assert op in ("sgn", "cmp", "ply", "mns", "dvd", "add")
            regs = ("A", "B", "C") if three_registers else ("A",)
            assert p in regs or (op == "sgn" and p in ("X", "Y"))
            if q == "N":
                assert three_registers or (op == "sgn" and p == "A")
            elif q not in regs:
                q = int(q)
                assert -1727 <= q <= 1727
            code.append((op, p, q))
    if line_limit is not None:
        assert len(code) <= line_limit
    for cmd in code:
        if len(cmd) == 2:
            assert cmd[1] in labels
    return code, labels


def check(path, verbose=True):
    code, labels = load(path)
    reads = {i for i, cmd in enumerate(code) if cmd == ("sgn", "A", "N")}
    startup = 0 if 0 in reads else 1
    if startup:
        assert code[0][0] == "go" and labels[code[0][1]] in reads

    def step(pc, x):
        # One successful read through the instruction before the next read.
        # Forget the old M so any reliance on the preceding item fails.
        a, m = x, None
        out = {"X": [], "Y": []}
        pc += 1
        count = 1
        while pc not in reads:
            assert count < 1000
            cmd = code[pc]
            op = cmd[0]
            pc += 1
            count += 1
            if len(cmd) == 2:
                assert op == "go" or m is not None
                if op == "go" or op == m:
                    pc = labels[cmd[1]]
                continue
            _, p, q = cmd
            v = a if q == "A" else q
            if op == "cmp":
                m = "small" if a < v else "large" if a > v else "equal"
            elif op == "sgn":
                if p == "A":
                    a = v
                else:
                    out[p].append(v)
            elif op == "ply":
                a *= v
            elif op == "mns":
                a -= v
            elif op == "add":
                a += v
            elif op == "dvd":
                a = (abs(a) // abs(v)) * (-1 if a * v < 0 else 1)
            assert -1727 <= a <= 1727
        d = isqrt(100 * x)
        assert out == {"X": [d // 10], "Y": [d % 10]}, (x, out)
        return count, pc

    # The next entry must depend only on x. Its cost may depend on the
    # previous entry. The failed read at the very end has zero cost.
    domain = range(1, 100)
    first = labels[code[0][1]] if startup else 0
    table = {r: {x: step(r, x) for x in domain} for r in reads}
    after = {}
    for x in domain:
        destinations = {row[x][1] for row in table.values()}
        assert len(destinations) == 1, (x, destinations)
        after[x] = destinations.pop()
    # P(x first) = P(y immediately precedes x) = 1/99 for y != x.
    base = [table[first][x][0] for x in domain]
    pairs = sum(table[after[y]][x][0] for y in domain for x in domain if y != x)
    expected = startup + Fraction(sum(base)+pairs, 99)
    groups = Counter(tuple(table[after[y]][x][0]-base[x-1] for x in domain) for y in domain)
    if verbose:
        print(path.name, "lines", len(code), "entries", len(reads), "startup", startup,
              "expected", expected, f"({float(expected):.8f})")
        print("  initial total incl. startup", sum(base)+startup,
              "cost changes by predecessor group", [(n, dict(Counter(d))) for d,n in groups.items()])
    return len(code), expected


if __name__ == "__main__":
    for name in ("sqrt67.fcj", "sqrt99.fcj", "fixed.fcj", "adaptive.fcj"):
        check(Path(__file__).with_name(name))
