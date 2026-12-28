"""Three-register VM and exact tests for single-item loops."""

from fractions import Fraction
from math import isqrt
from pathlib import Path
from random import Random

from verify import load


DOMAIN = range(1, 100)
BASE = Path(__file__).parent


class VM:
    def __init__(self, name, *, line_limit=100):
        self.code, self.labels = load(BASE / name, three_registers=True, line_limit=line_limit)
        self.peak = 0

    def run(self, data, state=(0, ()), *, natural_end=False):
        """By default suspend at the exhausted read. Batch mode requires EOF in code."""
        pc, saved = state
        regs = dict(saved)
        out = {"X": [], "Y": []}
        it = iter(data)
        lines = 0
        while pc < len(self.code):
            assert lines < 100000, "unexpected long run"
            cmd = self.code[pc]
            op = cmd[0]
            if len(cmd) == 2:
                if op == "go" or op == regs["M"]:
                    pc = self.labels[cmd[1]]
                else:
                    pc += 1
            else:
                _, p, q = cmd
                if q == "N":
                    b = next(it, None)
                    if b is None:
                        break
                else:
                    b = q if isinstance(q, int) else regs[q]
                if op == "sgn":
                    if p in out:
                        out[p].append(b)
                    else:
                        regs[p] = b
                elif op == "cmp":
                    a = regs[p]
                    regs["M"] = "small" if a < b else "large" if a > b else "equal"
                elif op == "add":
                    regs[p] += b
                elif op == "mns":
                    regs[p] -= b
                elif op == "ply":
                    regs[p] *= b
                elif op == "dvd":
                    a = regs[p]
                    assert b != 0
                    regs[p] = (abs(a)//abs(b))*(-1 if a*b < 0 else 1)
                if p in regs:
                    self.peak = max(self.peak, abs(regs[p]))
                    assert self.peak <= 1727
                pc += 1
            lines += 1
        if natural_end:
            assert pc == len(self.code), "expected natural termination"
            assert next(it, None) is None, "unread batch inputs"
        else:
            assert pc < len(self.code), "expected a loop ending on exhausted N"
        expected = [isqrt(100*x) for x in data]
        assert out == {"X": [d//10 for d in expected], "Y": [d%10 for d in expected]}, (data, out)
        return lines, (pc, tuple(sorted(regs.items())))


def certify(name, keep="", verbose=True):
    """Every surviving state component must be a function of the last input."""
    machine = VM(name)
    startup, first = machine.run([])

    def project(state):
        pc, values = state
        return pc, tuple((r, v) for r, v in values if r in keep)

    # All unlisted registers, including M, are set back to uninitialized.
    # Reading one before writing it would raise a KeyError.
    first = project(first)
    after = {x: project(machine.run([x], first)[1]) for x in DOMAIN}
    cost = {}
    for state in {first, *after.values()}:
        for x in DOMAIN:
            n, dest = machine.run([x], state)
            assert project(dest) == after[x]
            cost[state, x] = n

    total = sum(cost[first, x] for x in DOMAIN)
    total += sum(cost[after[x], y] for x in DOMAIN for y in DOMAIN if x != y)
    expected = startup + Fraction(total, 99)
    rng = Random(1727)
    for perm in [list(DOMAIN), list(reversed(DOMAIN)), *(rng.sample(DOMAIN, 99) for _ in range(50))]:
        direct, _ = machine.run(perm)
        predicted = startup + cost[first, perm[0]]
        predicted += sum(cost[after[x], y] for x, y in zip(perm, perm[1:]))
        assert direct == predicted
    if verbose:
        print(name, "source", len(machine.code), "expected", expected, f"({float(expected):.6f})",
              "peak", machine.peak, "verified transitions", len(cost))
    return len(machine.code), expected


if __name__ == "__main__":
    for filename, keep in (("adaptive.fcj", ""), ("fused.fcj", ""), ("compact.fcj", ""),
                           ("mix_20.fcj", ""), ("direct.fcj", ""), ("carry_once.fcj", "C"),
                           ("previous_square.fcj", "BC"), ("carry_secant.fcj", "BC"),
                           ("reciprocal.fcj", "BC"), ("rational.fcj", ""),
                           ("newton21.fcj", ""), ("compact17.fcj", ""),
                           ("rational19.fcj", ""), ("compact16.fcj", ""),
                           ("uniform13.fcj", "")):
        certify(filename, keep)
