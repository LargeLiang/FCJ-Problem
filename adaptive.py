"""Search a pair of threshold trees and emit the minimum-cost physical layout found.

Needs scipy.optimize.milp. The model shares X=5 and two Y outputs,
uses one startup jump, and a single fall-through chain per source group.
A chain can end early via an unconditional jump, marked by ! in the path.
Costs are measured in 1/99 of an executed line per uniformly permuted batch.
"""
from dataclasses import dataclass
from pathlib import Path

from scipy.optimize import Bounds, LinearConstraint, milp

# S and Z are alternative root tests. F has its own three-way implementation.
CHILDREN = dict(S="AH", Z="BI", I="GH", A="BG", B="DF", D="E3", E="12",
                F="54X", G="67", H="89")
THRESHOLD = dict(S=64, Z=36, I=64, A=36, B=16, D=9, E=4, G=49, H=81)
LEAF = {
    "1": ["sgn to X from 1", "equal then go to 17", "ply to A from 4", "mns to A from 4",
          "go to 77", "17 then", "sgn to Y from 7", "go to 99"],
    "2": ["sgn to X from 2", "ply to A from 2", "mns to A from 8", "sgn to Y from A"],
    "3": ["sgn to X from 3", "ply to A from 7", "mns to A from 61", "dvd to A from 5", "sgn to Y from A"],
    "4": ["sgn to X from 4", "mns to A from 16", "sgn to Y from A"],
    "5": ["mns to A from 26", "sgn to Y from A", "55 then", "sgn to X from 5"],
    "6": ["sgn to X from 6", "ply to A from 7", "mns to A from 251", "dvd to A from 9", "sgn to Y from A"],
    "7": ["sgn to X from 7", "ply to A from 2", "mns to A from 98", "dvd to A from 3", "77 then", "sgn to Y from A"],
    "8": ["sgn to X from 8", "ply to A from 7", "mns to A from 446", "dvd to A from 12", "sgn to Y from A"],
    "9": ["sgn to X from 9", "mns to A from 81", "dvd to A from 2", "sgn to Y from A"],
    "X": ["sgn to Y from 0", "go to 55"],  # x=25
}
SIZE = {str(i): 2*i+1 for i in range(1,10)}
SIZE.update({"5": 10, "X": 1})
SOURCES = "23456789"
LABEL = {s: i for i, s in enumerate("1" + SOURCES + "X", 1)}
LABEL.update({s: i for i,s in enumerate("ABDEFGHISZ", 100)})


def leaves(node):
    if node in SIZE:
        return node
    return "".join(leaves(c) for c in CHILDREN[node])


def enumerate_paths(p):
    if p[-1] in SIZE:
        if not p.endswith(("F5", "E2")):
            yield p
        return
    for child in CHILDREN[p[-1]]:
        if p[-1] not in "EF":
            yield p + child + "!"
        yield from enumerate_paths(p + child)


@dataclass(frozen=True)
class Chain:
    src: str
    path: str

    @property
    def steps(self):
        return self.path[:-2] if self.path.endswith("!") else self.path[:-1]

    @property
    def length(self):
        return 1 + 2*len(self.steps) + ("F" in self.steps) + self.path.endswith("!")

    @property
    def penalty(self):
        # For each fixed x, every other y is its immediate successor with
        # probability 1/99. The remaining 1/99 means x is the last input.
        affected = leaves(self.path[-2]) if self.path.endswith("!") else ""
        penalty = 0
        for prev in ("5X" if self.src == "5" else self.src):
            marginal = sum(SIZE[y] for y in affected) - int(prev in affected)
            if self.path.startswith("Z"):
                # Z removes one test on 1..35 and adds one on 64..99.
                marginal += 2 * (36 - (prev in "89") - 35 + (prev in "12345X"))
            penalty += marginal * SIZE[prev]
        return penalty


def solve(budget=100, fuse=False):
    choices = [Chain(src, p) for r in "SZ" for p in enumerate_paths(r)
               for src in SOURCES if src != p[-1]]
    rows, lb, ub = [], [], []

    def constraint(f, lo, hi):
        rows.append([f(c) for c in choices])
        lb.append(lo)
        ub.append(hi)

    for src in SOURCES:
        constraint(lambda c: c.src == src, 1, 1)
    for dst in LEAF:
        constraint(lambda c: c.path[-1] == dst, 0, 1)
    # All jumped-to decision nodes have a concrete implementation.
    for k in "ABDEFGHI":
        constraint(lambda c: k in c.steps and not c.path.endswith("!"), 1, 9)
    # Reuse the Y instruction of 7 for inputs 1 and 2 and its read for startup.
    constraint(lambda c: c.src == "7" and c.path.startswith("S") and not c.path.endswith("!"), 1, 1)
    # No cycle of straight-line edges can be emitted in a text file.
    for mask in range(1, 1 << len(SOURCES)):
        subset = {s for j,s in enumerate(SOURCES) if mask >> j & 1}
        constraint(lambda c: c.src in subset and c.path[-1] in subset, 0, len(subset)-1)
    fixed = 1 + sum(not token.endswith(" then") for body in LEAF.values() for token in body)
    if fuse:
        # Multiply before the 6/7 comparison, once per physical copy of G.
        # Each of the two leaf bodies loses its own multiplication.
        constraint(lambda c: c.length + ("G" in c.steps), 0, budget - fixed + 2)
        # An early exit after a scaled comparison would need scaled targets.
        constraint(lambda c: "G" in c.steps and c.path.endswith("!"), 0, 0)
    else:
        constraint(lambda c: c.length, 0, budget - fixed)
    result = milp([c.penalty for c in choices], integrality=1, bounds=Bounds(0,1),
                  constraints=LinearConstraint(rows, lb, ub), options={"mip_rel_gap": 0})
    assert result.success, result.message
    return {c.src: c for value,c in zip(result.x, choices) if value > 0.5}


def emit(chains, budget=100, fuse=False):
    # Whenever several copies exist, jumps target a complete (no !) copy.
    owner = {}
    for c in sorted(chains.values(), key=lambda c: (c.path.endswith("!"), c.src)):
        for k in c.steps:
            owner.setdefault(k, c.src)
    for k in "ABDEFGHIS":
        assert not chains[owner[k]].path.endswith("!")
    code = ["go to 99"]
    todo = set(LEAF) - {c.path[-1] for c in chains.values()}
    seen = set()
    for node in sorted(todo):
        while node != "!":
            assert node not in seen
            seen.add(node)
            body = LEAF[node]
            if fuse and node in "67":
                offset, divisor = (358, 13) if node == "6" else (490, 15)
                body = [body[0], f"mns to A from {offset}", f"dvd to A from {divisor}", *body[4:]]
            code.extend(["", f"{LABEL[node]} then", *body])
            if node in "1X":
                break
            c = chains[node]
            if node == "7":
                code.append("99 then")
            code.append("sgn to A from N")
            for k,t in zip(c.steps, c.path[1:]):
                if owner[k] == node:
                    code.append(f"{LABEL[k]} then")
                if k == "F":
                    code.extend(["cmp to A from 25","large then go to 5",
                                 "small then go to 4" if t == "X" else "equal then go to 10"])
                else:
                    a,b = CHILDREN[k]
                    boundary = THRESHOLD[k]
                    if fuse and k == "G":
                        code.append("ply to A from 10")
                        boundary *= 10
                    if t == a:
                        code.extend([f"cmp to A from {boundary-1}", f"large then go to {LABEL[b]}"])
                    else:
                        code.extend([f"cmp to A from {boundary}", f"small then go to {LABEL[a]}"])
            if c.path.endswith("!"):
                code.append(f"go to {LABEL[c.path[-2]]}")
            node = c.path[-1]
    assert seen == set(LEAF)
    assert sum(bool(t) and not t.endswith(" then") for t in code) <= budget
    return "\n".join(code) + "\n"


if __name__ == "__main__":
    chains = solve()
    for c in chains.values():
        print(c.src, c.path, c.length, c.penalty)
    print("Expected lines", 1145 + 5 + sum(c.penalty for c in chains.values()) / 99)
    Path(__file__).with_suffix(".fcj").write_text(emit(chains), encoding="utf-8")
    fused = solve(fuse=True)
    Path(__file__).with_name("fused.fcj").write_text(emit(fused, fuse=True), encoding="utf-8")

