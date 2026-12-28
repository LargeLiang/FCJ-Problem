"""Regression checks. Run python -m unittest -v in this directory."""

import unittest
from fractions import Fraction
from itertools import chain
from math import isqrt
from pathlib import Path
from random import Random

from verify import check, load

HERE = Path(__file__).parent


def run(code, labels, data):
    """Independent whole-batch replay, including the failed final read."""
    xout, yout = [], []
    a = m = None
    pc = reads = lines = 0
    while lines < 5000:
        inst = code[pc]
        pc += 1
        op = inst[0]
        if op == "go" or op == m:
            pc = labels[inst[1]]
        elif len(inst) == 3:
            _, p, v = inst
            if v == "N":
                if reads == len(data):
                    return lines, xout, yout
                v = data[reads]
                reads += 1
            elif v == "A":
                v = a
            if p == "X":
                xout.append(v)
            elif p == "Y":
                yout.append(v)
            elif op == "sgn":
                a = v
            elif op == "cmp":
                m = "equal" if a == v else "large" if a > v else "small"
            elif op == "mns":
                a -= v
            elif op == "add":
                a += v
            elif op == "ply":
                a *= v
            elif op == "dvd":
                a = int(a/v)
            assert -1727 <= a <= 1727
        lines += 1
    raise AssertionError("Run did not stop")


def extremes():
    # For adaptive.fcj, the previous input selects a root. Arrange each
    # favorable pair type consecutively, then fill the remaining places.
    sl = [1, 2, 3, *range(16, 36)]
    zl = list(range(4, 16))
    sm = list(range(49, 64))
    zm = list(range(36, 49))
    zh = list(range(64, 100))
    alternate = lambda a, b: list(chain.from_iterable(zip(a, b)))
    shortest = alternate(zh, sl)+[zh[23]]+zl+alternate(sm, zh[24:])+sm[12:]+zm
    longest = sl+alternate(zl, sm)+sm[12:]+zm+zh
    return shortest, longest


class Programs(unittest.TestCase):
    def test_reuse_bound(self):
        from reuse_bound import TAGS, certify, form, leading_minors
        from quadratic_search import quadratic, verify
        self.assertEqual(list(leading_minors([[2, 3], [3, 4]])), [2, -1])
        # Control case with x,k*k,k. The known fraction must pass all
        # the inequalities, so this matrix cannot be positive definite.
        data = [(x, isqrt(100*x)%10, (1, x, isqrt(x)**2, isqrt(x))) for x in range(1, 100)]
        m = form(data, {})
        v = (-3, 71, -71, 0, 3, 1, -1, 13)
        self.assertLess(sum(m[i][j]*v[i]*v[j] for i in range(8) for j in range(8)), 0)
        self.assertLessEqual(min(leading_minors(m)), 0)
        self.assertEqual(certify(), (46, dict.fromkeys(TAGS, 72)))
        params = list(quadratic())
        self.assertEqual(len(set(params)), 267)
        self.assertEqual(sum((f.e, f.f) == (1, 0) for f in params), 29)
        verify(params)

    def test_affine_tails(self):
        from collections import Counter
        from affine_search import Formula, affine, short_forms, verify
        params = list(affine())
        self.assertEqual(len(set(params)), 238)
        self.assertEqual(Counter(f.g for f in params), {1: 228, 2: 10})
        self.assertEqual(sum(f.b == 0 for f in params), 1)
        self.assertEqual(list(short_forms(params)), [(Formula(71, 0, -3, 13, 1, 3), 3)])
        self.assertEqual(list(short_forms(params, t=-1)), [])
        verify(params)

    def test_joint_search(self):
        from collections import Counter
        from tempfile import TemporaryDirectory
        from joint_search import Root, Tail, compatible, descending, roots, straight, tails, validate
        from stage7_verify import VM
        prefixes, endings = list(roots()), list(tails())
        self.assertEqual(Counter(p.u for p in prefixes), {3: 6, 4: 8, 5: 42, 6: 16})
        self.assertEqual(endings, [Tail(3, 71, -216, 13)])
        validate(prefixes, endings)
        matches = list(compatible(prefixes, endings))
        self.assertEqual(matches, [(Root(3, m, 24, 180), endings[0]) for m in range(462, 468)])
        self.assertEqual(straight(*matches[0]).split(), (HERE/"rational19.fcj").read_text().split())
        self.assertEqual(descending(endings[0]).split(), (HERE/"compact16.fcj").read_text().split())
        with TemporaryDirectory() as folder:
            for p, t in matches:
                path = Path(folder)/f"m{p.m}.fcj"
                path.write_text(straight(p, t), encoding="utf-8")
                machine = VM(path)
                for x in range(1, 100):
                    self.assertEqual(machine.run([x])[0], 19)
                self.assertEqual(machine.peak, 1491)

    def test_uniform_and_unrolled(self):
        from tempfile import TemporaryDirectory
        from batch18 import generate, verify_batch
        from stage7_verify import VM
        from uniform_bound import check_uniform
        self.assertEqual(check_uniform(verbose=False), (67, 13, 1287))
        self.assertEqual(check(HERE/"uniform13.fcj", False), (67, 1287))
        self.assertEqual(verify_batch(), (1782, 1782, 1491))
        example = (HERE/"examples"/"batch18.fcj").read_text(encoding="utf-8")
        self.assertEqual(example, generate())
        with TemporaryDirectory() as folder:
            path = Path(folder)/"batch18.fcj"
            path.write_text(generate(), encoding="utf-8")
            with self.assertRaises(AssertionError):
                VM(path)
            unrolled = VM(path, line_limit=None)
            with self.assertRaisesRegex(AssertionError, "natural termination"):
                unrolled.run(range(1, 99), natural_end=True)
            with self.assertRaisesRegex(AssertionError, "unread batch"):
                unrolled.run(range(1, 101), natural_end=True)

    def test_published_cases(self):
        from csv import reader
        from stage7_verify import DOMAIN, VM
        names = ("rational19", "compact16", "uniform13")
        with (HERE/"verification"/"cases.csv").open(encoding="utf-8", newline="") as f:
            header, *rows = reader(f)
        self.assertEqual(header, ["x", "X", "Y"] + [
            f"{name}_{metric}" for name in names for metric in ("reads", "peak")])
        self.assertEqual(len(rows), len(DOMAIN))
        for x, row in zip(DOMAIN, rows):
            expected = [x, *divmod(isqrt(100*x), 10)]
            for name in names:
                vm = VM(name+".fcj")
                reads, _ = vm.run([x])
                expected.extend((reads, vm.peak))
            self.assertEqual(list(map(int, row)), expected)

    def test_source_bound_witnesses(self):
        from short_bound import witnesses
        states, ways, surviving, sources, block = witnesses()
        self.assertEqual((states, ways), (1320903770112, 231183328784973364800))
        self.assertEqual((surviving, sources, len(block)), (57, 15, 16))

    def test_all_ordered_pairs(self):
        from stage7_verify import DOMAIN, VM
        for name, cost in (("rational19.fcj", lambda x: 19),
                           ("compact16.fcj", lambda x: 52-4*isqrt(x)),
                           ("uniform13.fcj", lambda x: 13)):
            machine = VM(name)
            for a in DOMAIN:
                for b in DOMAIN:
                    if a != b:
                        self.assertEqual(machine.run([a, b])[0], cost(a)+cost(b))

    def test_rational_parameters(self):
        from rational_search import ALL, LOW, HIGH, x_params, y_params, nested, fractional
        for inputs, counts in [(LOW, (236, 27)), (HIGH, (12, 6)), (ALL, (0, 0))]:
            self.assertEqual((len(list(x_params(inputs))), len(list(y_params(inputs)))), counts)
        self.assertEqual(list(fractional()), [(71, -3, 13, 1, 3)])
        self.assertEqual(list(fractional(translated=True)), [(71, -3, 13, 1, 3)])
        choices = list(nested())
        self.assertEqual(len(choices), 86)
        self.assertIn((24, 5, 505, 141, 22), choices)
        for u, s, m, v, t in choices:
            for x in ALL:
                k = (x+v-m//((x+u)//s))//t
                r = x-k*k
                num = 71*r-3
                digit = (abs(num)//(13*k+r+3)) * (-1 if num < 0 else 1)
                self.assertEqual((k, digit), divmod(isqrt(100*x), 10))

    def test_short_programs(self):
        from stage7_verify import VM, certify
        from compact_search import replay
        for name, size, total, peak in [("rational19.fcj", 19, 1881, 1491),
                                        ("compact16.fcj", 16, 2688, 1491),
                                        ("rational.fcj", 21, 2079, 1278),
                                        ("newton21.fcj", 21, 2079, 1332),
                                        ("compact17.fcj", 17, 2787, 1278)]:
            with self.subTest(program=name):
                self.assertEqual(certify(name, verbose=False), (size, total))
                self.assertEqual(replay(HERE/name), (size, total, peak))
                vm = VM(name)
                for x in range(1, 100):
                    n, _ = vm.run([x])
                    expected = size if size in (19, 21) else size+4*(9-isqrt(x))
                    self.assertEqual(n, expected)
                self.assertEqual(vm.peak, peak)
                if size in (19, 21):
                    self.assertEqual([op for op in vm.code if len(op) == 2], [("go", 0)])
                    self.assertFalse(any(op[0] == "cmp" for op in vm.code))

    def test_stage7(self):
        from stage7_verify import certify
        for name, keep, size, expected in (
            ("compact", "", 18, 2886), ("direct", "", 22, 2178),
            ("mix_20", "", 20, 3084), ("carry_once", "C", 24, 2278),
            ("previous_square", "BC", 29, Fraction(108398, 33)),
            ("carry_secant", "BC", 33, Fraction(55438, 9)),
            ("fused", "", 100, Fraction(113924, 99)),
            ("reciprocal", "BC", 100, 1181),
        ):
            with self.subTest(program=name):
                self.assertEqual(certify(name+".fcj", keep, False), (size, expected))

    def test_costs(self):
        self.assertEqual(check(HERE/"fixed.fcj", False), (98, 1155))
        self.assertEqual(check(HERE/"adaptive.fcj", False), (100, Fraction(113924, 99)))

    def test_permutations(self):
        rng = Random(1727)
        domain = list(range(1, 100))
        fixed = load(HERE/"fixed.fcj")
        adaptive = load(HERE/"adaptive.fcj")
        for data in [*extremes(), domain, domain[::-1],
                     *(rng.sample(domain, 99) for _ in range(250))]:
            self.assertEqual(sorted(data), domain)
            d = [isqrt(100*x) for x in data]
            high = [t//10 for t in d]
            low = [t%10 for t in d]
            delta = sum(2*((y >= 64)-(y <= 35)) for x, y in zip(data, data[1:])
                        if 4 <= x <= 15 or 36 <= x <= 48 or x >= 64)
            self.assertEqual(run(*fixed, data), (1155, high, low))
            self.assertEqual(run(*adaptive, data), (1150+delta, high, low))
        self.assertEqual([run(*adaptive, p)[0] for p in extremes()], [1080, 1222])

    def test_all_leaf_programs(self):
        from optimize import arithmetic
        for k in range(1, 10):
            for l in range(k*k, (k+1)**2):
                for h in range(l, (k+1)**2):
                    for x in range(l, h+1):
                        a = x
                        for cmd in arithmetic(l, h):
                            op, _, p, _, q = cmd.split()
                            v = a if q == "A" else int(q)
                            if p == "Y":
                                self.assertEqual(v, isqrt(100*x) % 10)
                            elif op == "add":
                                a += v
                            elif op == "mns":
                                a -= v
                            elif op == "dvd":
                                a = int(a/v)
                            elif op == "ply":
                                a *= v
                            else:
                                self.fail(cmd)
                            self.assertLessEqual(abs(a), 1727)


if __name__ == "__main__":
    unittest.main()
