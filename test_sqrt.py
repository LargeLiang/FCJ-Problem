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
    def test_rational_parameters(self):
        from rational_search import ALL, LOW, HIGH, x_params, y_params, nested, fractional
        for inputs, counts in [(LOW, (236, 27)), (HIGH, (12, 6)), (ALL, (0, 0))]:
            self.assertEqual((len(list(x_params(inputs))), len(list(y_params(inputs)))), counts)
        self.assertEqual(list(fractional()), [(71, -3, 13, 1, 3)])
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
        for name, size, total, peak in [("rational.fcj", 21, 2079, 1278),
                                        ("newton21.fcj", 21, 2079, 1332),
                                        ("compact17.fcj", 17, 2787, 1278)]:
            with self.subTest(program=name):
                self.assertEqual(certify(name, verbose=False), (size, total))
                vm = VM(name)
                for x in range(1, 100):
                    n, _ = vm.run([x])
                    self.assertEqual(n, 21 if size == 21 else 53-4*isqrt(x))
                self.assertEqual(vm.peak, peak)
                if size == 21:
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
