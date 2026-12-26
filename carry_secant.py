"""Check every transition of the two-register warm start in carry_secant.fcj."""
from fractions import Fraction
from math import isqrt
from pathlib import Path


def load():
    code, marks = [], {}
    for line in Path(__file__).with_suffix('.fcj').read_text().splitlines():
        w = line.split()
        if not w:
            continue
        if w[0].isdigit():
            assert w[1:] == ['then'] and w[0] not in marks
            marks[w[0]] = len(code)
        else:
            code.append(w)
    return code, marks


def transition(code, marks, prev, x):
    # On return from an item d=10*k+t we require B=19*k, C=t.
    reg = {}
    pc = 0
    if prev:
        old = isqrt(100*prev)
        reg = {'B': 19*(old//10), 'C': old % 10}
        pc = marks['0']
    output = {'X': [], 'Y': []}
    read = False
    m = None
    peak = 0
    for cost in range(200):
        word = code[pc]
        pc += 1
        op = word[0]
        if op in ('equal', 'small', 'large', 'go'):
            assert op == 'go' or m is not None
            if op == 'go' or op == m:
                pc = marks[word[-1]]
            continue
        _, _, p, _, q = word
        if q == 'N':
            if read:
                assert pc-1 == marks['0']
                d = isqrt(100*x)
                assert output == {'X': [d//10], 'Y': [d % 10]}
                assert reg['B'] == 19*(d//10) and reg['C'] == d % 10
                return cost, peak
            val = x
            read = True
        elif q in ('A', 'B', 'C'):
            val = reg[q]
        else:
            val = int(q)
        if p in output:
            assert op == 'sgn'
            output[p].append(val)
        elif op == 'sgn':
            reg[p] = val
        elif op == 'cmp':
            m = 'equal' if reg[p] == val else 'small' if reg[p] < val else 'large'
        elif op == 'ply':
            reg[p] *= val
        elif op == 'dvd':
            assert val and reg[p] >= 0 and val > 0
            reg[p] //= val
        elif op == 'add':
            reg[p] += val
        elif op == 'mns':
            reg[p] -= val
        else:
            raise ValueError(op)
        peak = max(peak, *(abs(v) for v in reg.values()))
        assert peak <= 1727
    raise RuntimeError((prev, x))


def iterations(x, p):
    it = 1
    while (q := (x + p*(p+1)) // (2*p+1)) != p:
        p = q
        it += 1
    assert p == isqrt(x)
    return it


def main():
    # The direct version uses a tangent to the square: F ~ 2*sqrt(x).
    # Find offsets whose entire bin profile gives the right integer part.
    def valid(x, c):
        f = (x+c)//6
        return f and (x+f*f//4)//f == isqrt(x)

    offsets = [c for c in range(1, 100) if all(valid(x, c) for x in range(1, 100))]
    assert offsets == [31, 32]
    print('carry_once.fcj: valid offsets for F=(x+c)//6:', offsets)
    for z in range(7):
        for x in range(1, 100):
            f = (x+31+z//4)//6
            k = (x+f*f//4)//f
            r = x-k*k
            updated = 3*r//k
            assert 0 <= updated <= 6
            assert 10*k+74*r//(15*k+updated) == isqrt(100*x)

    for k in range(1, 10):
        for t in range(1, 11):
            assert (20*k*t+t*t+99)//100 == (19*k*t+t*t-t+99)//95
    code, marks = load()
    total = peak = 0
    domain = range(1, 100)
    for prev in range(100):
        for x in domain:
            n, m = transition(code, marks, prev, x)
            if prev != x:
                total += n
            peak = max(peak, m)
    score = Fraction(total, 99)
    print(len(code), 'lines, max abs', peak, 'expected', score, '=', float(score))
    # Replacing the warm start by B=7 immediately after each read saves two
    # startup instructions and two per item. Additional savings are from fewer
    # iterations, never from the fractional loop which is unchanged.
    cold = sum(5*int(isqrt(100*x) % 10)+11*iterations(x, 7)+14 for x in domain)
    assert all(sum(iterations(x, p)-iterations(x, 7) for x in domain if x != prev) >= 0
               for prev in range(100) for p in range(1, 11))
    print('With fixed initial p=7, expected', cold)


if __name__ == '__main__':
    main()
