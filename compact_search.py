"""Find the uniform remainder formula and replay the compact FCJ program."""

from math import isqrt
from pathlib import Path


def formulas():
    """Find y = (a*r)//(b*k+(c*r)//k), with a*r in range."""
    data = [(isqrt(x), x - isqrt(x)**2, isqrt(100*x) % 10) for x in range(1, 100)]
    # r/k <= 2. At x=99, y=9, so a<=95 implies 9*b+2*c<=190.
    for b in range(1, 22):
        for c in range(1, (190-9*b)//2+1):
            low, high = 1, 1727//18
            for k, r, y in data:
                if r == 0:
                    continue
                d = b*k+c*r//k
                low = max(low, (d*y+r-1)//r)
                high = min(high, (d*(y+1)-1)//r)
                if low > high:
                    break
            for a in range(low, high+1):
                yield a, b, c


def replay(path):
    """Execute just the instructions used here, checking all intermediate values."""
    labels, code = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.split()
        if not w:
            continue
        if w[0].isdigit():
            assert w[1] == "then" and w[0] not in labels
            labels[w[0]] = len(code)
            w = w[2:]
        if w:
            code.append(w)
    for w in code:
        if w[0] in ("go", "small", "large", "equal"):
            assert w[-1] in labels
    def one(x):
        registers, out = {}, {"X": [], "Y": []}
        m = None
        pc = n = peak = 0
        while n < 1000:
            w = code[pc]
            pc += 1
            op = w[0]
            if op in ("go", "small", "large", "equal"):
                assert op == "go" or m is not None
                if op == "go" or op == m:
                    pc = labels[w[-1]]
            else:
                _, to, p, src, q = w
                assert to == "to" and src == "from"
                if q == "N":
                    assert n == 0
                    v = x
                elif q in ("A", "B", "C"):
                    v = registers[q]
                else:
                    v = int(q)
                if op == "sgn":
                    if p in out:
                        out[p].append(v)
                    else:
                        registers[p] = v
                elif op == "cmp":
                    u = registers[p]
                    m = "large" if u > v else "small" if u < v else "equal"
                elif op == "mns":
                    registers[p] -= v
                elif op == "add":
                    registers[p] += v
                elif op == "ply":
                    registers[p] *= v
                elif op == "dvd":
                    u = registers[p]
                    registers[p] = (abs(u)//abs(v)) * (-1 if u*v < 0 else 1)
                else:
                    raise ValueError(w)
                peak = max(peak, *map(abs, registers.values()))
                assert peak <= 1727
            n += 1
            if pc == 0:
                d = isqrt(100*x)
                assert out == {"X": [d//10], "Y": [d%10]}, (x, out)
                return n, peak
        raise AssertionError("runaway loop")
    result = [one(x) for x in range(1, 100)]
    return len(code), sum(n for n, _ in result), max(v for _, v in result)


if __name__ == "__main__":
    print("Coefficients (a,b,c):", list(formulas()))
    print("Lines, total, peak:", replay(Path(__file__).with_name("compact.fcj")))
