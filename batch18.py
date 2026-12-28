"""Generate the optional 99-item straight-line FCJ program.

The default command only verifies a temporary copy. Pass a new .fcj path
to save a copy. No existing files are overwritten.
"""
from argparse import ArgumentParser
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from stage7_verify import DOMAIN, VM

ROOT = Path(__file__).resolve().parent


def generate():
    lines = (ROOT/"rational19.fcj").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "0 then" and lines[-1] == "go to 0"
    block = "\n".join(line for line in lines[1:-1] if line.strip())
    return "\n\n".join([block]*len(DOMAIN))+"\n"


def verify_batch():
    source = generate()
    with TemporaryDirectory() as folder:
        path = Path(folder)/"batch18.fcj"
        path.write_text(source, encoding="utf-8")
        batch = VM(path, line_limit=None)
        loop = VM("rational19.fcj")
        block = loop.code[:-1]
        assert len(block) == 18 and all(len(op) == 3 and op[0] != "cmp" for op in block)
        assert batch.code == block*len(DOMAIN) and not batch.labels
        for x in DOMAIN:
            assert loop.run([x])[0] == 19
        rng = Random(1727)
        for data in [list(DOMAIN), list(reversed(DOMAIN)),
                     *(rng.sample(DOMAIN, 99) for _ in range(50))]:
            lines, _ = batch.run(data, natural_end=True)
            assert lines == len(batch.code)
        return len(batch.code), lines, batch.peak


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, help="new output path, optional")
    args = parser.parse_args()
    n, cost, peak = verify_batch()
    print(f"Unrolled batch: source {n}, reads {cost}, peak {peak}, natural termination")
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(generate())
        print(f"Saved {args.output}")
