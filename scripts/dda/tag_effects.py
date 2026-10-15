"""Per-tag effect of an adaptation arm: mean paired change (adapted - original) per SMC tag.

    python scripts/dda/tag_effects.py cache/dda/full/n0.05_w0/eval.csv [--metric F] [--vs cache/dda/full/roundtrip/eval.csv]
--vs compares against another arm's adapted scores instead of the original audio.
"""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

TAGS = Path(__file__).resolve().parents[2] / "smc_metadata" / "tags"


def tags(stem):
    f = TAGS / f"{stem.upper()}.tag"
    lines = [l.strip().strip("()") for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return {l for l in lines if not re.fullmatch(r"[a-z]\d+", l)}


def main(args):
    rows = {r["piece"]: r for r in csv.DictReader(open(args.csv))}
    base = {r["piece"]: r for r in csv.DictReader(open(args.vs))} if args.vs else None
    m = args.metric
    d = {}
    for p, r in rows.items():
        ref = float(base[p][f"rerender_{m}"]) if base else float(r[f"original_{m}"])
        d[p] = 100 * (float(r[f"rerender_{m}"]) - ref)
    groups = defaultdict(list)
    for p in d:
        for t in tags(p):
            groups[t].append(p)
    allv = np.array(list(d.values()))
    print(f"{m}, adapted - {'other arm' if base else 'original'}: all n={len(allv)} mean {allv.mean():+.2f}, "
          f"up {np.sum(allv > 0.5)} / down {np.sum(allv < -0.5)}")
    print(f"{'tag':45s}{'n':>4s}{'with':>8s}{'without':>9s}{'diff':>7s}{'t':>7s}")
    for t, ps in sorted(groups.items(), key=lambda x: -len(x[1])):
        if len(ps) < args.min_n:
            continue
        a = np.array([d[p] for p in ps])
        b = np.array([d[p] for p in d if p not in set(ps)])
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        print(f"{t[:44]:45s}{len(a):4d}{a.mean():+8.2f}{b.mean():+9.2f}{a.mean() - b.mean():+7.2f}{(a.mean() - b.mean()) / se:+7.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("--metric", default="F", choices=("F", "CMLt", "AMLt"))
    p.add_argument("--vs", default=None)
    p.add_argument("--min-n", type=int, default=10)
    main(p.parse_args())
