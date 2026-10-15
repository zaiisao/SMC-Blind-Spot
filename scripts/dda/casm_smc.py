"""Which SMC excerpts does CASM (He et al., 2026) help? Beat This peak picking vs CASM decoding.

Each excerpt is scored by the official Beat This fold checkpoint that held its fold out.
Writes OUT/eval.csv with original_* (peak picking) and rerender_* (CASM) columns, so
scripts/dda/tag_effects.py gives the per-tag effect of CASM.

    python scripts/dda/casm_smc.py --out cache/casm_smc --gpu 0
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_rerender import ANN, SMC_AUDIO, scores  # noqa: E402

sys.path.insert(0, str(Path.home() / "jaehoon" / "beat_this"))
from beat_this.inference import Audio2Frames  # noqa: E402
from beat_this.model.postprocessor import Postprocessor  # noqa: E402
from casm_beat_tracking import CASMProcessor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main(args):
    out = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fold_of = dict(l.split() for l in (ANN / "8-folds.split").read_text().splitlines() if l.strip())
    peak = Postprocessor(type="minimal", fps=50)
    casm = CASMProcessor(input_type="logits")
    trackers, rows = {}, []
    for f in sorted(SMC_AUDIO.glob("smc_*.wav")):
        stem, fold = f.stem, int(fold_of[f.stem])
        if fold not in trackers:
            trackers[fold] = Audio2Frames(f"fold{fold}", device=f"cuda:{args.gpu}")
        y, sr = sf.read(f, dtype="float32", always_2d=True)
        b, d = trackers[fold](y.mean(1), sr)
        ref = np.loadtxt(ANN / "annotations" / "beats" / f"{stem}.beats", ndmin=2)[:, 0]
        row = {"piece": stem, "fold": fold}
        for k, v in scores(ref, peak(b, d)[0]).items():
            row[f"original_{k}"] = v
        ev = casm(np.stack([b.double().cpu().numpy(), d.double().cpu().numpy()], 1))
        for k, v in scores(ref, ev[:, 0]).items():
            row[f"rerender_{k}"] = v
        rows.append(row)
    with open(out / "eval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for m in ("F", "CMLt", "AMLt"):
        o = np.array([r[f"original_{m}"] for r in rows])
        c = np.array([r[f"rerender_{m}"] for r in rows])
        d = c - o
        print(f"{m:5s} peak picking {100 * o.mean():5.1f}  CASM {100 * c.mean():5.1f}  "
              f"({100 * d.mean():+.1f}, t={d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):+.2f}, "
              f"up {np.sum(d > 0.005)} / down {np.sum(d < -0.005)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="cache/casm_smc")
    p.add_argument("--gpu", type=int, default=0)
    main(p.parse_args())
