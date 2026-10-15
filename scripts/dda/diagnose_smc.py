"""Per-excerpt diagnostics for SMC: what changes between the baseline and the best system.

Saves OUT/diagnostics.pkl (activations, beats of every arm, energy) and OUT/diagnostics.csv.
Arms: base (original + peak picking), ens_peak (ensemble + peak picking),
      orig_casm (original + CASM), best (ensemble + CASM).
Per arm: F/CMLt/AMLt, metrical level relative to the annotation (median-IBI ratio),
phase (share of predictions near annotated off-beats), hits / misses / extras at +-70 ms.
Per excerpt: share of annotated beats in near-silent frames (energy < 5 % of the excerpt's
95th percentile), activation at annotated beats vs elsewhere.

    python scripts/dda/diagnose_smc.py --gpu 0
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_rerender import ANN, SMC_AUDIO, scores, tags  # noqa: E402

sys.path.insert(0, str(Path.home() / "jaehoon" / "beat_this"))
from beat_this.inference import Audio2Frames  # noqa: E402
from beat_this.model.postprocessor import Postprocessor  # noqa: E402
from casm_beat_tracking import CASMProcessor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FPS, TOL = 50, 0.07


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return y.mean(1), sr


def match(ref, est):
    """hits / misses / extras at +-70 ms (greedy one-to-one), after trimming the first 5 s"""
    ref, est = ref[ref >= 5], est[est >= 5]
    used, hits = np.zeros(len(est), bool), 0
    for r in ref:
        if len(est) == 0:
            break
        d = np.abs(est - r)
        d[used] = np.inf
        j = int(np.argmin(d))
        if d[j] <= TOL:
            used[j] = True
            hits += 1
    return hits, len(ref) - hits, int((~used).sum())


def level(ref, est):
    """median predicted IBI / median annotated IBI: ~1 same level, ~0.5 double tempo, ~2 half"""
    if len(est) < 3 or len(ref) < 3:
        return np.nan
    return float(np.median(np.diff(est)) / np.median(np.diff(ref)))


def offbeat_share(ref, est):
    """share of predictions within 70 ms of an annotated off-beat (midpoint of two beats)"""
    mids = (ref[:-1] + ref[1:]) / 2
    est = est[est >= 5]
    if len(est) == 0 or len(mids) == 0:
        return np.nan
    return float(np.mean([np.min(np.abs(mids - e)) <= TOL for e in est]))


def main(args):
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    adapted = ROOT / args.adapted
    fold_of = dict(l.split() for l in (ANN / "8-folds.split").read_text().splitlines() if l.strip())
    peak = Postprocessor(type="minimal", fps=FPS)
    casm = CASMProcessor(input_type="logits")
    logit = lambda p: torch.logit(p.clamp(1e-6, 1 - 1e-6))
    trackers, recs = {}, []
    for f in sorted(SMC_AUDIO.glob("smc_*.wav")):
        stem, fold = f.stem, int(fold_of[f.stem])
        if fold not in trackers:
            trackers[fold] = Audio2Frames(f"fold{fold}", device=f"cuda:{args.gpu}")
        a2f = trackers[fold]
        y0, sr0 = load(f)
        y1, sr1 = load(adapted / f.name)
        spect = a2f.signal2spect(y0, sr0).cpu().numpy()
        b0, d0 = a2f(y0, sr0)
        b1, d1 = a2f(y1, sr1)
        n = min(len(b0), len(b1))
        b0, d0, b1, d1 = b0[:n], d0[:n], b1[:n], d1[:n]
        be = logit((b0.sigmoid() + b1.sigmoid()) / 2)
        de = logit((d0.sigmoid() + d1.sigmoid()) / 2)
        cas = lambda b, d: casm(np.stack([b.double().cpu().numpy(), d.double().cpu().numpy()], 1))[:, 0]
        arms = {"base": np.asarray(peak(b0, d0)[0]), "ens_peak": np.asarray(peak(be, de)[0]),
                "orig_casm": cas(b0, d0), "best": cas(be, de)}
        ref = np.loadtxt(ANN / "annotations" / "beats" / f"{stem}.beats", ndmin=2)[:, 0]
        energy = np.log1p(np.expm1(spect[:n]).sum(1))                     # frame energy proxy
        thr = 0.05 * np.percentile(np.expm1(spect[:n]).sum(1), 95)
        quiet = np.expm1(spect[:n]).sum(1) < thr
        ref_frames = np.clip(np.round(ref * FPS).astype(int), 0, n - 1)
        pe = be.sigmoid().cpu().numpy()
        near = np.zeros(n, bool)
        for fr in ref_frames:
            near[max(0, fr - 3):fr + 4] = True
        rec = {"stem": stem, "fold": fold, "tags": sorted(tags(stem)), "ref": ref, "arms": arms,
               "p0": b0.sigmoid().cpu().numpy(), "p1": b1.sigmoid().cpu().numpy(), "pe": pe,
               "energy": energy, "quiet_ref_share": float(quiet[ref_frames].mean()),
               "act_at_ref": float(pe[ref_frames].mean()), "act_elsewhere": float(pe[~near].mean()),
               "gt_bpm": float(60 / np.median(np.diff(ref)))}
        for arm, est in arms.items():
            s = scores(ref, est)
            h, m, e = match(ref, est)
            rec[arm] = {**s, "level": level(ref, est), "offbeat": offbeat_share(ref, est),
                        "hits": h, "misses": m, "extras": e, "n_est": int(np.sum(est >= 5))}
        recs.append(rec)
        print(stem, flush=True)
    with open(out / "diagnostics.pkl", "wb") as fh:
        pickle.dump(recs, fh)
    cols = ["stem", "fold", "gt_bpm", "quiet_ref_share", "act_at_ref", "act_elsewhere"]
    with open(out / "diagnostics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols + [f"{a}_{k}" for a in ("base", "ens_peak", "orig_casm", "best")
                           for k in ("F", "CMLt", "AMLt", "level", "offbeat", "hits", "misses", "extras")]
                   + ["tags"])
        for r in recs:
            w.writerow([r[c] for c in cols] + [r[a][k] for a in ("base", "ens_peak", "orig_casm", "best")
                                               for k in ("F", "CMLt", "AMLt", "level", "offbeat", "hits", "misses", "extras")]
                       + ["; ".join(r["tags"])])
    print(f"wrote {out}/diagnostics.pkl and .csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapted", default="cache/dda/full/n0.05_w0")
    p.add_argument("--out", default="cache/diagnostics")
    p.add_argument("--gpu", type=int, default=0)
    main(p.parse_args())
