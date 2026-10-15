"""Score re-rendered SMC excerpts against the ORIGINAL annotations with Beat This.

Each excerpt is scored by the official Beat This fold checkpoint that held its fold out,
so every one of the 217 excerpts is unseen by its tracker. Three arms per excerpt:
  original   -- the excerpt as is
  rerender   -- the re-rendered excerpt (scripts/dda/rerender_smc.py)
  ensemble   -- DDA's self-ensembling: the two frame-wise probabilities averaged
Decoding is Beat This's minimal peak picking. A timing check reports the lag that best
aligns the two onset-strength envelopes (should be ~0 if re-rendering kept the timing).
Results are split by the SMC tags (weak onsets vs metrical ambiguity).

    python scripts/dda/eval_rerender.py cache/rerender/melody_dyn --gpu 0
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import librosa
import mir_eval
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path.home() / "jaehoon" / "beat_this"))
from beat_this.inference import Audio2Frames
from beat_this.model.postprocessor import Postprocessor

ROOT = Path(__file__).resolve().parents[2]
SMC_AUDIO = Path("/disk1/jaehoon/dataset_store/audio_by_stem/smc")
ANN = Path.home() / "jaehoon" / "beatFM" / "data_beatthis" / "annotations" / "smc"
TAGS = ROOT / "smc_metadata" / "tags"
WEAK = {"missing bass", "lack of transient sounds", "quiet accompaniment"}
AMBIGUOUS = {"ambiguity of metrical level"}


def tags(stem):
    f = TAGS / f"{stem.upper()}.tag"
    if not f.exists():
        return set()
    lines = [l.strip().strip("()") for l in f.read_text().splitlines() if l.strip()]
    return {l for l in lines if not re.fullmatch(r"[a-z]\d+", l)}


def scores(ref, est):
    ref = mir_eval.beat.trim_beats(ref)
    est = mir_eval.beat.trim_beats(np.asarray(est, float))
    _, cmlt, _, amlt = mir_eval.beat.continuity(ref, est)
    return {"F": mir_eval.beat.f_measure(ref, est), "CMLt": cmlt, "AMLt": amlt}


def onset_lag_ms(a, b, sr=22050, hop=220):
    """lag (ms) of b relative to a that maximises onset-envelope correlation, within +-200 ms"""
    oa = librosa.onset.onset_strength(y=a, sr=sr, hop_length=hop)
    ob = librosa.onset.onset_strength(y=b, sr=sr, hop_length=hop)
    n = min(len(oa), len(ob))
    oa, ob = oa[:n] - oa[:n].mean(), ob[:n] - ob[:n].mean()
    max_lag = int(0.2 * sr / hop)
    lags = range(-max_lag, max_lag + 1)
    corr = [np.dot(oa[max(0, -l):n - max(0, l)], ob[max(0, l):n - max(0, -l)]) for l in lags]
    best = int(np.argmax(corr))
    return 1000 * list(lags)[best] * hop / sr, float(corr[best] / (np.linalg.norm(oa) * np.linalg.norm(ob) + 1e-9))


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return y.mean(1), sr


def main(args):
    rdir = (ROOT / args.rerender_dir) if not Path(args.rerender_dir).is_absolute() else Path(args.rerender_dir)
    fold_of = dict(l.split() for l in (ANN / "8-folds.split").read_text().splitlines() if l.strip())
    post = Postprocessor(type="minimal", fps=50)
    if args.casm:                                      # CASM decoding (He et al., 2026) instead of peak picking
        from casm_beat_tracking import CASMProcessor
        _casm = CASMProcessor(input_type="logits")

        def post(b, d):
            ev = _casm(np.stack([b.double().cpu().numpy(), d.double().cpu().numpy()], 1))
            return ev[:, 0], ev[ev[:, 1] == 1, 0]
    trackers = {}
    rows = []
    for f in sorted(rdir.glob("smc_*.wav")):
        stem = f.stem
        fold = int(fold_of[stem])
        if fold not in trackers:
            trackers[fold] = Audio2Frames(f"fold{fold}", device=f"cuda:{args.gpu}")
        a2f = trackers[fold]
        ref = np.loadtxt(ANN / "annotations" / "beats" / f"{stem}.beats", ndmin=2)[:, 0]
        orig, sr0 = load(SMC_AUDIO / f"{stem}.wav")
        new, sr1 = load(f)
        logits = {}
        for arm, (y, sr) in {"original": (orig, sr0), "rerender": (new, sr1)}.items():
            b, d = a2f(y, sr)
            logits[arm] = (b.float(), d.float())
        n = min(len(logits["original"][0]), len(logits["rerender"][0]))
        avg = lambda i: torch.logit(((logits["original"][i][:n].sigmoid() + logits["rerender"][i][:n].sigmoid()) / 2)
                                    .clamp(1e-6, 1 - 1e-6))
        logits["ensemble"] = (avg(0), avg(1))
        row = {"piece": stem, "fold": fold}
        for arm, (b, d) in logits.items():
            beats, _ = post(b, d)
            for k, v in scores(ref, beats).items():
                row[f"{arm}_{k}"] = v
        y0 = librosa.resample(orig, orig_sr=sr0, target_sr=22050)
        y1 = librosa.resample(new, orig_sr=sr1, target_sr=22050)
        row["onset_lag_ms"], row["onset_corr"] = onset_lag_ms(y0, y1)
        t = tags(stem)
        row["weak_onset"] = int(bool(t & WEAK))
        row["ambiguous"] = int(bool(t & AMBIGUOUS))
        rows.append(row)
        print(f"{stem} fold{fold}  F orig {row['original_F']:.3f}  rerender {row['rerender_F']:.3f}  "
              f"ens {row['ensemble_F']:.3f}  lag {row['onset_lag_ms']:+.0f} ms", flush=True)

    out = rdir / ("eval_casm.csv" if args.casm else "eval.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def summary(sel, name):
        if not sel:
            return
        print(f"\n{name} (n={len(sel)})")
        for m in ("F", "CMLt", "AMLt"):
            o = np.array([r[f"original_{m}"] for r in sel])
            line = f"  {m:5s} original {100 * o.mean():5.1f}"
            for arm in ("rerender", "ensemble"):
                x = np.array([r[f"{arm}_{m}"] for r in sel])
                diff = x - o
                t = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)) + 1e-12)
                line += f" | {arm} {100 * x.mean():5.1f} ({100 * diff.mean():+.1f}, t={t:+.2f})"
            print(line)

    summary(rows, "all")
    summary([r for r in rows if r["weak_onset"] and not r["ambiguous"]], "weak-onset tags, not ambiguous")
    summary([r for r in rows if r["ambiguous"]], "ambiguous metrical level")
    summary([r for r in rows if not r["weak_onset"] and not r["ambiguous"]], "neither")
    lags = np.array([r["onset_lag_ms"] for r in rows])
    print(f"\nonset lag rerender vs original: median {np.median(lags):+.0f} ms, |lag| <= 20 ms in "
          f"{np.mean(np.abs(lags) <= 20):.0%}; median envelope correlation "
          f"{np.median([r['onset_corr'] for r in rows]):.2f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rerender_dir")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--casm", action="store_true", help="decode with CASM instead of peak picking")
    main(p.parse_args())
