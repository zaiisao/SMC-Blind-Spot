"""One page per SMC excerpt: ground truth vs predictions, with the beat activations.

Baseline: Beat This (held-out fold checkpoint) + its peak picking.
Best:     the same tracker on the original and on the DDA-adapted audio (Stable Audio 3,
          noise 0.05), probabilities averaged (DDA self-ensembling), decoded with CASM.

Panels: Beat This input spectrogram | beat activations (original, adapted, ensemble) with
ground-truth beats | ground truth and both systems' beats. Pages are ordered by the best
system's change in CMLt (worst first); page 1 summarises. Activations are saved to
OUT/activations.npz for reuse.

    python scripts/dda/plot_smc_best.py --adapted cache/dda/full/n0.05_w0 --out cache/plots/smc_best
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_rerender import ANN, SMC_AUDIO, scores, tags  # noqa: E402

sys.path.insert(0, str(Path.home() / "jaehoon" / "beat_this"))
from beat_this.inference import Audio2Frames  # noqa: E402
from beat_this.model.postprocessor import Postprocessor  # noqa: E402
from casm_beat_tracking import CASMProcessor  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FPS = 50


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return y.mean(1), sr


def main(args):
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    adapted = ROOT / args.adapted
    fold_of = dict(l.split() for l in (ANN / "8-folds.split").read_text().splitlines() if l.strip())
    peak = Postprocessor(type="minimal", fps=FPS)
    casm = CASMProcessor(input_type="logits")
    trackers, recs, acts = {}, [], {}
    for f in sorted(SMC_AUDIO.glob("smc_*.wav")):
        stem, fold = f.stem, int(fold_of[f.stem])
        if fold not in trackers:
            trackers[fold] = Audio2Frames(f"fold{fold}", device=f"cuda:{args.gpu}")
        a2f = trackers[fold]
        y0, sr0 = load(f)
        y1, sr1 = load(adapted / f.name)
        spect = a2f.signal2spect(y0, sr0).cpu().numpy()                    # (T, 128)
        b0, d0 = a2f(y0, sr0)
        b1, d1 = a2f(y1, sr1)
        n = min(len(b0), len(b1))
        p0, p1 = b0[:n].sigmoid(), b1[:n].sigmoid()
        pe = (p0 + p1) / 2
        de = (d0[:n].sigmoid() + d1[:n].sigmoid()) / 2
        logit = lambda p: torch.logit(p.clamp(1e-6, 1 - 1e-6))
        base = np.asarray(peak(b0, d0)[0])
        best = casm(np.stack([logit(pe).double().cpu().numpy(), logit(de).double().cpu().numpy()], 1))[:, 0]
        ref = np.loadtxt(ANN / "annotations" / "beats" / f"{stem}.beats", ndmin=2)[:, 0]
        s0, s1 = scores(ref, base), scores(ref, best)
        acts[stem] = np.stack([p0.cpu().numpy(), p1.cpu().numpy(), pe.cpu().numpy()])
        recs.append(dict(stem=stem, fold=fold, spect=spect[:n], p0=p0.cpu().numpy(), p1=p1.cpu().numpy(),
                         pe=pe.cpu().numpy(), ref=ref, base=base, best=best, s0=s0, s1=s1,
                         tags=sorted(tags(stem))))
        print(f"{stem}: F {s0['F']:.3f}->{s1['F']:.3f}  CMLt {s0['CMLt']:.3f}->{s1['CMLt']:.3f}", flush=True)
    np.savez_compressed(out / "activations.npz", **acts)

    recs.sort(key=lambda r: r["s1"]["CMLt"] - r["s0"]["CMLt"])
    pdf_path = out / "smc_best_vs_baseline.pdf"
    with PdfPages(pdf_path) as pdf:
        # summary page
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for ax, m in zip(axes, ("F", "CMLt", "AMLt")):
            x = np.array([r["s0"][m] for r in recs])
            yb = np.array([r["s1"][m] for r in recs])
            ax.scatter(x, yb, s=12, alpha=0.7)
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set(xlabel=f"baseline {m}", ylabel=f"best {m}", xlim=(0, 1), ylim=(0, 1),
                   title=f"{m}: {100 * x.mean():.1f} -> {100 * yb.mean():.1f}  "
                         f"(up {np.sum(yb > x + 0.005)}, down {np.sum(yb < x - 0.005)})")
        fig.suptitle("SMC, 217 excerpts: Beat This + peak picking (baseline) vs "
                     "DDA ensemble + CASM (best); each point is one excerpt")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        for r in recs:
            t = np.arange(len(r["p0"])) / FPS
            fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(16, 8.5), sharex=True,
                                             gridspec_kw={"height_ratios": [2, 2, 1]})
            a1.imshow(r["spect"].T, origin="lower", aspect="auto", cmap="magma",
                      extent=(0, len(r["spect"]) / FPS, 0, 128))
            a1.set_ylabel("mel band")
            for b in r["ref"]:
                a1.axvline(b, color="cyan", lw=0.5, alpha=0.6)
            a2.plot(t, r["p0"], lw=0.8, label="original")
            a2.plot(t, r["p1"], lw=0.8, alpha=0.8, label="adapted (DDA)")
            a2.plot(t, r["pe"], lw=1.2, color="k", label="ensemble")
            for b in r["ref"]:
                a2.axvline(b, color="green", lw=0.6, alpha=0.5)
            a2.axhline(0.5, color="gray", ls=":", lw=0.8)
            a2.set(ylabel="beat probability", ylim=(0, 1.02))
            a2.legend(loc="upper right", fontsize=8, ncol=3)
            a3.eventplot([r["ref"], r["base"], r["best"]], lineoffsets=[2, 1, 0], linelengths=0.8,
                         colors=["green", "tab:blue", "k"])
            a3.set_yticks([2, 1, 0], ["ground truth", "baseline", "best"])
            a3.set_xlabel("time (s)")
            s0, s1 = r["s0"], r["s1"]
            fig.suptitle(
                f"{r['stem']} (fold {r['fold']})   F {s0['F']:.2f}->{s1['F']:.2f}   "
                f"CMLt {s0['CMLt']:.2f}->{s1['CMLt']:.2f}   AMLt {s0['AMLt']:.2f}->{s1['AMLt']:.2f}\n"
                f"tags: {', '.join(r['tags']) or '(none)'}", fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"wrote {pdf_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapted", default="cache/dda/full/n0.05_w0")
    p.add_argument("--out", default="cache/plots/smc_best")
    p.add_argument("--gpu", type=int, default=0)
    main(p.parse_args())
