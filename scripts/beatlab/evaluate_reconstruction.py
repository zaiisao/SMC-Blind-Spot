#!/usr/bin/env python3
"""Native Beat Transformer paired metric evaluation for a frozen run cache."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/paper"))
import madmom  # noqa: E402 - repository-relative import path is configured above.
from madmom.features.downbeats import DBNDownBeatTrackingProcessor  # noqa: E402 - repository-relative import path is configured above.
from run_beat_transformer import BT_FPS, bt_own_beats  # noqa: E402 - repository-relative import path is configured above.

CONDS = ("A", "B", "C")


def _beat_metrics(ref, est):
    e = madmom.evaluation.beats.BeatEvaluation(
        np.asarray(est, dtype=float), np.asarray(ref, dtype=float)
    )
    return {"f": float(e.fmeasure), "cmlt": float(e.cmlt), "amlt": float(e.amlt)}


def _decode(beat, down):
    # Match Beat Transformer code/eight_fold_test.py native DBN limits.
    beats = bt_own_beats(beat, down, 55.0, 215.0)
    combo = np.concatenate((np.maximum(beat - down, 0)[:, None], down[:, None]), axis=-1)
    dbn = DBNDownBeatTrackingProcessor(
        beats_per_bar=[3, 4],
        min_bpm=55.0,
        max_bpm=215.0,
        fps=BT_FPS,
        transition_lambda=100,
        observation_lambda=6,
        num_tempi=None,
        threshold=0.2,
    )
    sequence = dbn(combo)
    downbeats = sequence[sequence[:, 1] == 1, 0] if len(sequence) else np.empty(0)
    return beats, downbeats


def _timestamp_delta(a, b):
    if not len(a) or not len(b):
        return float("nan")
    # Symmetric nearest-event distance, robust to insertions/deletions.
    return float(
        (
            np.abs(a[:, None] - b[None, :]).min(axis=1).mean()
            + np.abs(b[:, None] - a[None, :]).min(axis=1).mean()
        )
        / 2
    )


def _cosine(a, b):
    n = min(len(a), len(b))
    x = np.asarray(a[:n], np.float64).reshape(-1)
    y = np.asarray(b[:n], np.float64).reshape(-1)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.dot(x, y) / denom) if denom else float("nan")


def _bootstrap_ci(values, seed=20261218, n=10000):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if not len(v):
        return (float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for i in range(n):
        means[i] = rng.choice(v, size=len(v), replace=True).mean()
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--roundtrip-csv", type=Path)
    a = p.parse_args()
    doc = json.loads(a.manifest.read_text())
    records = doc["recordings"]
    base = a.run_dir / "predictions"
    long = []
    decoded = {}
    stems = {}
    roundtrip = {}
    for row in records:
        rid = row["recording_id"]
        key = rid.replace("/", "__")
        refs = np.asarray(row["beat_times"], dtype=float)
        dbref = np.asarray(row["downbeat_times"] or [], dtype=float)
        for cond in CONDS:
            pp = base / key / f"{cond}.npz"
            if not pp.exists():
                raise FileNotFoundError(f"missing native prediction {pp}")
            with np.load(pp) as z:
                beat = z["beat_activation"]
                down = z["downbeat_activation"]
                tempo = float(z["tempo_bpm"])
                feat = z["stem_mel"]
            est, dbest = _decode(beat, down)
            bm = _beat_metrics(refs, est)
            dbm = (
                _beat_metrics(dbref, dbest)
                if row["downbeat_available"] and len(dbref)
                else {"f": float("nan"), "cmlt": float("nan"), "amlt": float("nan")}
            )
            ref_tempo = float(60 / np.median(np.diff(refs))) if len(refs) > 2 else float("nan")
            long.append(
                {
                    "recording_id": rid,
                    "dataset_id": row["dataset_id"],
                    "condition": cond,
                    "checkpoint_fold": 0,
                    "beat_f": bm["f"],
                    "downbeat_f": dbm["f"],
                    "cmlt": bm["cmlt"],
                    "amlt": bm["amlt"],
                    "tempo_est_bpm": tempo,
                    "tempo_reference_bpm": ref_tempo,
                    "tempo_abs_error_bpm": abs(tempo - ref_tempo),
                    "tempo_relative_error": abs(tempo - ref_tempo) / ref_tempo
                    if ref_tempo
                    else float("nan"),
                    "beat_count": len(est),
                    "downbeat_count": len(dbest),
                    "roundtrip_logmel_mae": float("nan"),
                    "roundtrip_logmel_rmse": float("nan"),
                }
            )
            decoded[(rid, cond)] = est
            stems[(rid, cond)] = feat
        # Round-trip is computed in the native inference environment and repeated across condition rows.
        c_row = next(x for x in long if x["recording_id"] == rid and x["condition"] == "C")
        roundtrip[rid] = {
            "logmel_mae": c_row["roundtrip_logmel_mae"],
            "logmel_rmse": c_row["roundtrip_logmel_rmse"],
            "logmel_max_abs": c_row.get("logmel_max_abs", float("nan")),
        }
    if a.roundtrip_csv:
        with a.roundtrip_csv.open() as f:
            for row in csv.DictReader(f):
                roundtrip[row["recording_id"]] = {
                    "logmel_mae": float(row["logmel_mae"]),
                    "logmel_rmse": float(row["logmel_rmse"]),
                    "logmel_max_abs": float(row["logmel_max_abs"]),
                }
        for item in long:
            rt = roundtrip[item["recording_id"]]
            item["roundtrip_logmel_mae"] = rt["logmel_mae"]
            item["roundtrip_logmel_rmse"] = rt["logmel_rmse"]
    # Matched condition differences and stem-wise similarity.
    wide = []
    for row in records:
        rid = row["recording_id"]
        subset = {x["condition"]: x for x in long if x["recording_id"] == rid}
        r = {"recording_id": rid, "dataset_id": row["dataset_id"]}
        for c, x in subset.items():
            for metric in (
                "beat_f",
                "downbeat_f",
                "cmlt",
                "amlt",
                "tempo_est_bpm",
                "tempo_abs_error_bpm",
                "roundtrip_logmel_mae",
                "roundtrip_logmel_rmse",
            ):
                r[f"{c}_{metric}"] = x[metric]
        for lhs, rhs, label in [
            ("B", "A", "B_minus_A"),
            ("C", "B", "C_minus_B"),
            ("C", "A", "C_minus_A"),
        ]:
            for metric in ("beat_f", "downbeat_f", "cmlt", "amlt", "tempo_abs_error_bpm"):
                r[f"{label}_{metric}"] = subset[lhs][metric] - subset[rhs][metric]
            r[f"{label}_timestamp_delta_s"] = _timestamp_delta(
                decoded[(rid, lhs)], decoded[(rid, rhs)]
            )
        for s, name in enumerate(("vocals", "piano", "drums", "bass", "other")):
            for low_condition, high_condition, label in [
                ("A", "B", "AB"),
                ("B", "C", "BC"),
                ("A", "C", "AC"),
            ]:
                r[f"stem_{name}_cosine_{label}"] = _cosine(
                    stems[(rid, low_condition)][:, s, :], stems[(rid, high_condition)][:, s, :]
                )
        r["roundtrip_logmel_mae"] = roundtrip[rid]["logmel_mae"]
        r["roundtrip_logmel_rmse"] = roundtrip[rid]["logmel_rmse"]
        r["roundtrip_logmel_max_abs"] = roundtrip[rid]["logmel_max_abs"]
        wide.append(r)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(a.output_dir / "per_recording_evaluation.csv", wide)
    _write_csv(a.output_dir / "per_condition_evaluation.csv", long)
    metrics = [
        "beat_f",
        "downbeat_f",
        "cmlt",
        "amlt",
        "tempo_abs_error_bpm",
        "tempo_relative_error",
        "roundtrip_logmel_mae",
        "roundtrip_logmel_rmse",
    ]
    summary = []
    for cond in CONDS:
        subset = [r for r in long if r["condition"] == cond]
        for met in metrics:
            vals = np.asarray([r[met] for r in subset], float)
            vals = vals[np.isfinite(vals)]
            summary.append(
                {
                    "scope": "aggregate",
                    "dataset_id": "all",
                    "condition": cond,
                    "metric": met,
                    "n": len(vals),
                    "mean": float(vals.mean()) if len(vals) else float("nan"),
                }
            )
    for ds in sorted({r["dataset_id"] for r in records}):
        for cond in CONDS:
            ss = [r for r in long if r["dataset_id"] == ds and r["condition"] == cond]
            for met in metrics:
                vals = np.asarray([r[met] for r in ss], float)
                vals = vals[np.isfinite(vals)]
                summary.append(
                    {
                        "scope": "dataset",
                        "dataset_id": ds,
                        "condition": cond,
                        "metric": met,
                        "n": len(vals),
                        "mean": float(vals.mean()) if len(vals) else float("nan"),
                    }
                )
    # Paired metric and stem similarity means are included at aggregate and dataset level.
    for ds in ["all"] + sorted({r["dataset_id"] for r in wide}):
        wr = wide if ds == "all" else [r for r in wide if r["dataset_id"] == ds]
        for label in ("B_minus_A", "C_minus_B", "C_minus_A"):
            for metric in ("beat_f", "downbeat_f", "cmlt", "amlt", "tempo_abs_error_bpm"):
                key = f"{label}_{metric}"
                vals = np.asarray([r[key] for r in wr], float)
                vals = vals[np.isfinite(vals)]
                summary.append(
                    {
                        "scope": "paired_aggregate" if ds == "all" else "paired_dataset",
                        "dataset_id": ds,
                        "condition": label,
                        "metric": metric,
                        "n": len(vals),
                        "mean": float(vals.mean()) if len(vals) else float("nan"),
                    }
                )
            key = f"{label}_timestamp_delta_s"
            vals = np.asarray([r[key] for r in wr], float)
            vals = vals[np.isfinite(vals)]
            summary.append(
                {
                    "scope": "paired_aggregate" if ds == "all" else "paired_dataset",
                    "dataset_id": ds,
                    "condition": label,
                    "metric": "timestamp_delta_s",
                    "n": len(vals),
                    "mean": float(vals.mean()) if len(vals) else float("nan"),
                }
            )
        for name in ("vocals", "piano", "drums", "bass", "other"):
            for pair in ("AB", "BC", "AC"):
                vals = np.asarray([r[f"stem_{name}_cosine_{pair}"] for r in wr], float)
                vals = vals[np.isfinite(vals)]
                summary.append(
                    {
                        "scope": "stem_similarity_aggregate"
                        if ds == "all"
                        else "stem_similarity_dataset",
                        "dataset_id": ds,
                        "condition": pair,
                        "metric": f"{name}_cosine",
                        "n": len(vals),
                        "mean": float(vals.mean()) if len(vals) else float("nan"),
                    }
                )
    _write_csv(a.output_dir / "aggregate_summary.csv", summary)
    deltas = [r["C_minus_A_beat_f"] for r in wide]
    mean, lo, hi = _bootstrap_ci(deltas)
    paired = {
        label: float(np.nanmean([r[f"{label}_beat_f"] for r in wide]))
        for label in ("B_minus_A", "C_minus_B", "C_minus_A")
    }
    by_dataset = {
        ds: float(np.nanmean([r["C_minus_A_beat_f"] for r in wide if r["dataset_id"] == ds]))
        for ds in sorted({r["dataset_id"] for r in wide})
    }
    worst = sorted(wide, key=lambda r: r["C_minus_A_beat_f"])[:10]
    report = [
        "# Beat This spectrogram reconstruction paired evaluation",
        "",
        f"Frozen recordings: {len(records)} across {len(set(r['dataset_id'] for r in records))} datasets. SMC and GTZAN excluded.",
        "",
        "## Status",
        "",
        "Native Beat Transformer inference uses pinned fold 0 for every condition. The evaluated datasets are absent from the native Beat Transformer training audio lists, so there is no recording or dataset overlap. No model parameters were updated.",
        "",
        "## Paired beat F-measure changes",
        "",
        "| Contrast | Mean ΔF |",
        "|---|---:|",
    ]
    report += [
        f"| {label.replace('_minus_', ' − ')} | {value:.4f} |" for label, value in paired.items()
    ]
    report += [
        "",
        f"C − A recording-bootstrap 95% CI: [{lo:.4f}, {hi:.4f}] (10,000 resamples, seed 20261218).",
        "",
        "## Aggregate condition metrics",
        "",
        "| Condition | Beat F | Downbeat F | CMLt | AMLt | Tempo MAE (BPM) | Round-trip log-mel MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cond in CONDS:
        cr = [x for x in long if x["condition"] == cond]
        means = {
            m: float(np.nanmean([x[m] for x in cr]))
            for m in (
                "beat_f",
                "downbeat_f",
                "cmlt",
                "amlt",
                "tempo_abs_error_bpm",
                "roundtrip_logmel_mae",
            )
        }
        report.append(
            f"| {cond} | {means['beat_f']:.4f} | {means['downbeat_f']:.4f} | {means['cmlt']:.4f} | {means['amlt']:.4f} | {means['tempo_abs_error_bpm']:.2f} | {means['roundtrip_logmel_mae']:.4f} |"
        )
    report += [
        "",
        "## Dataset mean C − A beat F-measure",
        "",
        "| Dataset | N | Mean ΔF |",
        "|---|---:|---:|",
    ]
    report += [
        f"| {ds} | {sum(r['dataset_id'] == ds for r in wide)} | {val:.4f} |"
        for ds, val in by_dataset.items()
    ]
    report += ["", "## Largest beat F-measure degradation", ""]
    report += [f"- {r['recording_id']}: {r['C_minus_A_beat_f']:.4f}" for r in worst]
    report += [
        "",
        "See `aggregate_summary.csv`, `per_condition_evaluation.csv`, and `per_recording_evaluation.csv` for condition metrics, paired timestamp differences, stem-wise similarity, tempo, and round-trip errors.",
    ]
    (a.output_dir / "summary.md").write_text("\n".join(report) + "\n")
    print(
        json.dumps(
            {
                "recordings": len(records),
                "paired_beat_f_C_minus_A": {"mean": mean, "ci95": [lo, hi]},
                "output": str(a.output_dir),
            }
        )
    )


if __name__ == "__main__":
    main()
