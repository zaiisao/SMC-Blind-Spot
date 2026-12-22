#!/usr/bin/env python3
"""Run frozen Beat This reconstruction and native Beat Transformer evaluation.

The manifest is immutable input. Every recording/condition is written atomically
to a per-run cache, so interrupted experiments can resume without duplicate work.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "scripts/beatlab"))
from beat_transformer_infer import materialize_44100, run  # noqa: E402 - repository-relative import path is configured above.
from reconstruct_beat_this import reconstruct, roundtrip_error  # noqa: E402 - repository-relative import path is configured above.


def check_manifest(path: Path, expected: str):
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != expected:
        raise ValueError(f"frozen manifest hash mismatch: expected {expected}, got {got}")
    doc = json.loads(path.read_text())
    ids = [r["recording_id"] for r in doc["recordings"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate recording IDs in frozen manifest")
    if {r["dataset_id"].lower() for r in doc["recordings"]} & {"smc", "gtzan"}:
        raise ValueError("frozen manifest includes prohibited SMC/GTZAN recordings")
    for row in doc["recordings"]:
        for name, digest in (
            ("audio_path", "audio_sha256"),
            ("annotation_path", "annotation_sha256"),
        ):
            asset = Path(row[name])
            if not asset.is_file():
                raise FileNotFoundError(f"{row['recording_id']}: missing {name}: {asset}")
            h = hashlib.sha256()
            with asset.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != row[digest]:
                raise ValueError(f"{row['recording_id']}: {name} SHA-256 changed")
        with zipfile.ZipFile(row["feature_archive"]) as archive:
            member = archive.read(row["feature_key"] + ".npy")
        if hashlib.sha256(member).hexdigest() != row["feature_member_sha256"]:
            raise ValueError(f"{row['recording_id']}: selected feature member SHA-256 changed")
    return doc


def get_feature(row):
    with np.load(row["feature_archive"]) as z:
        return z[row["feature_key"]].astype(np.float32)


def prepare_conditions(row, feature, work: Path, seed: int, gl_iter: int, mel_iter: int):
    stem = row["recording_id"].replace("/", "__")
    a = work / "audio" / stem / "A_original.wav"
    b = work / "audio" / stem / "B_native_mono.wav"
    c = work / "audio" / stem / "C_reconstructed.wav"
    if not a.exists():
        materialize_44100(Path(row["audio_path"]), a)
    if not b.exists():
        materialize_44100(Path(row["audio_path"]), b, force_mono_22050=True)
    if not c.exists():
        wave = reconstruct(feature, seed=seed, gl_iterations=gl_iter, mel_iterations=mel_iter)
        rt = roundtrip_error(feature, wave)
        wave441 = soxr.resample(wave, 22050, 44100)
        sf.write(c, np.repeat(wave441[:, None], 2, axis=1), 44100, subtype="PCM_24")
    else:
        c441, _ = sf.read(c, dtype="float32", always_2d=True)
        c220 = soxr.resample(c441[:, 0], 44100, 22050)
        rt = roundtrip_error(feature, c220)
    return {"A": a, "B": b, "C": c}, rt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "configs/beatlab/experiments/beat_this_bt_reconstruction/recordings.json",
    )
    parser.add_argument(
        "--manifest-sha256",
        default="9bb50005a5884546e8189e69564c9ae7899dcf5754a9d90c67882cd1b96a0bb6",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--gl-iterations", type=int, default=64)
    parser.add_argument("--mel-iterations", type=int, default=80)
    parser.add_argument("--roundtrip-only", action="store_true")
    parser.add_argument(
        "--limit",
        type=int,
        help="process only the first N frozen recordings (for subset validation)",
    )
    args = parser.parse_args()
    doc = check_manifest(args.manifest, args.manifest_sha256)
    if not args.execute:
        print(
            json.dumps(
                {
                    "recordings": len(doc["recordings"]),
                    "conditions": ["A", "B", "C"],
                    "execute": False,
                    "output_dir": str(args.output_dir),
                }
            )
        )
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            f"requested {args.device}; PyTorch sees CUDA={torch.cuda.is_available()} ({torch.cuda.device_count()} devices)"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    recordings = doc["recordings"][: args.limit] if args.limit is not None else doc["recordings"]
    for row in recordings:
        feature = get_feature(row)
        waves, rt = prepare_conditions(
            row, feature, args.output_dir, args.seed, args.gl_iterations, args.mel_iterations
        )
        if args.roundtrip_only:
            rows.append({"recording_id": row["recording_id"], **rt})
            continue
        # These seven evaluation datasets are not present in the native
        # Beat Transformer training audio lists, so fold 0 is a fixed,
        # non-overlapping reference checkpoint for every condition.
        fold = 0
        for cond, path in waves.items():
            out = (
                args.output_dir
                / "predictions"
                / row["recording_id"].replace("/", "__")
                / f"{cond}.npz"
            )
            if out.exists() and "stem_mel" in np.load(out).files:
                with np.load(out) as z:
                    pred = {k: z[k] for k in z.files}
            else:
                pred = run(path, fold, args.device, ROOT, include_specs=True)
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    beat_activation=pred[0],
                    downbeat_activation=pred[1],
                    tempo_logits=pred[2],
                    tempo_bpm=pred[3],
                    stem_mel=pred[4],
                )
                tmp.replace(out)
                pred = {
                    "beat_activation": pred[0],
                    "downbeat_activation": pred[1],
                    "tempo_logits": pred[2],
                    "tempo_bpm": pred[3],
                    "stem_mel": pred[4],
                }
            rows.append(
                {
                    "recording_id": row["recording_id"],
                    "condition": cond,
                    "fold": fold,
                    "frames": len(pred["beat_activation"]),
                    "tempo_bpm": float(pred["tempo_bpm"]),
                    **rt,
                }
            )
    if rows:
        with (
            args.output_dir
            / ("roundtrip.csv" if args.roundtrip_only else "inference_inventory.csv")
        ).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
