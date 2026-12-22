#!/usr/bin/env python3
"""Compute exact 22.05 kHz reconstructed-waveform round-trip errors per frozen track."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/beatlab"))
from reconstruct_beat_this import reconstruct, roundtrip_error  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--gl-iterations", type=int, default=64)
    p.add_argument("--mel-iterations", type=int, default=80)
    a = p.parse_args()
    digest = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    if digest != a.manifest_sha256:
        raise ValueError(f"manifest hash mismatch: {digest}")
    doc = json.loads(a.manifest.read_text())
    rows = []
    for item in doc["recordings"]:
        with np.load(item["feature_archive"]) as z:
            ref = z[item["feature_key"]].astype(np.float32)
        wave = reconstruct(
            ref,
            seed=a.seed,
            gl_iterations=a.gl_iterations,
            mel_iterations=a.mel_iterations,
            device=a.device,
        )
        rows.append(
            {
                "recording_id": item["recording_id"],
                "dataset_id": item["dataset_id"],
                **roundtrip_error(ref, wave, a.device),
            }
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} exact reconstruction round-trip rows to {a.output}")


if __name__ == "__main__":
    main()
