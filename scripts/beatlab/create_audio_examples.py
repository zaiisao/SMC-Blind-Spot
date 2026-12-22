#!/usr/bin/env python3
"""Export short A/B/C FLAC excerpts for qualitative comparison."""

import argparse
import csv
import json
from pathlib import Path

import soundfile as sf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--offset", type=float, default=5.0)
    a = p.parse_args()
    records = json.loads(a.manifest.read_text())["recordings"]
    chosen = []
    index = []
    for ds in ("asap", "candombe", "groove_midi", "simac"):
        item = next((x for x in records if x["dataset_id"] == ds), None)
        if item:
            chosen.append(item)
    for item in chosen:
        rid = item["recording_id"]
        key = rid.replace("/", "__")
        for cond in ("A", "B", "C"):
            suffix = {"A": "original", "B": "native_mono", "C": "reconstructed"}[cond]
            src = a.run_dir / "audio" / key / f"{cond}_{suffix}.wav"
            data, sr = sf.read(src, dtype="float32", always_2d=True)
            start = min(int(a.offset * sr), max(0, len(data) - 1))
            stop = min(len(data), start + int(a.seconds * sr))
            out = a.output_dir / item["dataset_id"] / f"{key}_{cond}.flac"
            out.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out, data[start:stop], sr, format="FLAC", subtype="PCM_24")
            index.append(
                {
                    "recording_id": rid,
                    "dataset_id": item["dataset_id"],
                    "condition": cond,
                    "path": str(out),
                    "sample_rate": sr,
                    "channels": int(data.shape[1]),
                    "offset_seconds": start / sr,
                    "duration_seconds": (stop - start) / sr,
                }
            )
    if index:
        with (a.output_dir / "examples.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(index[0]))
            writer.writeheader()
            writer.writerows(index)
    print(f"exported {len(chosen) * 3} matched excerpts")


if __name__ == "__main__":
    main()
