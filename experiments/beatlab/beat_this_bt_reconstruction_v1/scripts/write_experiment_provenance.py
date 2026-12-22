#!/usr/bin/env python3
"""Write non-sensitive, exact provenance for the paired experiment."""

import argparse
import hashlib
import importlib.metadata as metadata
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def submodule_pin(path):
    return git("ls-tree", "HEAD", path).split()[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--device", default="cuda:2")
    a = p.parse_args()
    packages = {
        k: metadata.version(k)
        for k in ("torch", "torchaudio", "tensorflow", "spleeter", "librosa", "soxr", "soundfile")
    }
    selected = int(torch.device(a.device).index or 0)
    payload = {
        "experiment_id": "beat-this-to-beat-transformer-reconstruction-v1",
        "implementation_parent_commit": git("rev-parse", "HEAD"),
        "beat_this_parent_pin": submodule_pin("third-party/beat_this"),
        "beat_this_annotations_parent_pin": submodule_pin("third-party/beat_this_annotations"),
        "beat_this_inspected_source_commit": submodule_pin("third-party/beat_this"),
        "beat_this_active_submodule_commit": subprocess.check_output(
            ["git", "-C", str(ROOT / "third-party/beat_this"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "beat_transformer_commit": subprocess.check_output(
            ["git", "-C", str(ROOT / "third-party/Beat-Transformer"), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "beat_transformer_fold_0_checkpoint": {
            "path": "third-party/Beat-Transformer/checkpoint/fold_0_trf_param.pt",
            "sha256": sha(ROOT / "third-party/Beat-Transformer/checkpoint/fold_0_trf_param.pt"),
        },
        "spleeter": {
            "version": packages["spleeter"],
            "model_dir": "pretrained_models/5stems",
            "model_index_sha256": sha(ROOT / "pretrained_models/5stems/model.index"),
            "model_data_sha256": sha(ROOT / "pretrained_models/5stems/model.data-00000-of-00001"),
        },
        "research_environment": {
            "python": sys.executable,
            "packages": packages,
            "torch_cuda_available": torch.cuda.is_available(),
            "visible_cuda_device_count": torch.cuda.device_count(),
            "requested_device": a.device,
            "device_name": torch.cuda.get_device_name(selected)
            if torch.cuda.is_available()
            else None,
        },
        "metric_environment": {
            "python": "/home/sogang/mnt/db_2/anaconda3/envs/wavebeat/bin/python",
            "madmom": "0.16.1",
            "mir_eval": "0.8.2",
            "numpy": "1.19.5",
        },
        "manifest": {
            "path": str(a.manifest),
            "sha256": sha(a.manifest),
            "recordings": len(json.loads(a.manifest.read_text())["recordings"]),
        },
        "run_output_dir": str(a.run_dir),
        "training_launched": False,
        "notes": [
            "fold 0 used for all conditions; the selected evaluation datasets are absent from the native Beat Transformer training audio lists.",
            "the pretrained checkpoint training corpus does include SMC and GTZAN; no SMC/GTZAN recordings, annotations, or features are in this evaluation manifest.",
            "native Beat Transformer training script lists Ballroom, GTZAN, Hainsworth, SMC, Harmonix, and Carnatic/Carnetic data; no selected test dataset appears in those lists.",
            "the Beat This active submodule checkout has local modifications; reconstruction settings were inspected from the pinned source commit and no Beat This code was imported by the reconstruction.",
        ],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(a.output)


if __name__ == "__main__":
    main()
