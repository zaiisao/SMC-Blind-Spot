#!/usr/bin/env python3
"""Small external controlled-training loop for pinned CASM backbones.

This is deliberately named a BeatLab recipe: the CASM release publishes its
inference backbones and checkpoints, but not the MSCNN/TCN training program.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

ROOT = Path(__file__).resolve().parents[2]
CASM = ROOT / "third-party/casm-beat-tracking"
BEATTHIS = CASM / "mirex2026/third_party/beat_this"


def build_model(architecture: str, hyper: dict[str, Any]) -> torch.nn.Module:
    if architecture == "mscnn":
        source = BEATTHIS / "beat_this/model/multiscale_cnn.py"
        spec = importlib.util.spec_from_file_location("_beatlab_casm_multiscale_cnn", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        MultiscaleMultitaskCNN = module.MultiscaleMultitaskCNN
        allowed = {
            "spect_dim",
            "channels",
            "n_layers",
            "kernel_sizes",
            "dilation_cycle",
            "dropout",
            "sum_head",
        }
        unknown = sorted(set(hyper) - allowed)
        if unknown:
            raise ValueError(f"unknown MSCNN model hyperparameters: {unknown}")
        kwargs = {k: hyper[k] for k in allowed if k in hyper}
        for key in ("kernel_sizes", "dilation_cycle"):
            if key in kwargs:
                kwargs[key] = tuple(kwargs[key])
        return MultiscaleMultitaskCNN(**kwargs)
    if architecture == "tcn":
        import sys

        sys.path.insert(0, str(CASM / "mirex2026"))
        from mirex_pipeline.tcn_model import BeatTCN

        allowed = {
            "spect_dim",
            "channels",
            "kernel_size",
            "dilations",
            "dropout",
            "sum_head",
            "frequency_adapter",
            "original_spect_dim",
        }
        unknown = sorted(set(hyper) - allowed)
        if unknown:
            raise ValueError(f"unknown TCN model hyperparameters: {unknown}")
        kwargs = {k: hyper[k] for k in allowed if k in hyper}
        if "dilations" in kwargs:
            kwargs["dilations"] = tuple(kwargs["dilations"])
        return BeatTCN(**kwargs)
    raise ValueError(f"unknown architecture {architecture}")


def native_shift_tolerant_loss():
    """Load the clean parent-pinned Beat This loss, bypassing its dirty worktree."""
    import subprocess
    import types

    revision = subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD:third-party/beat_this"], text=True
    ).strip()
    source = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT / "third-party/beat_this"),
            "show",
            f"{revision}:beat_this/model/loss.py",
        ],
        text=True,
    )
    module = types.ModuleType("_beatlab_pinned_beat_this_loss")
    exec(compile(source, f"BeatThis@{revision}:beat_this/model/loss.py", "exec"), module.__dict__)
    return module.ShiftTolerantBCELoss


class FeatureDataset(Dataset):
    def __init__(self, manifest: dict, role: str, *, frames: int, augmentations: dict, seed: int):
        self.rows = [row for row in manifest["recordings"].values() if row["role"] == role]
        self.frames = int(frames)
        self.is_training = role == "train"
        self.augmentations = augmentations if role == "train" else {}
        self.rng = np.random.default_rng(seed)
        self.archives = {}
        if not self.rows:
            raise ValueError(f"partition has no {role} recordings")

    def __len__(self):
        return len(self.rows)

    def _feature(self, row, variant):
        source = row["features"]
        name = "track.npy" if variant == ("base", 0) else f"track_{variant[0]}{variant[1]}.npy"
        if source["kind"] == "npy":
            path = source["path"] if name == "track.npy" else source["augmentation_paths"][name]
            return np.load(path, mmap_mode="r", allow_pickle=False)
        import zipfile

        archive_path = source["path"]
        if archive_path not in self.archives:
            self.archives[archive_path] = zipfile.ZipFile(archive_path)
        key = source["key"] if name == "track.npy" else source["augmentation_keys"][name]
        with self.archives[archive_path].open(key) as member:
            return np.load(member, allow_pickle=False)

    def __getitem__(self, index):
        row = self.rows[index]
        variant = ("base", 0)
        stretch = 0
        groups = []
        if self.augmentations.get("pitch"):
            cfg = self.augmentations["pitch"]
            groups.append(
                [("ps", value) for value in range(int(cfg["min"]), int(cfg["max"]) + 1) if value]
            )
        if self.augmentations.get("tempo"):
            cfg = self.augmentations["tempo"]
            groups.append(
                [
                    ("ts", value)
                    for value in range(int(cfg["min"]), int(cfg["max"]) + 1, int(cfg["stride"]))
                    if value
                ]
            )
        groups = [group for group in groups if group]
        if groups and self.rng.random() < float(self.augmentations.get("probability", 1.0)):
            selected_group = groups[int(self.rng.integers(len(groups)))]
            variant = selected_group[int(self.rng.integers(len(selected_group)))]
            if variant[0] == "ts":
                stretch = variant[1]
        feature = self._feature(row, variant)
        if feature.ndim != 2 or feature.shape[1] != 128:
            raise ValueError(
                f"{row['recording_id']} feature must have shape (frames,128), got {feature.shape}"
            )
        # Beat This target construction uses round(time * 50), clips to the
        # selected interval, and marks one frame per event.
        beats = np.asarray(row["beat_times"], dtype=np.float64)
        if stretch:
            beats = beats / (1.0 + stretch / 100.0)
        beat_positions = row.get("beat_positions")
        if beat_positions is None:
            positions = np.zeros(len(beats), dtype=np.int64)
        else:
            positions = np.asarray([position or 0 for position in beat_positions], dtype=np.int64)
        length = int(len(feature))
        take = min(length, self.frames)
        start = (
            int(self.rng.integers(0, length - take + 1))
            if self.is_training and length > take
            else 0
        )
        x = np.asarray(feature[start : start + take], dtype=np.float32).copy()
        beat_target = np.zeros(take, dtype=np.float32)
        db_target = np.zeros(take, dtype=np.float32)
        frame = np.rint(beats * 50.0).astype(np.int64) - start
        valid = (frame >= 0) & (frame < take)
        beat_target[frame[valid]] = 1.0
        db_valid = valid & (positions[: len(frame)] == 1)
        db_target[frame[db_valid]] = 1.0
        padding = np.zeros(self.frames, dtype=np.float32)
        padding[:take] = 1
        if take < self.frames:
            x = np.pad(x, ((0, self.frames - take), (0, 0)))
            beat_target = np.pad(beat_target, (0, self.frames - take))
            db_target = np.pad(db_target, (0, self.frames - take))
        if self.is_training:
            mask_cfg = self.augmentations.get("mask")
            if mask_cfg and self.rng.random() < float(mask_cfg.get("probability", 1.0)):
                count = int(
                    self.rng.integers(
                        int(mask_cfg.get("min_count", 1)), int(mask_cfg.get("max_count", 1)) + 1
                    )
                )
                for _ in range(count):
                    width = int(
                        self.rng.integers(
                            max(1, round(mask_cfg.get("min_len", 0.1) * 50)),
                            max(1, round(mask_cfg.get("max_len", 0.5) * 50)) + 1,
                        )
                    )
                    width = min(width, take)
                    at = int(self.rng.integers(0, max(1, take - width + 1)))
                    x[at : at + width] = 0
        downbeat_mask = float(bool(row["downbeat_available"]))
        return (
            torch.from_numpy(x),
            torch.from_numpy(beat_target),
            torch.from_numpy(db_target),
            torch.from_numpy(padding),
            torch.tensor(downbeat_mask),
            row["recording_id"],
        )


def estimate_pos_weights(manifest: dict, max_weight: float = 100.0):
    rows = [row for row in manifest["recordings"].values() if row["role"] == "train"]
    total_frames = {"beat": 0, "downbeat": 0}
    positives = {"beat": 0, "downbeat": 0}
    for row in rows:
        frames = int(row["features"]["shape"][0])
        total_frames["beat"] += frames
        positions = row.get("beat_positions") or []
        times = np.asarray(row["beat_times"], dtype=np.float64)
        beat_idx = np.unique(np.rint(times * 50).astype(np.int64))
        positives["beat"] += int(np.sum((beat_idx >= 0) & (beat_idx < frames)))
        if row["downbeat_available"]:
            total_frames["downbeat"] += frames
            db_times = times[np.asarray(positions, dtype=np.int64)[: len(times)] == 1]
            db_idx = np.unique(np.rint(db_times * 50).astype(np.int64))
            positives["downbeat"] += int(np.sum((db_idx >= 0) & (db_idx < frames)))
    result = {}
    for task in positives:
        if positives[task] == 0:
            result[task] = 1.0
        else:
            result[task] = min(
                max_weight, max(1.0, (total_frames[task] - positives[task]) / positives[task])
            )
    return result


def seed_data_worker(worker_id: int):
    info = get_worker_info()
    if info is not None:
        info.dataset.rng = np.random.default_rng(torch.initial_seed() % (2**32))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=("mscnn", "tcn"), required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--recipe", default="beatlab_controlled_shift_tolerant_bce_v1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config-json", default="{}")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.recipe != "beatlab_controlled_shift_tolerant_bce_v1":
        raise ValueError(f"unsupported training recipe: {args.recipe}")
    cfg = json.loads(args.config_json)
    allowed_config = {
        "epochs",
        "scheduler_epochs",
        "batch_size",
        "train_frames",
        "learning_rate",
        "weight_decay",
        "tolerance",
        "max_pos_weight",
        "gradient_clip",
        "num_workers",
        "allow_reduced_excerpt",
        "augmentations",
        "model",
    }
    unknown_config = sorted(set(cfg) - allowed_config)
    if unknown_config:
        raise ValueError(f"unknown controlled-training hyperparameters: {unknown_config}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device("cuda")
    else:
        raise RuntimeError("CASM smoke/training commands require CUDA; CPU fallback is disabled")
    manifest = json.loads(Path(args.manifest).read_text())
    train_frames = int(cfg.get("train_frames", 1500))
    if train_frames != 1500 and not cfg.get("allow_reduced_excerpt", False):
        raise ValueError(
            "CASM native input excerpt is 1500 frames (30 seconds); reduced values require allow_reduced_excerpt"
        )
    hyper = dict(cfg.get("model", {}))
    compatibility_signature = {
        "architecture": args.architecture,
        "recipe": args.recipe,
        "seed": args.seed,
        "model_hyperparameters": hyper,
        "training_config": {key: value for key, value in cfg.items() if key != "epochs"},
        "partition": manifest.get("partition"),
        "recordings": {
            recording_id: {
                key: row.get(key)
                for key in (
                    "dataset_id",
                    "role",
                    "annotation_sha256",
                    "beat_times",
                    "beat_positions",
                    "downbeat_available",
                )
            }
            for recording_id, row in sorted(manifest["recordings"].items())
        },
        "upstream_casm_revision": subprocess.check_output(
            ["git", "-C", str(CASM), "rev-parse", "HEAD"], text=True
        ).strip(),
        "upstream_beat_this_revision": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD:third-party/beat_this"], text=True
        ).strip(),
    }
    model = build_model(args.architecture, hyper).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    start_epoch = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state.get("architecture") != args.architecture or state.get("recipe") != args.recipe:
            raise ValueError("resume checkpoint architecture or recipe does not match this run")
        if state.get("compatibility_signature") != compatibility_signature:
            raise ValueError(
                "resume checkpoint scientific configuration, dataset annotations, or source revisions do not match this run"
            )
        model.load_state_dict(state["model_state"], strict=True)
        optimizer.load_state_dict(state["optimizer_state"])
        start_epoch = int(state["epoch"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        if state.get("numpy_rng_state") is not None:
            np.random.set_state(state["numpy_rng_state"])
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])
    pos_weights = estimate_pos_weights(manifest, float(cfg.get("max_pos_weight", 100)))
    ShiftTolerantBCELoss = native_shift_tolerant_loss()
    beat_loss = ShiftTolerantBCELoss(
        pos_weight=pos_weights["beat"], tolerance=int(cfg.get("tolerance", 3))
    )
    downbeat_loss = ShiftTolerantBCELoss(
        pos_weight=pos_weights["downbeat"], tolerance=int(cfg.get("tolerance", 3))
    )
    epochs = int(cfg.get("epochs", 1))
    if args.resume and epochs <= start_epoch:
        raise ValueError(
            f"resume epoch limit {epochs} must be greater than checkpoint epoch {start_epoch}"
        )
    augmentations = cfg.get("augmentations", {})
    train = FeatureDataset(
        manifest, "train", frames=train_frames, augmentations=augmentations, seed=args.seed
    )
    validation = FeatureDataset(
        manifest, "validation", frames=train_frames, augmentations={}, seed=args.seed
    )
    if args.resume and state.get("dataset_rng_state") is not None:
        train.rng.bit_generator.state = state["dataset_rng_state"]
    generator = torch.Generator().manual_seed(args.seed)
    if args.resume and state.get("loader_rng_state") is not None:
        generator.set_state(state["loader_rng_state"])
    workers = int(cfg.get("num_workers", 0))
    train_loader = DataLoader(
        train,
        batch_size=int(cfg.get("batch_size", 1)),
        shuffle=True,
        num_workers=workers,
        generator=generator,
        worker_init_fn=seed_data_worker,
    )
    val_loader = DataLoader(
        validation,
        batch_size=1,
        shuffle=False,
        num_workers=workers,
        worker_init_fn=seed_data_worker,
    )
    scheduler_epochs = int(cfg.get("scheduler_epochs", epochs))
    if scheduler_epochs < epochs:
        raise ValueError("scheduler_epochs must be at least the configured total epochs")
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, scheduler_epochs))
    if args.resume and state.get("scheduler_state"):
        sched.load_state_dict(state["scheduler_state"])
    output = Path(args.output_dir)
    ckpt_dir = output / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(start_epoch, epochs):
        model.train()
        totals = []
        for spect, target_b, target_db, padding, db_mask, _ in train_loader:
            spect = spect.to(device)
            target_b = target_b.to(device)
            target_db = target_db.to(device)
            padding = padding.to(device)
            db_mask = db_mask.to(device).unsqueeze(-1)
            pred = model(spect)
            mask_b = padding
            mask_db = padding * db_mask
            loss_b = beat_loss(pred["beat"], target_b, mask_b)
            loss_db = downbeat_loss(pred["downbeat"], target_db, mask_db)
            loss = loss_b + loss_db
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss on epoch {epoch + 1}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError(f"nonfinite gradient on epoch {epoch + 1}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("gradient_clip", 1.0)))
            optimizer.step()
            totals.append(float(loss.detach().cpu()))
        model.eval()
        vals = []
        with torch.no_grad():
            for spect, target_b, target_db, padding, db_mask, _ in val_loader:
                spect = spect.to(device)
                target_b = target_b.to(device)
                target_db = target_db.to(device)
                padding = padding.to(device)
                db_mask = db_mask.to(device).unsqueeze(-1)
                pred = model(spect)
                vals.append(
                    float(
                        (
                            beat_loss(pred["beat"], target_b, padding)
                            + downbeat_loss(pred["downbeat"], target_db, padding * db_mask)
                        ).cpu()
                    )
                )
        sched.step()
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(totals)),
            "validation_loss": float(np.mean(vals)),
            "lr": optimizer.param_groups[0]["lr"],
            "device": str(device),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        checkpoint = {
            "schema": "beatlab.casm-checkpoint.v1",
            "architecture": args.architecture,
            "recipe": args.recipe,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": sched.state_dict(),
            "epoch": epoch + 1,
            "seed": args.seed,
            "model_hyperparameters": hyper,
            "training_config": cfg,
            "pos_weights": pos_weights,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
            "manifest": manifest,
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "dataset_rng_state": train.rng.bit_generator.state,
            "loader_rng_state": generator.get_state(),
            "upstream_casm_revision": subprocess.check_output(
                ["git", "-C", str(CASM), "rev-parse", "HEAD"], text=True
            ).strip(),
            "compatibility_signature": compatibility_signature,
        }
        for dest in (ckpt_dir / f"epoch-{epoch + 1:04d}.pt", ckpt_dir / "latest.pt"):
            fd, tmp = tempfile.mkstemp(prefix="ckpt-", suffix=".pt", dir=ckpt_dir)
            os.close(fd)
            try:
                torch.save(checkpoint, tmp)
                os.replace(tmp, dest)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
    (output / "training-history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
