"""BeatLab adapters for the released CASM MSCNN and StructBeat TCN models.

The backbones are imported from their pinned upstream repositories at runtime;
the training loop is explicitly the BeatLab controlled-training recipe, since
the CASM release does not include its original backbone trainer.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from beatlab.adapters.base import RunContext
from beatlab.datasets.registry import Recording, annotation_digest, validate_annotation
from beatlab.partitions.engine import validate_partition_policy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASM_ROOT = PROJECT_ROOT / "third-party/casm-beat-tracking"
PINNED_BEATTHIS = CASM_ROOT / "mirex2026/third_party/beat_this"
TRAIN_SCRIPT = PROJECT_ROOT / "scripts/beatlab/casm_train.py"
INFER_SCRIPT = PROJECT_ROOT / "scripts/beatlab/casm_infer.py"
MODEL_IDS = {"mscnn_casm": "mscnn", "tcn_casm": "tcn"}


class CASMBackboneAdapter:
    """Adapter for one pinned CASM architecture and BeatLab run interface."""

    def __init__(self, python_executable: str | Path | None = None, *, name: str | None = None):
        if name not in MODEL_IDS:
            raise ValueError(f"unsupported CASM model adapter: {name}")
        self.name = name
        self.architecture = MODEL_IDS[name]
        self.python_executable = Path(python_executable or sys.executable).expanduser().resolve()

    def pinned_revision(self) -> str:
        revision = subprocess.check_output(
            [
                "git",
                "-C",
                str(PROJECT_ROOT),
                "rev-parse",
                "HEAD:third-party/casm-beat-tracking",
            ],
            text=True,
        ).strip()
        active_revision = subprocess.check_output(
            ["git", "-C", str(CASM_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        if active_revision != revision:
            raise RuntimeError(
                f"CASM source checkout does not match parent pin: expected {revision}, found {active_revision}"
            )
        status = subprocess.check_output(
            ["git", "-C", str(CASM_ROOT), "status", "--porcelain", "--untracked-files=all"],
            text=True,
        )
        if status:
            raise RuntimeError("CASM source checkout has unverified local changes")
        return revision

    def environment_requirements(self) -> dict[str, str]:
        return {
            "python": str(self.python_executable),
            "torch": "CUDA-enabled PyTorch",
            "native_repository": str(CASM_ROOT),
            "feature_contract": "Beat This 128-bin log-Mel, 50 fps",
        }

    def execution_environment(self, context: RunContext) -> dict[str, str]:
        return {
            "PYTHONPATH": os.pathsep.join(
                [str(PINNED_BEATTHIS), str(CASM_ROOT / "mirex2026"), str(CASM_ROOT / "casm/src")]
            )
        }

    @staticmethod
    def _feature_members(record: Recording, augmentations: dict[str, Any]) -> list[str]:
        names = ["track.npy"]
        pitch = augmentations.get("pitch")
        tempo = augmentations.get("tempo")
        if pitch:
            names += [
                f"track_ps{i}.npy" for i in range(int(pitch["min"]), int(pitch["max"]) + 1) if i
            ]
        if tempo:
            names += [
                f"track_ts{i}.npy"
                for i in range(int(tempo["min"]), int(tempo["max"]) + 1, int(tempo["stride"]))
                if i
            ]
        return names

    def prepare_data(self, context: RunContext) -> Path:
        import zipfile

        import numpy as np

        if not context.records:
            raise ValueError(f"{self.name} requires registry records")
        by_id = {record.recording_id: record for record in context.records}
        members = context.partition["recordings"]
        selected = [rid for role in ("train", "validation", "test") for rid in members[role]]
        if len(selected) != len(set(selected)):
            raise ValueError("partition contains duplicate recording IDs across roles")
        registry_ids = [record.recording_id for record in context.records]
        if len(registry_ids) != len(set(registry_ids)):
            raise ValueError("registry contains duplicate recording IDs")
        missing = sorted(set(selected) - set(by_id))
        if missing:
            raise ValueError(f"partition references unknown recording IDs: {missing[:10]}")
        validate_partition_policy(context.partition, by_id)
        policy_exclusions = set(context.partition.get("policy", {}).get("exclude_datasets", []))
        leaks = sorted(rid for rid in selected if by_id[rid].dataset_id in policy_exclusions)
        if leaks:
            raise ValueError(f"partition violates declared dataset exclusions: {leaks[:10]}")
        augmentation = context.config.get("augmentation", {})
        unknown_augmentations = sorted(
            set(augmentation) - {"pitch", "tempo", "mask", "probability"}
        )
        if unknown_augmentations:
            raise ValueError(f"unsupported CASM augmentation settings: {unknown_augmentations}")
        if not 0 <= float(augmentation.get("probability", 1.0)) <= 1:
            raise ValueError("augmentation probability must be in [0,1]")
        for key in ("pitch", "tempo"):
            limits = augmentation.get(key)
            if limits and int(limits["min"]) > int(limits["max"]):
                raise ValueError(f"{key} augmentation min must not exceed max")
            if key == "tempo" and limits and int(limits.get("stride", 0)) <= 0:
                raise ValueError("tempo augmentation stride must be positive")
        mask_cfg = augmentation.get("mask")
        if mask_cfg and mask_cfg.get("kind", "zero") != "zero":
            raise ValueError("controlled CASM mask augmentation currently supports kind: zero")
        out = context.output_dir / "native_data"
        out.mkdir(parents=True, exist_ok=True)
        rows = {}
        archive_members: dict[str, dict[str, zipfile.ZipInfo]] = {}
        archive_handles: dict[str, zipfile.ZipFile] = {}
        for rid in selected:
            rec = by_id[rid]
            validate_annotation(rec)
            beat_times = [float(value) for value in rec.beat_times]
            if any(not math.isfinite(value) or value < 0 for value in beat_times) or any(
                a > b for a, b in zip(beat_times, beat_times[1:])
            ):
                raise ValueError(f"invalid or unsorted beat annotation times for {rid}")
            beat_positions = list(rec.beat_positions) if rec.beat_positions is not None else None
            downbeat_available = rec.downbeat_available
            feat = Path(rec.feature_path).expanduser().resolve() if rec.feature_path else None
            if feat is None or not feat.is_file():
                raise FileNotFoundError(
                    f"Beat This feature unavailable for {rid}: {rec.feature_path}"
                )
            stem = rid.split("/", 1)[1]
            required = self._feature_members(rec, augmentation)
            if feat.suffix == ".npz":
                infos = archive_members.get(str(feat))
                if infos is None:
                    try:
                        archive = zipfile.ZipFile(feat)
                    except zipfile.BadZipFile as exc:
                        raise ValueError(f"feature archive is not a valid NPZ: {feat}") from exc
                    archive_handles[str(feat)] = archive
                    all_infos = archive.infolist()
                    infos = {item.filename: item for item in all_infos}
                    compressed = [
                        item.filename
                        for item in all_infos
                        if item.filename.endswith(".npy")
                        and item.compress_type != zipfile.ZIP_STORED
                    ]
                    if compressed:
                        raise ValueError(
                            f"Beat This cache contains compressed NPZ members; mmap loading requires stored arrays: {compressed[:5]}"
                        )
                    archive_members[str(feat)] = infos
                missing_features = [
                    f"{stem}/{name}" for name in required if f"{stem}/{name}" not in infos
                ]
                if missing_features:
                    raise FileNotFoundError(
                        f"missing {self.name} feature variants for {rid}: {missing_features}"
                    )
                for variant_name in required:
                    with archive_handles[str(feat)].open(infos[f"{stem}/{variant_name}"]) as member:
                        version = np.lib.format.read_magic(member)
                        shape, _, dtype = np.lib.format._read_array_header(member, version)
                    if len(shape) != 2 or shape[1] != 128 or not np.issubdtype(dtype, np.floating):
                        raise ValueError(
                            f"incompatible Beat This feature for {rid} ({variant_name}): shape={shape}, dtype={dtype}; expected floating (frames,128)"
                        )
                    if variant_name == "track.npy":
                        base_shape = shape
                source = {
                    "kind": "npz",
                    "path": str(feat),
                    "key": f"{stem}/track.npy",
                    "shape": list(base_shape),
                }
                source["augmentation_keys"] = {name: f"{stem}/{name}" for name in required}
            elif feat.suffix == ".npy" and feat.name == "track.npy":
                missing_features = [name for name in required if not (feat.parent / name).is_file()]
                if missing_features:
                    raise FileNotFoundError(
                        f"missing {self.name} feature variants for {rid}: {missing_features}"
                    )
                import numpy as np

                arr = np.load(feat, mmap_mode="r", allow_pickle=False)
                if (
                    arr.ndim != 2
                    or arr.shape[1] != 128
                    or not np.issubdtype(arr.dtype, np.floating)
                ):
                    raise ValueError(
                        f"incompatible Beat This feature for {rid}: shape={arr.shape}, dtype={arr.dtype}; expected floating (frames,128)"
                    )
                for variant_name in required:
                    if variant_name == "track.npy":
                        continue
                    variant = np.load(feat.parent / variant_name, mmap_mode="r", allow_pickle=False)
                    if (
                        variant.ndim != 2
                        or variant.shape[1] != 128
                        or not np.issubdtype(variant.dtype, np.floating)
                    ):
                        raise ValueError(
                            f"incompatible Beat This feature for {rid} ({variant_name}): shape={variant.shape}, dtype={variant.dtype}; expected floating (frames,128)"
                        )
                source = {
                    "kind": "npy",
                    "path": str(feat),
                    "shape": list(arr.shape),
                    "augmentation_paths": {
                        name: str((feat.parent / name).resolve()) for name in required
                    },
                }
            else:
                raise ValueError(
                    f"feature_path must be a native Beat This NPZ or track.npy: {feat}"
                )
            rows[rid] = {
                "recording_id": rid,
                "dataset_id": rec.dataset_id,
                "identity": stem,
                "role": next(
                    role for role in ("train", "validation", "test") if rid in members[role]
                ),
                "features": source,
                "annotation_sha256": getattr(rec, "annotation_sha256", None)
                or annotation_digest(rec),
                "beat_times": beat_times,
                "beat_positions": beat_positions,
                "downbeat_available": downbeat_available,
            }
        payload = {
            "schema": "beatlab.casm-data.v1",
            "architecture": self.architecture,
            "feature_contract": {
                "bins": 128,
                "fps": 50.0,
                "representation": "Beat This log-Mel, stored float16",
            },
            "recordings": rows,
            "partition": context.partition,
        }
        (out / "manifest.json").write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")
        for archive in archive_handles.values():
            archive.close()
        return out

    def training_command(self, context: RunContext) -> list[str]:
        initialization = context.config.get("initialization", "scratch")
        if initialization != "scratch":
            raise ValueError(
                "CASM released checkpoints are inference-only; controlled BeatLab training must start from scratch or resume a BeatLab checkpoint"
            )
        controlled = {
            "name",
            "training_recipe",
            "augmentation",
            "hyperparameters",
            "python_executable",
            "seed",
            "initialization",
            "resume_checkpoint",
            "inference_checkpoint",
            "decoder",
        }
        unknown_top = sorted(set(context.config) - controlled)
        if unknown_top:
            raise ValueError(f"unknown CASM adapter setting(s): {unknown_top}")
        hyper = context.config.get("hyperparameters", {})
        partition_overrides = {
            "fold",
            "train",
            "validation",
            "test",
            "train_ids",
            "validation_ids",
            "test_ids",
            "no_val",
            "test_dataset",
            "split",
            "partition",
        }
        conflicts = sorted(partition_overrides & set(hyper))
        if conflicts:
            raise ValueError(
                f"CASM hyperparameters cannot override explicit BeatLab partition membership: {conflicts}"
            )
        manifest = context.output_dir / "native_data/manifest.json"
        checkpoint = context.config.get("resume_checkpoint")
        hyperparameters = dict(context.config.get("hyperparameters", {}))
        hyperparameters["augmentations"] = dict(context.config.get("augmentation", {}))
        args = [
            str(self.python_executable),
            str(TRAIN_SCRIPT),
            "--architecture",
            self.architecture,
            "--manifest",
            str(manifest),
            "--output-dir",
            str(context.output_dir),
            "--recipe",
            str(context.config.get("training_recipe", "beatlab_controlled_shift_tolerant_bce_v1")),
            "--seed",
            str(context.config.get("seed", 0)),
            "--config-json",
            json.dumps(hyperparameters, sort_keys=True),
        ]
        if checkpoint:
            args.extend(["--resume", str(Path(checkpoint).expanduser().resolve())])
        return args

    def inference_command(
        self, context: RunContext, audio_path: str, recording_id: str | None = None
    ) -> list[str]:
        checkpoint = context.config.get("inference_checkpoint")
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError(
                "CASM inference requires an existing explicit inference_checkpoint"
            )
        if not recording_id:
            raise ValueError("CASM inference requires recording_id")
        feature_key = f"{recording_id.split('/', 1)[1]}/track"
        return [
            str(self.python_executable),
            str(INFER_SCRIPT),
            "--architecture",
            self.architecture,
            "--checkpoint",
            str(checkpoint),
            "--feature-path",
            str(audio_path),
            "--feature-key",
            feature_key,
            "--output",
            str(context.output_dir / "inference.npz"),
            "--decoder",
            str(context.config.get("decoder", "direct")),
            "--hyperparameters",
            json.dumps(context.config.get("hyperparameters", {}), sort_keys=True),
        ]

    def provenance(
        self, context: RunContext, native_data: Path, recording_ids: list[str]
    ) -> dict[str, Any]:
        return {
            "native_overlay_patch_version": "beatlab-controlled-casm-training-v1",
            "training_recipe": context.config.get(
                "training_recipe", "beatlab_controlled_shift_tolerant_bce_v1"
            ),
            "feature_manifest": str(native_data / "manifest.json"),
        }

    def collect_artifacts(self, context: RunContext) -> list[str]:
        return [
            str(context.output_dir / "native_data/manifest.json"),
            str(context.output_dir / "checkpoints"),
            str(context.output_dir / "provenance.json"),
        ]


class MSCNNCASMAdapter(CASMBackboneAdapter):
    def __init__(self, python_executable: str | Path | None = None):
        super().__init__(python_executable, name="mscnn_casm")


class TCNCASMAdapter(CASMBackboneAdapter):
    def __init__(self, python_executable: str | Path | None = None):
        super().__init__(python_executable, name="tcn_casm")
