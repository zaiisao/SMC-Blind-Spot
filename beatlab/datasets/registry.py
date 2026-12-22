"""Model independent recording registry and Beat This annotation importer."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Recording:
    recording_id: str
    dataset_id: str
    audio_path: str | None
    feature_path: str | None
    beat_times: tuple[float, ...]
    downbeat_times: tuple[float, ...] | None
    beat_positions: tuple[int, ...] | None
    downbeat_available: bool
    original_fold: int | str | None
    annotation_provenance: str
    annotation_version: str
    identity: str
    annotation_path: str | None = None
    grouping: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["beat_times"] = list(self.beat_times)
        result["downbeat_times"] = (
            None if self.downbeat_times is None else list(self.downbeat_times)
        )
        result["beat_positions"] = (
            None if self.beat_positions is None else list(self.beat_positions)
        )
        return result


class BeatThisImporter:
    """Read the native annotation tree without imposing model frame rates."""

    collection_id = "beat_this_annotations"

    def __init__(
        self,
        root: str | Path,
        revision: str,
        audio_root: str | Path | None = None,
        feature_root: str | Path | None = None,
    ):
        self.root = Path(root)
        self.revision = revision
        self.audio_root = Path(audio_root) if audio_root else None
        self.feature_root = Path(feature_root) if feature_root else None

    def import_all(self) -> list[Recording]:
        records: list[Recording] = []
        tracked_beats = self._tracked_beat_paths()
        for info_path in sorted(self.root.glob("*/info.json")):
            dataset = info_path.parent.name
            if tracked_beats is not None and dataset not in {
                p.split("/", 1)[0] for p in tracked_beats
            }:
                continue
            info = json.loads(info_path.read_text())
            folds: dict[str, int] = {}
            split = info_path.parent / "8-folds.split"
            if split.exists():
                for line in split.read_text().splitlines():
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        folds[parts[0]] = int(parts[1])
            for ann_path in sorted((info_path.parent / "annotations/beats").glob("*.beats")):
                if (
                    tracked_beats is not None
                    and ann_path.relative_to(self.root).as_posix() not in tracked_beats
                ):
                    continue
                times, positions = [], []
                for line in ann_path.read_text().splitlines():
                    cols = line.split()
                    if not cols:
                        continue
                    times.append(float(cols[0]))
                    if len(cols) > 1:
                        positions.append(int(float(cols[1])))
                stem = ann_path.stem
                audio = self._asset_path(self.audio_root, dataset, stem)
                feature = self._feature_path(self.feature_root, dataset, stem)
                has_db = bool(info.get("has_downbeats", False))
                records.append(
                    Recording(
                        recording_id=f"{dataset}/{stem}",
                        dataset_id=dataset,
                        audio_path=str(audio) if audio else None,
                        feature_path=str(feature) if feature else None,
                        beat_times=tuple(times),
                        downbeat_times=tuple(t for t, p in zip(times, positions) if p == 1)
                        if has_db
                        else None,
                        beat_positions=tuple(positions) if positions else None,
                        downbeat_available=has_db,
                        original_fold=folds.get(stem),
                        annotation_provenance=f"{self.collection_id}:{dataset}/{stem}",
                        annotation_version=self.revision,
                        identity=stem,
                        annotation_path=str(ann_path.resolve()),
                        grouping={"dataset": dataset},
                    )
                )
        return records

    def _tracked_beat_paths(self) -> set[str] | None:
        """Limit imports to the selected Git collection revision when available."""
        try:
            dirty = subprocess.run(
                ["git", "-C", str(self.root), "diff", "--quiet", self.revision, "--"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            listing = subprocess.run(
                ["git", "-C", str(self.root), "ls-tree", "-r", "--name-only", self.revision],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        if dirty.returncode:
            raise ValueError(
                f"annotation checkout has tracked changes relative to pinned revision {self.revision}"
            )
        return {
            line
            for line in listing.stdout.splitlines()
            if len(line.split("/")) >= 4
            and line.split("/", 3)[1:3] == ["annotations", "beats"]
            and line.endswith(".beats")
        }

    @staticmethod
    def _asset_path(root: Path | None, dataset: str, stem: str) -> Path | None:
        if root is None:
            return None
        for suffix in (".wav", ".mp3", ".flac", ".npy", ".npz"):
            path = root / dataset / f"{stem}{suffix}"
            if path.exists():
                return path.resolve()
        return None

    @staticmethod
    def _feature_path(root: Path | None, dataset: str, stem: str) -> Path | None:
        if root is None:
            return None
        archive = root / f"{dataset}.npz"
        if archive.exists():
            return archive.resolve()
        for suffix in (".npy", ".npz"):
            path = root / dataset / stem / f"track{suffix}"
            if path.exists():
                return path.resolve()
        return (root / dataset / stem / "track.npy").resolve()


def write_registry(records: Iterable[Recording], path: str | Path) -> None:
    Path(path).write_text(
        "\n".join(json.dumps(r.to_dict(), sort_keys=True) for r in records) + "\n"
    )


def read_registry(path: str | Path) -> list[Recording]:
    registry_path = Path(path).resolve()
    records = []
    for line in registry_path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            for field_name in ("audio_path", "feature_path", "annotation_path"):
                asset = row.get(field_name)
                if asset and not Path(asset).is_absolute():
                    row[field_name] = str((registry_path.parent / asset).resolve())
            row["beat_times"] = tuple(row["beat_times"])
            row["downbeat_times"] = (
                None if row["downbeat_times"] is None else tuple(row["downbeat_times"])
            )
            row["beat_positions"] = (
                None if row["beat_positions"] is None else tuple(row["beat_positions"])
            )
            records.append(Recording(**row))
    ids = [r.recording_id for r in records]
    from collections import Counter

    duplicates = sorted(rid for rid, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate recording IDs in registry: {duplicates[:10]}")
    return records
