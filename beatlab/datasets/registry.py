"""Model independent recording registry and Beat This annotation importer."""

from __future__ import annotations

import hashlib
import json
import math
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
    beat_positions: tuple[int | None, ...] | None
    downbeat_available: bool
    original_fold: int | str | None
    annotation_provenance: str
    annotation_version: str
    identity: str
    annotation_path: str | None = None
    grouping: dict[str, str] = field(default_factory=dict)
    annotation_text: str | None = None
    annotation_sha256: str | None = None
    annotation_issues: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["beat_times"] = list(self.beat_times)
        result["downbeat_times"] = (
            None if self.downbeat_times is None else list(self.downbeat_times)
        )
        result["beat_positions"] = (
            None if self.beat_positions is None else list(self.beat_positions)
        )
        result["annotation_issues"] = list(self.annotation_issues)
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
                annotation_text = ann_path.read_text()
                times: list[float] = []
                row_positions: list[int | None] = []
                issues: list[str] = []
                has_position_column = False
                for line_number, line in enumerate(annotation_text.splitlines(), start=1):
                    cols = line.split()
                    if not cols:
                        continue
                    if len(cols) > 2:
                        issues.append(f"line {line_number}: unexpected extra columns")
                    try:
                        timestamp = float(cols[0])
                    except ValueError:
                        issues.append(f"line {line_number}: timestamp is not numeric")
                        continue
                    times.append(timestamp)
                    if len(cols) > 1:
                        has_position_column = True
                        try:
                            raw_position = float(cols[1])
                        except ValueError:
                            row_positions.append(None)
                            issues.append(f"line {line_number}: beat position is not numeric")
                        else:
                            if not raw_position.is_integer():
                                row_positions.append(None)
                                issues.append(
                                    f"line {line_number}: beat position is not an integer"
                                )
                            else:
                                position = int(raw_position)
                                row_positions.append(position)
                                if position < 1:
                                    issues.append(
                                        f"line {line_number}: beat position must be positive"
                                    )
                    else:
                        row_positions.append(None)
                        if has_position_column:
                            issues.append(f"line {line_number}: missing beat position label")
                positions = row_positions if has_position_column else []
                if has_position_column and any(position is None for position in positions):
                    if not any("missing beat position label" in issue for issue in issues):
                        issues.append("annotation contains missing beat position labels")
                if not times:
                    issues.append("annotation contains no beat timestamps")
                if any(not math.isfinite(value) or value < 0 for value in times):
                    issues.append("timestamps must be finite and nonnegative")
                if any(current <= previous for previous, current in zip(times, times[1:])):
                    issues.append("timestamps are not strictly increasing")
                stem = ann_path.stem
                audio = self._asset_path(self.audio_root, dataset, stem)
                feature = self._feature_path(self.feature_root, dataset, stem)
                has_db = bool(info.get("has_downbeats", False))
                positions_complete = (
                    bool(positions)
                    and len(positions) == len(times)
                    and all(position is not None for position in positions)
                )
                if has_db and not positions_complete:
                    issues.append("dataset declares downbeats but beat positions are incomplete")
                if not has_db and any(position is not None for position in positions):
                    issues.append("beat positions exist but dataset disables downbeat supervision")
                annotation_sha256 = hashlib.sha256(annotation_text.encode()).hexdigest()
                records.append(
                    Recording(
                        recording_id=f"{dataset}/{stem}",
                        dataset_id=dataset,
                        audio_path=str(audio) if audio else None,
                        feature_path=str(feature) if feature else None,
                        beat_times=tuple(times),
                        downbeat_times=tuple(t for t, p in zip(times, positions) if p == 1)
                        if has_db and positions_complete
                        else None,
                        beat_positions=tuple(positions) if has_position_column else None,
                        downbeat_available=has_db and positions_complete,
                        original_fold=folds.get(stem),
                        annotation_provenance=f"{self.collection_id}:{dataset}/{stem}",
                        annotation_version=self.revision,
                        identity=stem,
                        annotation_path=str(ann_path.resolve()),
                        grouping={"dataset": dataset},
                        annotation_text=annotation_text,
                        annotation_sha256=annotation_sha256,
                        annotation_issues=tuple(issues),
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
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ValueError(
                f"cannot verify annotation source revision {self.revision!r} in {self.root}"
            ) from exc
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
        expected = root / dataset / stem / "track.npy"
        return expected.resolve() if expected.is_file() else None


def annotation_text(record: Recording) -> str:
    """Return the exact annotation text captured in the canonical registry."""
    recorded_text = getattr(record, "annotation_text", None)
    if recorded_text is not None:
        return recorded_text
    lines = []
    beat_positions = getattr(record, "beat_positions", None)
    if beat_positions is not None and len(beat_positions) != len(record.beat_times):
        raise ValueError(f"annotation length mismatch for {record.recording_id}")
    for index, timestamp in enumerate(record.beat_times):
        if beat_positions is None:
            lines.append(str(timestamp))
            continue
        position = beat_positions[index]
        lines.append(str(timestamp) if position is None else f"{timestamp} {position}")
    return "\n".join(lines) + "\n"


def annotation_digest(record: Recording) -> str:
    return hashlib.sha256(annotation_text(record).encode()).hexdigest()


def validate_annotation(record: Recording) -> None:
    partial_supervision_issues = (
        "missing beat position label",
        "dataset declares downbeats but beat positions are incomplete",
        "beat positions exist but dataset disables downbeat supervision",
    )
    issues = [
        issue
        for issue in getattr(record, "annotation_issues", ())
        if not any(marker in issue for marker in partial_supervision_issues)
    ]
    if any(not math.isfinite(value) or value < 0 for value in record.beat_times):
        issues.append("timestamps must be finite and nonnegative")
    if any(
        current <= previous for previous, current in zip(record.beat_times, record.beat_times[1:])
    ):
        issues.append("timestamps are not strictly increasing")
    if record.beat_positions is not None and len(record.beat_positions) != len(record.beat_times):
        issues.append("beat position count does not match timestamp count")
    if record.downbeat_available and (
        record.beat_positions is None or any(position is None for position in record.beat_positions)
    ):
        issues.append("downbeat availability requires a position label for every beat")
    recorded_text = getattr(record, "annotation_text", None)
    if recorded_text is not None:
        parsed_times = []
        parsed_positions = []
        has_position_column = False
        for line in recorded_text.splitlines():
            columns = line.split()
            if not columns:
                continue
            try:
                parsed_times.append(float(columns[0]))
                if len(columns) > 1:
                    has_position_column = True
                    position_value = float(columns[1])
                    parsed_positions.append(
                        int(position_value) if position_value.is_integer() else None
                    )
                else:
                    parsed_positions.append(None)
            except ValueError:
                issues.append("canonical annotation text contains nonnumeric values")
                break
        text_positions = tuple(parsed_positions) if has_position_column else None
        if tuple(parsed_times) != record.beat_times or text_positions != record.beat_positions:
            issues.append("parsed annotation fields do not match canonical annotation text")
    annotation_hash = getattr(record, "annotation_sha256", None)
    if annotation_hash and annotation_hash != annotation_digest(record):
        issues.append("canonical annotation checksum does not match annotation contents")
    if issues:
        raise ValueError(f"invalid canonical annotation for {record.recording_id}: {issues}")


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
            row["annotation_issues"] = tuple(row.get("annotation_issues", ()))
            annotation_record = Recording(**row)
            if not annotation_record.annotation_sha256:
                row["annotation_sha256"] = hashlib.sha256(
                    annotation_text(annotation_record).encode()
                ).hexdigest()
            elif annotation_record.annotation_text is not None:
                expected_hash = hashlib.sha256(
                    annotation_record.annotation_text.encode()
                ).hexdigest()
                if annotation_record.annotation_sha256 != expected_hash:
                    raise ValueError(
                        f"canonical annotation checksum mismatch for {annotation_record.recording_id}"
                    )
            records.append(Recording(**row))
    ids = [r.recording_id for r in records]
    from collections import Counter

    duplicates = sorted(rid for rid, count in Counter(ids).items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate recording IDs in registry: {duplicates[:10]}")
    return records
