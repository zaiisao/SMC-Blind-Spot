"""Deterministic explicit partitions and portable manifests."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from beatlab.datasets.registry import Recording

ROLES = ("train", "validation", "test")


def create_partition(
    records: Iterable[Recording],
    *,
    train: Sequence[str] | None = None,
    validation: Sequence[str] | None = None,
    test: Sequence[str] | None = None,
    include_datasets: Iterable[str] | None = None,
    exclude_datasets: Iterable[str] = (),
    exclude_datasets_by_role: Mapping[str, Iterable[str]] | None = None,
    folds: Iterable[int | str] | None = None,
    folds_by_role: Mapping[str, Iterable[int | str]] | None = None,
    seed: int = 0,
    ratios: Mapping[str, float] | None = None,
    group_aware: bool = False,
    name: str = "partition",
) -> dict[str, Any]:
    rows = list(records)
    by_id = {record.recording_id: record for record in rows}
    if len(by_id) != len(rows):
        raise ValueError("recording identifiers must be unique")

    included = None if include_datasets is None else set(include_datasets)
    excluded = set(exclude_datasets)
    global_folds = None if folds is None else set(folds)
    role_exclusions = {
        role: set(datasets) for role, datasets in (exclude_datasets_by_role or {}).items()
    }
    role_folds = {role: set(values) for role, values in (folds_by_role or {}).items()}
    unknown_roles = (set(role_exclusions) | set(role_folds)) - set(ROLES)
    if unknown_roles:
        raise ValueError(f"unknown partition roles in role-specific rules: {sorted(unknown_roles)}")

    normalized_ratios = None if ratios is None else dict(ratios)
    if normalized_ratios is not None:
        if set(normalized_ratios) != set(ROLES):
            raise ValueError("ratios must define train/validation/test")
        if any(not math.isfinite(value) or value < 0 for value in normalized_ratios.values()):
            raise ValueError("split ratios must be finite and nonnegative")
        if abs(sum(normalized_ratios.values()) - 1) > 1e-9:
            raise ValueError("split ratios must sum to one")

    allowed = {
        record.recording_id
        for record in rows
        if (included is None or record.dataset_id in included)
        and record.dataset_id not in excluded
        and (global_folds is None or record.original_fold in global_folds)
    }
    if group_aware and any(
        not by_id[recording_id].grouping.get("group") for recording_id in allowed
    ):
        raise ValueError("group-aware partitioning requires group metadata for every recording")
    supplied = {"train": train, "validation": validation, "test": test}
    for role, values in supplied.items():
        if values is not None and len(values) != len(set(values)):
            raise ValueError(f"duplicate recording IDs in explicit {role} membership")
    membership = {role: set(values or ()) for role, values in supplied.items()}
    explicit_roles = any(values is not None for values in supplied.values())

    def allowed_for_role(role: str) -> set[str]:
        role_allowed = {
            recording_id
            for recording_id in allowed
            if by_id[recording_id].dataset_id not in role_exclusions.get(role, set())
        }
        if role in role_folds:
            role_allowed = {
                recording_id
                for recording_id in role_allowed
                if by_id[recording_id].original_fold in role_folds[role]
            }
        return role_allowed

    if explicit_roles:
        for role, role_members in membership.items():
            if not role_members <= allowed_for_role(role):
                raise ValueError(f"partition role {role} contains excluded or unknown recordings")
    elif role_folds:
        for role in ROLES:
            membership[role] = {
                recording_id
                for recording_id in allowed_for_role(role)
                if by_id[recording_id].original_fold in role_folds.get(role, set())
            }
    else:
        ratios_for_split = normalized_ratios or {"train": 0.8, "validation": 0.1, "test": 0.1}
        if not any(ratios_for_split.values()):
            raise ValueError("at least one split ratio must be positive")
        rng = random.Random(seed)
        groups: dict[str, list[str]] = {}
        for recording_id in sorted(allowed):
            group = (
                by_id[recording_id].grouping.get("group", recording_id)
                if group_aware
                else recording_id
            )
            groups.setdefault(group, []).append(recording_id)
        units = list(groups.values())
        rng.shuffle(units)
        if role_exclusions:
            eligible_units = []
            for unit in units:
                eligible_roles = [
                    role
                    for role in ROLES
                    if ratios_for_split[role] > 0
                    and all(rid in allowed_for_role(role) for rid in unit)
                ]
                if not eligible_roles:
                    continue
                eligible_units.append((unit, eligible_roles))
            eligible_recordings = sum(len(unit) for unit, _ in eligible_units)
            targets = {role: ratios_for_split[role] * eligible_recordings for role in ROLES}
            counts = Counter()
            for unit, eligible_roles in eligible_units:
                role = min(
                    eligible_roles,
                    key=lambda candidate: (
                        counts[candidate] - targets[candidate],
                        ROLES.index(candidate),
                    ),
                )
                membership[role].update(unit)
                counts[role] += len(unit)
        else:
            if group_aware:
                targets = {role: ratios_for_split[role] * len(allowed) for role in ROLES}
                counts = Counter()
                for unit in units:
                    role = min(
                        (role for role in ROLES if ratios_for_split[role] > 0),
                        key=lambda candidate: (
                            counts[candidate] - targets[candidate],
                            ROLES.index(candidate),
                        ),
                    )
                    membership[role].update(unit)
                    counts[role] += len(unit)
            else:
                ids = [recording_id for unit in units for recording_id in unit]
                sizes = {role: int(ratios_for_split[role] * len(ids)) for role in ROLES}
                if len(ids) >= len(ROLES):
                    for role in ROLES:
                        if ratios_for_split[role] > 0 and sizes[role] == 0:
                            sizes[role] = 1
                remainder = len(ids) - sum(sizes.values())
                while remainder < 0:
                    candidates = [
                        role
                        for role in ROLES
                        if sizes[role]
                        > (1 if len(ids) >= len(ROLES) and ratios_for_split[role] > 0 else 0)
                    ]
                    if not candidates:
                        break
                    role = max(
                        candidates,
                        key=lambda candidate: (
                            sizes[candidate] - ratios_for_split[candidate] * len(ids),
                            sizes[candidate],
                            -ROLES.index(candidate),
                        ),
                    )
                    sizes[role] -= 1
                    remainder += 1
                priority = sorted(
                    (role for role in ROLES if ratios_for_split[role] > 0),
                    key=lambda role: (
                        -(ratios_for_split[role] * len(ids) - sizes[role]),
                        ROLES.index(role),
                    ),
                )
                for role in priority[:remainder]:
                    sizes[role] += 1
                offset = 0
                for role in ROLES:
                    membership[role].update(ids[offset : offset + sizes[role]])
                    offset += sizes[role]

    check_disjoint(membership)
    if normalized_ratios is not None:
        for role, ratio in normalized_ratios.items():
            if ratio == 0 and membership[role]:
                raise ValueError(f"cannot assign recordings to zero-ratio {role} split")
    resolved = {role: sorted(membership[role]) for role in ROLES}
    if group_aware:
        groups_by_role: dict[str, set[str]] = {}
        for role in ROLES:
            for recording_id in resolved[role]:
                group = by_id[recording_id].grouping.get("group")
                if not group:
                    raise ValueError(
                        "group-aware partitioning requires group metadata for every recording"
                    )
                groups_by_role.setdefault(group, set()).add(role)
        leaked = sorted(group for group, roles in groups_by_role.items() if len(roles) > 1)
        if leaked:
            raise ValueError(f"groups cross partition roles: {leaked[:10]}")

    return {
        "schema": "beatlab.partition.v1",
        "name": name,
        "seed": seed,
        "group_aware": group_aware,
        "selection": {
            "include_datasets": sorted(included) if included is not None else None,
            "exclude_datasets": sorted(excluded),
            "folds": sorted(global_folds) if global_folds is not None else None,
            "folds_by_role": {role: sorted(values) for role, values in sorted(role_folds.items())},
            "ratios": (
                (normalized_ratios or {"train": 0.8, "validation": 0.1, "test": 0.1})
                if not explicit_roles and not role_folds
                else None
            ),
            "explicit_roles": {role: values is not None for role, values in supplied.items()},
        },
        "policy": {
            "exclude_datasets": sorted(excluded),
            "exclude_datasets_by_role": {
                role: sorted(values) for role, values in sorted(role_exclusions.items())
            },
        },
        "recordings": resolved,
        "counts": {
            role: dict(Counter(by_id[recording_id].dataset_id for recording_id in resolved[role]))
            for role in ROLES
        },
    }


def check_disjoint(membership: Mapping[str, Iterable[str]]) -> None:
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1 :]:
            overlap = set(membership[a]) & set(membership[b])
            if overlap:
                raise ValueError(f"partition roles overlap ({a}/{b}): {sorted(overlap)}")


def validate_partition_policy(
    partition: Mapping[str, Any], records: Mapping[str, Recording] | None = None
) -> None:
    policy = partition.get("policy", {})
    global_exclusions = set(policy.get("exclude_datasets", ()))
    role_exclusions = policy.get("exclude_datasets_by_role", {})
    for role in ROLES:
        exclusions = global_exclusions | set(role_exclusions.get(role, ()))
        violations = []
        for recording_id in partition.get("recordings", {}).get(role, ()):
            record = records.get(recording_id) if records is not None else None
            dataset_id = record.dataset_id if record is not None else recording_id.split("/", 1)[0]
            if dataset_id in exclusions:
                violations.append(recording_id)
        if violations:
            raise ValueError(
                f"partition role {role} violates its declared dataset exclusions: {sorted(violations)[:10]}"
            )


def save_manifest(manifest: Mapping[str, Any], path: str | Path) -> None:
    payload = dict(manifest)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def load_manifest(path: str | Path, records: Iterable[Recording] | None = None) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text())
    digest = payload.pop("sha256", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    actual = hashlib.sha256(canonical.encode()).hexdigest()
    if not digest or digest != actual:
        raise ValueError(f"partition manifest hash mismatch: expected {digest}, got {actual}")
    if payload.get("schema") != "beatlab.partition.v1":
        raise ValueError("unsupported partition manifest schema")
    members = payload.get("recordings", {})
    if set(members) != set(ROLES):
        raise ValueError("manifest must contain train, validation and test")
    check_disjoint(members)
    validate_partition_policy(payload)
    selection = payload.get("selection", {})
    ratios = selection.get("ratios")
    if ratios is not None:
        if (
            set(ratios) != set(ROLES)
            or any(not math.isfinite(value) or value < 0 for value in ratios.values())
            or abs(sum(ratios.values()) - 1) > 1e-9
        ):
            raise ValueError("manifest contains invalid split ratios")
        for role, ratio in ratios.items():
            if ratio == 0 and members[role]:
                raise ValueError(f"manifest assigns recordings to zero-ratio {role} split")
    for role, ids in members.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate recording IDs in manifest role {role}")
    if records is not None:
        known = {r.recording_id: r for r in records}
        validate_partition_policy(payload, known)
        all_ids = [rid for role in ROLES for rid in members[role]]
        missing = sorted(set(all_ids) - set(known))
        if missing:
            raise ValueError(f"manifest references unknown recording IDs: {missing[:10]}")
        include_datasets = selection.get("include_datasets")
        excluded_datasets = set(selection.get("exclude_datasets", ()))
        global_folds = selection.get("folds")
        for role, role_ids in members.items():
            role_exclusions = set(
                payload.get("policy", {}).get("exclude_datasets_by_role", {}).get(role, ())
            )
            selected_folds = selection.get("folds_by_role", {}).get(role)
            for recording_id in role_ids:
                record = known[recording_id]
                if include_datasets is not None and record.dataset_id not in include_datasets:
                    raise ValueError(f"manifest role {role} violates its included-dataset rule")
                if record.dataset_id in excluded_datasets | role_exclusions:
                    raise ValueError(f"manifest role {role} violates its dataset exclusion rule")
                if global_folds is not None and record.original_fold not in global_folds:
                    raise ValueError(f"manifest role {role} violates its fold selection rule")
                if selected_folds is not None and record.original_fold not in selected_folds:
                    raise ValueError(f"manifest role {role} violates its role-specific fold rule")
        if payload.get("group_aware"):
            group_roles = {}
            for role in ROLES:
                for rid in members[role]:
                    group = known[rid].grouping.get("group", rid)
                    group_roles.setdefault(group, set()).add(role)
            leaked = sorted(g for g, roles in group_roles.items() if len(roles) > 1)
            if leaked:
                raise ValueError(f"groups cross partition roles: {leaked[:10]}")
        expected_counts = {
            role: dict(Counter(known[rid].dataset_id for rid in members[role])) for role in ROLES
        }
        if payload.get("counts") != expected_counts:
            raise ValueError("manifest dataset counts do not match its recording membership")
    payload["sha256"] = digest
    return payload
