"""Deterministic explicit partitions and portable manifests."""

from __future__ import annotations

import hashlib
import json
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
    folds: Iterable[int | str] | None = None,
    seed: int = 0,
    ratios: Mapping[str, float] | None = None,
    group_aware: bool = False,
    name: str = "partition",
) -> dict[str, Any]:
    rows = list(records)
    by_id = {record.recording_id: record for record in rows}
    if len(by_id) != len(rows):
        raise ValueError("recording identifiers must be unique")
    allowed = {
        r.recording_id
        for r in rows
        if (include_datasets is None or r.dataset_id in include_datasets)
        and r.dataset_id not in set(exclude_datasets)
    }
    if folds is not None:
        allowed = {i for i in allowed if by_id[i].original_fold in set(folds)}
    supplied = {"train": train, "validation": validation, "test": test}
    for role, values in supplied.items():
        if values is not None and len(values) != len(set(values)):
            raise ValueError(f"duplicate recording IDs in explicit {role} membership")
    membership = {role: set(values or ()) for role, values in supplied.items()}
    if any(values is not None for values in supplied.values()):
        if any(not part <= allowed for part in membership.values()):
            raise ValueError("partition contains excluded or unknown recordings")
    else:
        ratios = ratios or {"train": 0.8, "validation": 0.1, "test": 0.1}
        if set(ratios) != set(ROLES) or abs(sum(ratios.values()) - 1) > 1e-9:
            raise ValueError("ratios must define train/validation/test and sum to one")
        rng = random.Random(seed)
        if group_aware:
            groups = {}
            for rid in sorted(allowed):
                group = by_id[rid].grouping.get("group", rid)
                groups.setdefault(group, []).append(rid)
            units = list(groups.values())
            rng.shuffle(units)
            targets = {role: ratios[role] * len(allowed) for role in ROLES}
            counts = Counter()
            for unit in units:
                role = min(ROLES, key=lambda r: (counts[r] - targets[r], ROLES.index(r)))
                membership[role].update(unit)
                counts[role] += len(unit)
        else:
            ids = sorted(allowed)
            rng.shuffle(ids)
            sizes = {r: int(ratios[r] * len(ids)) for r in ROLES}
            if len(ids) >= len(ROLES):
                for role in ROLES:
                    if ratios[role] > 0 and sizes[role] == 0:
                        sizes[role] = 1
            remainder = len(ids) - sum(sizes.values())
            while remainder < 0:
                candidates = [
                    r
                    for r in ROLES
                    if sizes[r] > (1 if len(ids) >= len(ROLES) and ratios[r] > 0 else 0)
                ]
                if not candidates:
                    break
                role = max(
                    candidates,
                    key=lambda r: (sizes[r] - ratios[r] * len(ids), sizes[r], -ROLES.index(r)),
                )
                sizes[role] -= 1
                remainder += 1
            priority = sorted(
                ROLES, key=lambda r: (-(ratios[r] * len(ids) - sizes[r]), ROLES.index(r))
            )
            for role in priority[:remainder]:
                sizes[role] += 1
            offset = 0
            for role in ROLES:
                membership[role].update(ids[offset : offset + sizes[role]])
                offset += sizes[role]
    check_disjoint(membership)
    resolved = {role: sorted(membership[role]) for role in ROLES}
    if group_aware:
        groups = {}
        for role in ROLES:
            for rid in resolved[role]:
                group = by_id[rid].grouping.get("group", rid)
                groups.setdefault(group, set()).add(role)
        leaked = sorted(group for group, roles in groups.items() if len(roles) > 1)
        if leaked:
            raise ValueError(f"groups cross partition roles: {leaked[:10]}")
    return {
        "schema": "beatlab.partition.v1",
        "name": name,
        "seed": seed,
        "group_aware": group_aware,
        "recordings": resolved,
        "counts": {r: dict(Counter(by_id[i].dataset_id for i in resolved[r])) for r in ROLES},
    }


def check_disjoint(membership: Mapping[str, Iterable[str]]) -> None:
    for i, a in enumerate(ROLES):
        for b in ROLES[i + 1 :]:
            overlap = set(membership[a]) & set(membership[b])
            if overlap:
                raise ValueError(f"partition roles overlap ({a}/{b}): {sorted(overlap)}")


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
    for role, ids in members.items():
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate recording IDs in manifest role {role}")
    if records is not None:
        known = {r.recording_id: r for r in records}
        all_ids = [rid for role in ROLES for rid in members[role]]
        missing = sorted(set(all_ids) - set(known))
        if missing:
            raise ValueError(f"manifest references unknown recording IDs: {missing[:10]}")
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
