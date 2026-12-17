"""Deterministic explicit partitions and portable manifests."""
from __future__ import annotations
import hashlib, json, random
from collections import Counter
from pathlib import Path
from typing import Iterable
from beatlab.datasets.registry import Recording

ROLES = ("train", "validation", "test")

def create_partition(records: Iterable[Recording], *, train=None, validation=None, test=None,
                     include_datasets=None, exclude_datasets=(), folds=None, seed=0,
                     ratios=None, group_aware=False, name="partition"):
    rows = list(records); by_id = {r.recording_id:r for r in rows}
    if len(by_id) != len(rows): raise ValueError("recording identifiers must be unique")
    allowed = {r.recording_id for r in rows if (include_datasets is None or r.dataset_id in include_datasets) and r.dataset_id not in set(exclude_datasets)}
    if folds is not None:
        allowed = {i for i in allowed if by_id[i].original_fold in set(folds)}
    supplied = {"train": train, "validation": validation, "test": test}
    membership = {role: set(values or ()) for role, values in supplied.items()}
    if any(values is not None for values in supplied.values()):
        if any(not part <= allowed for part in membership.values()): raise ValueError("partition contains excluded or unknown recordings")
    else:
        ratios = ratios or {"train": .8, "validation": .1, "test": .1}
        if set(ratios) != set(ROLES) or abs(sum(ratios.values()) - 1) > 1e-9: raise ValueError("ratios must define train/validation/test and sum to one")
        rng = random.Random(seed)
        if group_aware:
            groups = {}
            for rid in sorted(allowed):
                group = by_id[rid].grouping.get("group", by_id[rid].identity)
                groups.setdefault(group, []).append(rid)
            units = list(groups.values())
            rng.shuffle(units)
            targets = {r: ratios[r] * len(allowed) for r in ROLES}; counts = Counter()
            for unit in units:
                role = min(ROLES, key=lambda r: (counts[r] - targets[r], ROLES.index(r)))
                membership[role].update(unit); counts[role] += len(unit)
        else:
            ids = sorted(allowed); rng.shuffle(ids)
            sizes = {r: int(ratios[r] * len(ids)) for r in ROLES}
            if len(ids) >= len(ROLES):
                for role in ROLES:
                    if ratios[role] > 0 and sizes[role] == 0:
                        sizes[role] = 1
            remainder = len(ids) - sum(sizes.values())
            while remainder < 0:
                candidates = [r for r in ROLES if sizes[r] > (1 if len(ids) >= len(ROLES) and ratios[r] > 0 else 0)]
                if not candidates: break
                role = max(candidates, key=lambda r: (sizes[r] - ratios[r] * len(ids), sizes[r], -ROLES.index(r)))
                sizes[role] -= 1; remainder += 1
            priority = sorted(ROLES, key=lambda r: (-(ratios[r] * len(ids) - sizes[r]), ROLES.index(r)))
            for role in priority[:remainder]: sizes[role] += 1
            offset = 0
            for role in ROLES:
                membership[role].update(ids[offset:offset + sizes[role]])
                offset += sizes[role]
    check_disjoint(membership)
    resolved = {role: sorted(membership[role]) for role in ROLES}
    return {"schema":"beatlab.partition.v1", "name":name, "seed":seed,
            "recordings":resolved, "counts":{r:dict(Counter(by_id[i].dataset_id for i in resolved[r])) for r in ROLES}}

def check_disjoint(membership):
    for i, a in enumerate(ROLES):
        for b in ROLES[i+1:]:
            overlap = set(membership[a]) & set(membership[b])
            if overlap: raise ValueError(f"partition roles overlap ({a}/{b}): {sorted(overlap)}")

def save_manifest(manifest, path):
    payload = dict(manifest)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
