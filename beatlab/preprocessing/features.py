"""Feature provenance and cache registry; no representation conversion."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path

@dataclass(frozen=True)
class FeatureRecord:
    recording_id: str
    path: str
    representation: str
    preprocessing: dict
    provenance: str

class FeatureRegistry:
    def __init__(self, path):
        self.path = Path(path)
    def records(self):
        if not self.path.exists(): return []
        return [FeatureRecord(**json.loads(line)) for line in self.path.read_text().splitlines() if line.strip()]
    def register(self, record: FeatureRecord):
        existing = {r.recording_id:r for r in self.records()}
        old = existing.get(record.recording_id)
        if old and old != record: raise ValueError(f"feature provenance conflict for {record.recording_id}")
        existing[record.recording_id] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(json.dumps(asdict(r), sort_keys=True) + "\n" for r in sorted(existing.values(), key=lambda x:x.recording_id)))
