"""Small adapter contract; native models continue to own the learning loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunContext:
    run_id: str
    data_dir: Path
    output_dir: Path
    partition: dict[str, Any]
    config: dict[str, Any]
    records: list[Any] | None = None
