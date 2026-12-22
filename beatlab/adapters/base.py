"""Small adapter contract; native models continue to own the learning loop."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass
class RunContext:
    run_id: str
    data_dir: Path
    output_dir: Path
    partition: dict[str, Any]
    config: dict[str, Any]
    records: list[Any] | None = None


class ModelAdapter(Protocol):
    name: str

    def environment_requirements(self) -> dict[str, Any]: ...
    def prepare_data(self, context: RunContext) -> Path: ...
    def training_command(self, context: RunContext) -> list[str]: ...
    def inference_command(self, context: RunContext, audio_path: str) -> list[str]: ...
    def collect_artifacts(self, context: RunContext) -> list[str]: ...
