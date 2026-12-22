"""Shared subprocess execution for prepared BeatLab runs."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any


def run_plan(
    plan: dict[str, Any], project_root: str | Path, *, gpu: str | None = None, output: Any = None
) -> int:
    """Run a prepared command with its adapter environment additions."""
    environment = dict(os.environ)
    for key, value in plan.get("environment", {}).items():
        if key == "PYTHONPATH" and environment.get(key):
            value = os.pathsep.join((value, environment[key]))
        environment[key] = value
    environment["PYTHONUNBUFFERED"] = "1"
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = gpu
    return subprocess.run(
        plan["command"],
        cwd=project_root,
        env=environment,
        stdout=output,
        stderr=subprocess.STDOUT if output is not None else None,
        check=False,
    ).returncode
