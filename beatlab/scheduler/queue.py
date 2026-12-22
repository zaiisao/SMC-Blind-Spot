"""Small persistent local GPU queue for prepared BeatLab runs."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from beatlab.scheduler.runner import run_plan
from beatlab.scheduler.swarm import ADAPTERS, checkpoint_inputs

QUEUE_SCHEMA = "beatlab.queue.v2"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def load_queue(path: str | Path) -> dict[str, Any]:
    queue_path = Path(path)
    state = json.loads(queue_path.read_text())
    if not isinstance(state.get("jobs"), list):
        raise ValueError(f"unsupported or malformed BeatLab queue state: {queue_path}")
    if state.get("schema") == "beatlab.queue.v1":
        # Earlier queue states embedded NativeAdapter.execution_environment,
        # which inherited the caller's full environment. Scrub that payload
        # before exposing or resuming the old queue.
        for job in state["jobs"]:
            plan = job.get("plan")
            if isinstance(plan, dict):
                plan.pop("environment", None)
        state["schema"] = QUEUE_SCHEMA
        state["updated_at"] = _now()
        _atomic_json(queue_path, state)
    elif state.get("schema") != QUEUE_SCHEMA:
        raise ValueError(f"unsupported or malformed BeatLab queue state: {queue_path}")
    return state


def queue_status(path: str | Path) -> dict[str, Any]:
    state = load_queue(path)
    return {
        "schema": state["schema"],
        "updated_at": state.get("updated_at"),
        "gpu_pool": state.get("gpu_pool", []),
        "counts": {
            status: sum(job.get("status") == status for job in state["jobs"])
            for status in ("queued", "running", "succeeded", "failed")
        },
        "jobs": [
            {
                key: job.get(key)
                for key in (
                    "run_id",
                    "model",
                    "status",
                    "gpu",
                    "attempts",
                    "returncode",
                    "failure",
                    "log",
                    "started_at",
                    "finished_at",
                )
            }
            for job in state["jobs"]
        ],
    }


def _new_job(plan: dict[str, Any]) -> dict[str, Any]:
    # Adapter environments contain only explicit runtime additions.
    persisted_plan = dict(plan)
    return {
        "run_id": plan["run"]["run_id"],
        "model": plan["adapter"],
        "status": "queued",
        "attempts": 0,
        "returncode": None,
        "failure": None,
        "gpu": None,
        "started_at": None,
        "finished_at": None,
        "log": str(Path(plan["output_dir"]) / "logs" / "queue.log"),
        "plan": persisted_plan,
    }


def _run_job(job: dict[str, Any], gpu: str, project_root: Path) -> tuple[int, str | None]:
    plan = job["plan"]
    log_path = Path(job["log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        log.write(f"\n[{_now()}] attempt {job['attempts']} assigned GPU {gpu}\n")
        log.write("command: " + " ".join(map(str, plan["command"])) + "\n")
        try:
            result_code = run_plan(plan, project_root, gpu=gpu, output=log)
            log.write(f"return code: {result_code}\n")
        except Exception as exc:  # record launch errors as failed jobs
            log.write(f"[{_now()}] launch failure: {type(exc).__name__}: {exc}\n")
            return 127, f"{type(exc).__name__}: {exc}"
        return result_code, None


def _run_queue(
    plans: list[dict[str, Any]],
    state_path: str | Path,
    gpu_pool: list[str | int],
    project_root: str | Path,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Run prepared plans with at most one process per configured GPU.

    Resume keeps successful runs and retries failed jobs. A queue containing
    running jobs is rejected to avoid accidentally launching duplicate work
    after an interrupted scheduler process.
    """
    path = Path(state_path).resolve()
    root = Path(project_root).resolve()
    pool = [str(gpu).strip() for gpu in gpu_pool]
    if not pool or any(not gpu for gpu in pool):
        raise ValueError("GPU pool must contain at least one device identifier")
    if len(pool) != len(set(pool)):
        raise ValueError(f"GPU pool contains duplicate device identifiers: {pool}")
    plan_by_id = {p["run"]["run_id"]: p for p in plans}
    if len(plan_by_id) != len(plans):
        raise ValueError("queue plans contain duplicate run IDs")

    if path.exists():
        if not resume:
            raise FileExistsError(f"queue state already exists; pass --resume to continue: {path}")
        state = load_queue(path)
        if any(job.get("status") == "running" for job in state["jobs"]):
            raise RuntimeError(
                "queue state has running jobs from an interrupted scheduler; inspect their logs/processes before resuming"
            )
        old_ids = {job["run_id"] for job in state["jobs"]}
        for job in state["jobs"]:
            persisted_run = job.get("plan", {}).get("run", {})
            model_name = persisted_run.get("model")
            if model_name not in ADAPTERS:
                raise ValueError(f"queued job has an unknown model: {model_name}")
            model_config = persisted_run.get("model_config", {})
            adapter = ADAPTERS[model_name](python_executable=model_config.get("python_executable"))
            expected_revision = persisted_run.get("upstream_revision")
            if adapter.pinned_revision() != expected_revision:
                raise ValueError(f"source revision changed for queued run {job['run_id']}")
            if checkpoint_inputs(model_config, root) != persisted_run.get("checkpoint_inputs", []):
                raise ValueError(f"checkpoint inputs changed for queued run {job['run_id']}")
        if plan_by_id and old_ids != set(plan_by_id):
            raise ValueError(
                "resume plans do not match queue run IDs; omit re-planning and resume the persisted queue"
            )
        for job in state["jobs"]:
            if plan_by_id:
                job["plan"] = {key: value for key, value in plan_by_id[job["run_id"]].items()}
            if job["status"] == "failed":
                job.update(
                    status="queued",
                    failure=None,
                    returncode=None,
                    gpu=None,
                    started_at=None,
                    finished_at=None,
                )
    else:
        if resume:
            raise FileNotFoundError(f"cannot resume; queue state does not exist: {path}")
        if not plans:
            raise ValueError("cannot create a queue without prepared plans")
        state = {
            "schema": QUEUE_SCHEMA,
            "created_at": _now(),
            "gpu_pool": pool,
            "jobs": [_new_job(plan) for plan in plans],
        }
    state["gpu_pool"] = pool
    state["updated_at"] = _now()
    _atomic_json(path, state)

    pending = [job for job in state["jobs"] if job["status"] == "queued"]
    running = {}
    free_gpus = list(pool)
    with ThreadPoolExecutor(max_workers=len(pool)) as executor:
        while pending or running:
            while pending and free_gpus:
                job = pending.pop(0)
                gpu = free_gpus.pop(0)
                job.update(
                    status="running",
                    gpu=gpu,
                    attempts=job["attempts"] + 1,
                    started_at=_now(),
                    finished_at=None,
                    failure=None,
                    returncode=None,
                )
                state["updated_at"] = _now()
                _atomic_json(path, state)
                future = executor.submit(_run_job, job, gpu, root)
                running[future] = (job, gpu)
            if not running:
                continue
            completed, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in completed:
                job, gpu = running.pop(future)
                try:
                    returncode, failure = future.result()
                except Exception as exc:
                    returncode, failure = 127, f"{type(exc).__name__}: {exc}"
                job.update(
                    status="succeeded" if returncode == 0 else "failed",
                    returncode=returncode,
                    failure=failure
                    or (None if returncode == 0 else f"process exited with status {returncode}"),
                    finished_at=_now(),
                )
                state["updated_at"] = _now()
                _atomic_json(path, state)
                free_gpus.append(gpu)

    return queue_status(path)


def run_queue(
    plans: list[dict[str, Any]],
    state_path: str | Path,
    gpu_pool: list[str | int],
    project_root: str | Path,
    *,
    resume: bool = False,
) -> dict[str, Any]:
    """Serialize access to one queue state file across scheduler processes."""
    path = Path(state_path).resolve()
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"queue is already being managed: {path}") from error
        return _run_queue(plans, path, gpu_pool, project_root, resume=resume)
