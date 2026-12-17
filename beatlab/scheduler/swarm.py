"""Deterministic swarm expansion and local dry-run/execution."""
import hashlib, itertools, json, subprocess
from pathlib import Path
from beatlab.adapters.base import RunContext
from beatlab.adapters.beat_this import BeatThisAdapter

ADAPTERS = {"beat_this": BeatThisAdapter}
REGISTERED_MODELS = {
    "beat_this": {"status": "implemented", "adapter": "beatlab.adapters.beat_this.BeatThisAdapter"},
    "explore_this": {"status": "registered_only", "adapter": None},
    "alignbeat": {"status": "registered_only", "adapter": None, "initialization": ["scratch", "checkpoint"]},
}
REGISTERED_MODELS = {
    "beat_this": {"status": "implemented", "adapter": "beatlab.adapters.beat_this.BeatThisAdapter"},
    "explore_this": {"status": "registered_only", "adapter": None},
    "alignbeat": {"status": "registered_only", "adapter": None, "initialization": ["scratch", "checkpoint"]},
}

def expand(config):
    runs=[]
    for model, partition, seed in itertools.product(config["models"], config["partitions"], config.get("seeds", [0])):
        resolved={"model":model["name"], "model_config":model, "partition":partition, "seed":seed,
                  "gpu":config.get("gpu", True), "output_dir":config["output_dir"], "parent_revision":config.get("parent_revision", "unknown")}
        digest=hashlib.sha256(json.dumps(resolved, sort_keys=True).encode()).hexdigest()[:12]
        runs.append({"run_id":f"{model['name']}-{partition['name']}-s{seed}-{digest}", **resolved})
    return runs

def plan_run(run, manifest, base_data_dir):
    adapter_cls=ADAPTERS.get(run["model"])
    if not adapter_cls: return {"run":run, "status":"registered_only", "reason":"adapter not implemented"}
    out=Path(run["output_dir"])/run["run_id"]
    ctx=RunContext(run["run_id"], Path(base_data_dir), out, manifest, {**run["model_config"], "seed":run["seed"]})
    adapter=adapter_cls()
    return {"run":run, "command":adapter.training_command(ctx), "requirements":adapter.environment_requirements(), "output_dir":str(out)}

def execute(plan, dry_run=True):
    if dry_run: return 0
    return subprocess.run(plan["command"], check=False).returncode
