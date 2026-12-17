from __future__ import annotations
import argparse, json
from pathlib import Path
import yaml
from beatlab.datasets.registry import BeatThisImporter, read_registry, write_registry
from beatlab.partitions.engine import create_partition, save_manifest
from beatlab.scheduler.swarm import expand, plan_run, execute

def main(argv=None):
    p=argparse.ArgumentParser(prog="beatlab"); sub=p.add_subparsers(dest="command", required=True)
    d=sub.add_parser("dataset").add_subparsers(dest="action", required=True)
    imp=d.add_parser("import"); imp.add_argument("--annotations", default="third-party/beat_this_annotations"); imp.add_argument("--revision", default="c3c47fd37d3074d9f8119f18bbf460f909609f22"); imp.add_argument("--output", default="data/beatlab/recordings.jsonl"); imp.add_argument("--audio-root"); imp.add_argument("--feature-root")
    ins=d.add_parser("inspect"); ins.add_argument("registry")
    q=sub.add_parser("partition").add_subparsers(dest="action", required=True)
    create=q.add_parser("create"); create.add_argument("registry"); create.add_argument("--config", required=True); create.add_argument("--output", required=True)
    pi=q.add_parser("inspect"); pi.add_argument("manifest")
    s=sub.add_parser("swarm").add_subparsers(dest="action", required=True)
    for act in ("plan", "run"):
        sp=s.add_parser(act); sp.add_argument("config"); sp.add_argument("--registry", required=True); sp.add_argument("--dry-run", action="store_true")
    args=p.parse_args(argv)
    if args.command == "dataset" and args.action == "import":
        recs=BeatThisImporter(args.annotations,args.revision,args.audio_root,args.feature_root).import_all(); Path(args.output).parent.mkdir(parents=True,exist_ok=True); write_registry(recs,args.output); print(json.dumps({"count":len(recs),"output":args.output})); return
    if args.command == "dataset":
        rows=read_registry(args.registry); print(json.dumps({"count":len(rows),"datasets":dict(__import__('collections').Counter(r.dataset_id for r in rows)),"downbeat_available":sum(r.downbeat_available for r in rows)},indent=2)); return
    if args.command == "partition" and args.action == "create":
        cfg=yaml.safe_load(Path(args.config).read_text()); manifest=create_partition(read_registry(args.registry), **cfg); save_manifest(manifest,args.output); print(json.dumps(manifest["counts"],indent=2)); return
    if args.command == "partition": print(Path(args.manifest).read_text()); return
    cfg=yaml.safe_load(Path(args.config).read_text()); runs=expand(cfg); manifests={p["name"]:json.loads(Path(p["manifest"]).read_text()) for p in cfg["partitions"]}; plans=[plan_run(r,manifests[r["partition"]["name"]],cfg.get("data_dir","data/beatlab")) for r in runs]
    for plan in plans:
        print(json.dumps(plan,indent=2));
        if args.command == "swarm" and args.action == "run": execute(plan,args.dry_run)

if __name__ == "__main__": main()
