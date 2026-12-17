import json
from pathlib import Path

from beatlab.datasets.registry import BeatThisImporter, read_registry, write_registry
from beatlab.partitions.engine import create_partition, save_manifest
from beatlab.scheduler.swarm import expand


def fixture(tmp_path):
    root=tmp_path/"annotations"; ds=root/"fixture"
    (ds/"annotations/beats").mkdir(parents=True)
    (ds/"info.json").write_text('{"has_downbeats": false}')
    (ds/"8-folds.split").write_text("a\t0\nb\t1\nc\t2\nd\t3\n")
    (ds/"annotations/beats/a.beats").write_text("0.123456789\n0.5\n")
    (ds/"annotations/beats/b.beats").write_text("0.1\n")
    (ds/"annotations/beats/c.beats").write_text("0.2\n")
    (ds/"annotations/beats/d.beats").write_text("0.3\n")
    return root


def test_annotation_precision_and_missing_downbeats(tmp_path):
    rows=BeatThisImporter(fixture(tmp_path),"fixture-rev").import_all()
    row=next(r for r in rows if r.identity=="a")
    assert row.beat_times[0] == 0.123456789
    assert row.downbeat_available is False and row.downbeat_times is None


def test_registry_round_trip(tmp_path):
    records=BeatThisImporter(fixture(tmp_path),"r").import_all()
    target=tmp_path/"registry.jsonl"; write_registry(records,target)
    assert read_registry(target)==records


def test_partition_determinism_disjointness_and_exclusions(tmp_path):
    records=BeatThisImporter(fixture(tmp_path),"r").import_all()
    a=create_partition(records,exclude_datasets=["smc","gtzan"],seed=12)
    b=create_partition(records,exclude_datasets=["smc","gtzan"],seed=12)
    assert a==b
    sets=[set(a["recordings"][k]) for k in ("train","validation","test")]
    assert not (sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2])
    assert sum(map(len,sets))==4


def test_fold_selection_and_custom_membership(tmp_path):
    records=BeatThisImporter(fixture(tmp_path),"r").import_all()
    p=create_partition(records,train=["fixture/a"],validation=["fixture/b"],test=["fixture/c"],folds=[0,1,2])
    assert p["counts"]["train"]=={"fixture":1}


def test_swarm_expansion_stable():
    cfg={"models":[{"name":"beat_this"}],"partitions":[{"name":"p"}],"seeds":[4,5],"output_dir":"out"}
    assert expand(cfg)==expand(cfg) and len(expand(cfg))==2
