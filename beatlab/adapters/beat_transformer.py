"""BeatLab adapter for the pinned Beat Transformer implementation."""
from __future__ import annotations

import json
import os
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from beatlab.adapters.base import RunContext
from beatlab.features.beat_transformer import safe_id

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = PROJECT_ROOT / "third-party/Beat-Transformer"
PATCH_VERSION = "beatlab-upstream-loop-explicit-mmap-membership-seeded-v6"


def _overlay_sources() -> dict[str, str]:
    return {
        "beatlab_data.py": _DATA_MODULE,
    }


class BeatTransformerAdapter:
    name = "beat_transformer"

    def __init__(self, repository: str | Path | None = None):
        self.repository = Path(repository or REPOSITORY).resolve()
        self._python = None

    def pinned_revision(self):
        return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD:third-party/Beat-Transformer"], text=True).strip()

    def environment_requirements(self):
        return {"python": str(self._python_executable()), "native_repository": str(self.repository), "gpu": "cuda"}

    def _python_executable(self):
        path = Path(self._python or sys.executable).expanduser()
        path = (PROJECT_ROOT / path) if not path.is_absolute() else path
        path = Path(os.path.abspath(path))
        if not path.is_file() or not os.access(path, os.X_OK):
            raise FileNotFoundError(f"configured Beat Transformer Python missing or not executable: {path}")
        return path

    @staticmethod
    def environment_check(python: str | Path) -> dict:
        code = "import collections,collections.abc,numpy as np; [setattr(collections,n,getattr(collections.abc,n)) for n in ('MutableSequence','Mapping','MutableMapping','Sequence') if not hasattr(collections,n)]; [setattr(np,n,v) for n,v in (('float',float),('int',int),('complex',complex),('bool',bool)) if n not in np.__dict__]; import torch,librosa,madmom; print(np.__version__,torch.__version__,librosa.__version__,madmom.__version__,torch.cuda.is_available())"
        out = subprocess.check_output([str(python), "-c", code], text=True).strip().split()
        if len(out) != 5 or out[-1] != "True":
            raise RuntimeError(f"Beat Transformer environment requires NumPy/Torch/librosa/madmom and CUDA; got {out}")
        return dict(zip(("numpy", "torch", "librosa", "madmom", "cuda"), out))

    def prepare_data(self, context: RunContext) -> Path:
        import numpy as np
        if not context.records:
            raise ValueError("Beat Transformer requires registry records")
        by_id = {record.recording_id: record for record in context.records}
        members = context.partition["recordings"]
        ids = [rid for role in ("train", "validation", "test") for rid in members[role]]
        missing = sorted(set(ids) - set(by_id))
        if missing:
            raise ValueError(f"partition references unknown recording IDs: {missing[:10]}")
        excluded_by_policy = set(context.partition.get("policy", {}).get("exclude_datasets", []))
        policy_violations = sorted(rid for rid in ids if by_id[rid].dataset_id in excluded_by_policy)
        if policy_violations:
            raise ValueError(f"partition violates its declared excluded-dataset policy: {policy_violations[:10]}")
        features = context.config.get("feature_cache")
        if not features:
            raise ValueError("Beat Transformer run must set feature_cache to a verified recording-level cache")
        cache_root = Path(features).expanduser().resolve()
        out = context.output_dir / "native_data"
        staging = Path(tempfile.mkdtemp(prefix=".bt-data-", dir=context.output_dir))
        try:
            membership = {"train": [], "validation": [], "test": []}
            entries = {}
            for role in ("test", "validation", "train"):
                for rid in members[role]:
                    record = by_id[rid]
                    key = rid
                    cache = cache_root / safe_id(rid) / "demixed.npy"
                    metadata = cache.with_suffix(".json")
                    if not cache.is_file() or not metadata.is_file():
                        # Registry can point at a verified feature tensor in-place.
                        native = Path(record.feature_path) if record.feature_path else None
                        if not native or not native.is_file() or native.suffix not in {".npy", ".npz"}:
                            raise FileNotFoundError(f"Beat Transformer native cache missing for {rid}: expected {cache}")
                        if native.suffix == ".npz":
                            # Compressed NPZ arrays cannot be memory mapped. Convert each
                            # recording once into the shared recording-level cache.
                            import zipfile, hashlib
                            member = f"{record.identity}/track.npy"
                            with zipfile.ZipFile(native) as archive:
                                info = archive.getinfo(member)
                                with archive.open(info) as stream:
                                    arr = np.load(stream, allow_pickle=False)
                            if arr.ndim != 3 or arr.shape[1:] != (5, 128):
                                raise ValueError(f"incompatible native Beat Transformer tensor for {rid}: {arr.shape} at {native}")
                            cache.parent.mkdir(parents=True, exist_ok=True)
                            temp = cache.with_suffix(".npy.tmp")
                            with temp.open("wb") as stream: np.save(stream, arr, allow_pickle=False)
                            os.replace(temp, cache)
                            identity = hashlib.sha256(json.dumps({"archive": str(native.resolve()), "size": native.stat().st_size,
                                "mtime_ns": native.stat().st_mtime_ns, "member_crc32": f"{info.CRC:08x}",
                                "member_size": info.file_size}, sort_keys=True).encode()).hexdigest()
                            from beatlab.features.beat_transformer import sha256_file
                            metadata.write_text(json.dumps({"source": "verified_native_archive", "cache_identity": identity,
                                "feature_sha256": sha256_file(cache), "shape": list(arr.shape), "dtype": str(arr.dtype)}, sort_keys=True) + "\n")
                        else:
                            cache = native
                    arr = np.load(cache, mmap_mode="r", allow_pickle=False)
                    if arr.ndim != 3 or arr.shape[1:] != (5, 128):
                        raise ValueError(f"incompatible native Beat Transformer tensor for {rid}: {arr.shape} at {cache}")
                    if metadata.is_file():
                        from beatlab.features.beat_transformer import sha256_file
                        meta = json.loads(metadata.read_text())
                        digest = sha256_file(cache)
                        is_production_demix = meta.get("source") in {"original", "beat_this_spectrogram_reconstruction"}
                        if is_production_demix:
                            from scripts.beatlab.beat_transformer_features import _pipeline_implementation_identity
                            expected_pipeline_hash = _pipeline_implementation_identity()
                            preprocessing = meta.get("preprocessing", {})
                        else:
                            expected_pipeline_hash = None
                            preprocessing = {}
                        if (meta.get("feature_sha256") != digest or not meta.get("cache_identity") or
                            (is_production_demix and (meta.get("cache_profile") != "production" or
                             meta.get("pipeline_version") != "beatlab.bt-demix.v2" or not meta.get("spleeter_weights") or
                             preprocessing.get("implementation_sha256") != expected_pipeline_hash))):
                            raise ValueError(f"Beat Transformer feature-cache checksum mismatch for {rid}: {cache}")
                    bt = np.asarray(record.beat_times, dtype=np.float32)
                    if record.downbeat_available and record.beat_positions and len(record.beat_positions) == len(bt):
                        ann = np.column_stack((bt, np.asarray(record.beat_positions, dtype=np.float32)))
                    else:
                        ann = bt
                    entries[rid] = {"feature_path": str(cache.resolve()), "feature_shape": list(arr.shape),
                                    "annotation": ann.tolist(), "role": role,
                                    "downbeat_available": bool(record.downbeat_available)}
                    membership[role].append(rid)
            (staging / "recordings.json").write_text(json.dumps(entries, sort_keys=True) + "\n")
            (staging / "membership.json").write_text(json.dumps({"recordings": membership, "slot_roles": ["test", "validation", "train"]}, sort_keys=True, indent=2) + "\n")
            (staging / "registry.json").write_text(json.dumps({rid: by_id[rid].to_dict() for rid in ids}, sort_keys=True) + "\n")
            (staging / "partition.json").write_text(json.dumps(context.partition, sort_keys=True, indent=2) + "\n")
            if out.exists(): shutil.rmtree(out)
            staging.replace(out)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return out

    def _runtime_overlay(self, context: RunContext) -> Path:
        revision = self.pinned_revision()
        overlay = context.output_dir / "native_overlay"
        marker = overlay / "beatlab-overlay.json"
        expected = {"revision": revision, "patch_version": PATCH_VERSION,
                    "config": context.config, "data_manifest": str(context.output_dir / "native_data/recordings.json")}
        if marker.exists() and json.loads(marker.read_text()) == expected and (overlay / "code/beat_transformer_infer.py").is_file() and (overlay / "sitecustomize.py").is_file():
            return overlay
        if overlay.exists(): shutil.rmtree(overlay)
        overlay.mkdir(parents=True)
        archive = subprocess.check_output(["git", "-C", str(self.repository), "archive", revision, "code"])
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tf:
            tf.extractall(overlay)
        # Keep the exact pinned model, optimizer, decoder and dataset target code.
        for filename, source in _overlay_sources().items():
            (overlay / "code" / filename).write_text(source)
        ds_path = overlay / "code/spectrogram_dataset.py"
        ds_source = ds_path.read_text()
        bad_tempo = "tempo[int(np.round(self.infer_tempo(annotation[:, 0])))] = 1"
        bad_tempo_1d = "tempo[int(np.round(self.infer_tempo(annotation[:])))] = 1"
        ds_source = ds_source.replace(bad_tempo, "tempo[self._valid_tempo_bin(self.infer_tempo(annotation[:, 0]), num_tempo_bins)] = 1")
        ds_source = ds_source.replace(bad_tempo_1d, "tempo[self._valid_tempo_bin(self.infer_tempo(annotation[:]), num_tempo_bins)] = 1")
        if ds_source.count("_valid_tempo_bin") != 4:
            raise RuntimeError("expected two train/validation tempo target sites in pinned native dataset")
        method = "    def _valid_tempo_bin(self, tempo, bins):\n        index = int(np.round(tempo))\n        if index < 0 or index >= bins:\n            raise ValueError(f'invalid tempo target bin {index}; expected [0,{bins})')\n        return index\n\n"
        ds_source = ds_source.replace("    def infer_tempo(self, beats, hist_smooth=4, no_tempo=-1):", method + "    def infer_tempo(self, beats, hist_smooth=4, no_tempo=-1):")
        if ds_source.count("        np.random.seed()") != 1:
            raise RuntimeError("native augmentation reseed hook changed")
        ds_path.write_text(ds_source.replace("        np.random.seed()", "        # BeatLab seeds NumPy once per epoch."))
        native_train = overlay / "code/train.py"
        native_train.write_text(_patch_upstream_train(native_train.read_text(), context))
        (overlay / "code/sitecustomize.py").write_text(_COMPAT_MODULE)
        (overlay / "sitecustomize.py").write_text(_COMPAT_MODULE)
        shutil.copy2(PROJECT_ROOT / "scripts/beatlab/beat_transformer_infer.py", overlay / "code/beat_transformer_infer.py")
        marker.write_text(json.dumps(expected, sort_keys=True, indent=2) + "\n")
        return overlay

    def training_command(self, context: RunContext):
        self._python = context.config.get("python_executable")
        self.environment_check(self._python_executable())
        overlay = self._runtime_overlay(context)
        hyper = dict(context.config.get("hyperparameters", {}))
        resume_checkpoint=context.config.get("resume_checkpoint")
        if resume_checkpoint:
            resume_checkpoint=Path(resume_checkpoint).expanduser()
            if not resume_checkpoint.is_file():raise FileNotFoundError(f"Beat Transformer resume checkpoint missing: {resume_checkpoint}")
            context.config["resume_checkpoint"]=str(resume_checkpoint.resolve())
        allowed = {"dmodel", "nhead", "d_hid", "nlayers", "dropout", "attn_len", "learning_rate", "epochs", "batch_size", "sample_seconds", "seed"}
        unknown = sorted(set(hyper) - allowed)
        if unknown: raise ValueError(f"unknown Beat Transformer hyperparameters: {unknown}")
        if "sample_seconds" in hyper and int(hyper["sample_seconds"]) != 180:
            raise ValueError("Beat Transformer native training excerpts are fixed at 180 seconds")
        return [str(self._python_executable()), str(overlay / "code/train.py"), "0", "0", "0"]

    def execution_environment(self, context: RunContext):
        env = dict(os.environ)
        overlay = context.output_dir / "native_overlay/code"
        additions = [str(overlay)]
        configured = context.config.get("compatibility_overlay")
        if configured:
            additions.append(str(Path(configured).expanduser()))
        env["PYTHONPATH"] = os.pathsep.join(additions + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        return env

    def inference_command(self, context: RunContext, audio_path: str):
        command=[str(self._python_executable()), str(PROJECT_ROOT / "scripts/beatlab/beat_transformer_checkpoint_infer.py"),
                str(audio_path), "--checkpoint", str(context.output_dir / "checkpoints/latest.pt"),
                "--repo-root", str(PROJECT_ROOT), "--output", str(context.output_dir / "inference.npz")]
        for key,value in context.config.get("hyperparameters",{}).items():
            if key in {"dmodel","nhead","d_hid","nlayers","dropout","attn_len"}:
                command.extend(["--"+key.replace("_","-"),str(value)])
        return command

    def collect_artifacts(self, context: RunContext):
        return [str(context.output_dir / "native_data/partition.json"), str(context.output_dir / "checkpoints"), str(context.output_dir / "provenance.json")]


_DATA_MODULE = r'''import json, numpy as np
from torch.utils.data import DataLoader
from spectrogram_dataset import dataset_processing

def build_loaders(manifest, fps, sample_size, seed):
    entries=json.load(open(manifest)); data={}; annotation={}; audio={}
    for rid,row in entries.items():
        slots={'train':2,'validation':1,'test':0}; slot=slots[row['role']]
        data[rid]=[[],[],[]]; annotation[rid]=[[],[],[]]; audio[rid]=[[],[],[]]
        data[rid][slot].append(np.load(row['feature_path'],mmap_mode='r',allow_pickle=False))
        annotation[rid][slot].append(np.asarray(row['annotation'],dtype=np.float32))
        audio[rid][slot].append(row['feature_path'])
    base=dict(full_data=data, full_annotation=annotation, fps=fps, sample_size=sample_size, num_folds=3)
    train=dataset_processing(**base, audio_files=audio, mode="train", fold=0)
    val=dataset_processing(**base, audio_files=audio, mode="validation", fold=0)
    test=dataset_processing(**base, audio_files=audio, mode="test", fold=0)
    train.native_recording_keys = [k for k,r in entries.items() if r['role']=='train']
    val.native_recording_keys = [k for k,r in entries.items() if r['role']=='validation']
    test.native_recording_keys = [k for k,r in entries.items() if r['role']=='test']
    return (DataLoader(train,batch_size=1,shuffle=True), DataLoader(val,batch_size=1,shuffle=False), DataLoader(test,batch_size=1,shuffle=False))
'''


def _patch_upstream_train(source: str, context: RunContext) -> str:
    """Patch only upstream train.py's config/data/checkpoint boundaries."""
    import re
    replacements = {
        "from spectrogram_dataset import audioDataset": "from spectrogram_dataset import audioDataset\nfrom beatlab_data import build_loaders",
    }
    for old, new in replacements.items():
        if source.count(old) != 1: raise RuntimeError(f"unexpected pinned train.py integration boundary: {old}")
        source = source.replace(old, new)
    start = source.index("dataset = audioDataset(")
    end = source.index("#test_loader = DataLoader(test_set, batch_size=1, shuffle=False)", start) + len("#test_loader = DataLoader(test_set, batch_size=1, shuffle=False)")
    data_block = '''train_loader, val_loader, test_loader = build_loaders(
    os.path.join(os.path.dirname(DATASET_PATH), "recordings.json"), FPS, SAMPLE_SIZE, int(os.environ.get("BEATLAB_SEED", "0")))
'''
    source = source[:start] + data_block + source[end:]
    config = {
        "seed": int(context.config.get("seed", 0)),
        "epochs": int(context.config.get("hyperparameters", {}).get("epochs", 30)),
        "hyperparameters": context.config.get("hyperparameters", {}),
        "output": str(context.output_dir / "checkpoints"),
        "manifest": str(context.output_dir / "native_data/recordings.json"),
        "resume_checkpoint": context.config.get("resume_checkpoint"),
    }
    inject = f'''\n# BeatLab run boundary: upstream train/evaluate functions and losses are retained.
import json as _beatlab_json, random
import numpy as np
_beatlab_cfg = {config!r}
_beatlab_seed = _beatlab_cfg["seed"]
os.environ["BEATLAB_SEED"] = str(_beatlab_seed)
random.seed(_beatlab_seed); np.random.seed(_beatlab_seed); torch.manual_seed(_beatlab_seed); torch.cuda.manual_seed_all(_beatlab_seed)
_beatlab_hp = _beatlab_cfg["hyperparameters"]
DMODEL = int(_beatlab_hp.get("dmodel", DMODEL)); NHEAD = int(_beatlab_hp.get("nhead", NHEAD))
DHID = int(_beatlab_hp.get("d_hid", DHID)); NLAYER = int(_beatlab_hp.get("nlayers", NLAYER))
DROPOUT = float(_beatlab_hp.get("dropout", DROPOUT)); ATTN_LEN = int(_beatlab_hp.get("attn_len", ATTN_LEN))
LEARNING_RATE = float(_beatlab_hp.get("learning_rate", LEARNING_RATE)); N_EPOCH = int(_beatlab_cfg["epochs"])
SAVE_PATH = _beatlab_cfg["output"]; DATASET_PATH = os.path.join(os.path.dirname(_beatlab_cfg["manifest"]), "native_data.npz")
'''
    marker = "print(f'\\nProject initialized: {PROJECT_NAME}\\n', flush=True)"
    if source.count(marker) != 1: raise RuntimeError("could not find upstream train config boundary")
    source = source.replace(marker, inject + "\n" + marker)
    model_path_line="MODEL_PATH = os.path.join(project_path, 'model')"
    if source.count(model_path_line)!=1: raise RuntimeError("native checkpoint directory boundary changed")
    source=source.replace(model_path_line,"MODEL_PATH = SAVE_PATH")
    # Resume is an additive checkpoint boundary. The native state layout and
    # training/evaluation objective remain exactly upstream.
    loop = "for epoch in range(N_EPOCH):"
    resume = '''_beatlab_latest = os.path.join(MODEL_PATH, "latest.pt")
_beatlab_start = 0
_beatlab_resume = _beatlab_cfg.get("resume_checkpoint") or _beatlab_latest
if os.path.isfile(_beatlab_resume):
    _beatlab_state = torch.load(_beatlab_resume, map_location=DEVICE, weights_only=False)
    model.load_state_dict(_beatlab_state["state_dict"])
    optimizer.load_state_dict(_beatlab_state["optimizer"])
    scheduler.load_state_dict(_beatlab_state["scheduler"])
    _beatlab_start = int(_beatlab_state["epoch"]) + 1
    if "torch_rng" in _beatlab_state: torch.set_rng_state(_beatlab_state["torch_rng"].cpu())
    if "cuda_rng" in _beatlab_state: torch.cuda.set_rng_state_all([state.cpu().to(torch.uint8) for state in _beatlab_state["cuda_rng"]])
    if "numpy_rng" in _beatlab_state: np.random.set_state(_beatlab_state["numpy_rng"])
    if "python_rng" in _beatlab_state: random.setstate(_beatlab_state["python_rng"])
'''
    if source.count(loop) != 1: raise RuntimeError("native epoch loop boundary changed")
    source = source.replace(loop, resume + "\nfor epoch in range(_beatlab_start, N_EPOCH):")
    save_start="torch.save({ 'epoch': epoch,"
    save_end = "}, os.path.join(MODEL_PATH, 'trf_param_'+str(epoch).zfill(3)+'.pt'))"
    if source.count(save_start)!=1 or source.count(save_end)!=1: raise RuntimeError("native checkpoint serialization boundary changed")
    source=source.replace(save_start,"_beatlab_state = { 'epoch': epoch,")
    extra_save = '''}; _beatlab_state.update({'torch_rng': torch.get_rng_state(), 'cuda_rng': [state.cpu() for state in torch.cuda.get_rng_state_all()],
                           'numpy_rng': np.random.get_state(), 'python_rng': random.getstate()})
    torch.save(_beatlab_state, os.path.join(MODEL_PATH, 'trf_param_'+str(epoch).zfill(3)+'.pt'))
    torch.save(_beatlab_state, _beatlab_latest)'''
    source = source.replace(save_end, extra_save)
    # Missing downbeats are already represented as all -1 by native target
    # construction; don't send that sample to the downbeat decoder.
    native_call = "downbeat_DBN_acc = infer_downbeat_with_DBN(pred[:, :, 0], pred[:, :, 1], downbeat_gt, downbeat_tracker, FPS)"
    if source.count(native_call) != 1: raise RuntimeError("native downbeat evaluation boundary changed")
    source = source.replace(native_call, "downbeat_DBN_acc = (infer_downbeat_with_DBN(pred[:, :, 0], pred[:, :, 1], downbeat_gt, downbeat_tracker, FPS) if bool((downbeat_gt != -1).any()) else {'fmeasure': 0, 'cmlt': 0, 'amlt': 0})")
    return source


_COMPAT_MODULE = '''import collections, collections.abc, numpy as np
for _name in ("MutableSequence", "Mapping", "MutableMapping", "Sequence"):
    if not hasattr(collections, _name): setattr(collections, _name, getattr(collections.abc, _name))
for _name, _value in (("float", float), ("int", int), ("complex", complex), ("bool", bool)):
    if _name not in np.__dict__: setattr(np, _name, _value)
'''


_TRAIN_MODULE = r'''import argparse, os, random, time
import json
import numpy as np, torch, madmom
from torch import nn, optim
from torch.utils.data import DataLoader
from optimizer import Lookahead
from utils import AverageMeter, epoch_time, infer_beat_with_DBN, infer_downbeat_with_DBN
from DilatedTransformer import Demixed_DilatedTransformerModel
from beatlab_data import build_loaders
from beat_transformer_infer import materialize_44100
import run_beat_transformer as native_infer
from beat_transformer_infer import materialize_44100
import run_beat_transformer as native_infer

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--output',required=True); p.add_argument('--seed',type=int,default=0); p.add_argument('--membership',required=True); p.add_argument('--registry',required=True)
 p.add_argument('--dmodel',type=int,default=256); p.add_argument('--nhead',type=int,default=8); p.add_argument('--d-hid',type=int,default=1024); p.add_argument('--nlayers',type=int,default=9); p.add_argument('--dropout',type=float,default=.1); p.add_argument('--attn-len',type=int,default=5)
 p.add_argument('--learning-rate',type=float,default=1e-3); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch-size',type=int,default=1); p.add_argument('--sample-seconds',type=int,default=180)
 a=p.parse_args(); seed=a.seed; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
 if not torch.cuda.is_available(): raise RuntimeError('Beat Transformer requires CUDA; no CPU fallback is permitted')
 device=torch.device('cuda:0'); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
 fps=44100/1024; sample_size=int(fps*a.sample_seconds)
 train_loader,val_loader,_=build_loaders(a.data,fps,sample_size,seed,a.batch_size)
 membership=json.load(open(a.membership)); expected_train=set(membership['recordings']['train']); expected_val=set(membership['recordings']['validation'])
 if set(train_loader.dataset.native_recording_keys)!=expected_train or set(val_loader.dataset.native_recording_keys)!=expected_val: raise RuntimeError('native loader membership differs from explicit BeatLab partition')
 model=Demixed_DilatedTransformerModel(attn_len=a.attn_len,instr=5,ntoken=2,dmodel=a.dmodel,nhead=a.nhead,d_hid=a.d_hid,nlayers=a.nlayers,norm_first=True,dropout=a.dropout).to(device)
 optimizer=Lookahead(optim.RAdam(model.parameters(),lr=a.learning_rate),k=5,alpha=.5)
 scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=.2,patience=2,threshold=1e-3,min_lr=1e-7)
 loss_func=nn.BCEWithLogitsLoss(reduction='none',pos_weight=torch.LongTensor([1,1]).to(device)); loss_tempo=nn.BCELoss(reduction='none')
 os.makedirs(a.output,exist_ok=True); ckpt=os.path.join(a.output,'latest.pt'); start=0
 if os.path.isfile(ckpt):
  saved=torch.load(ckpt,map_location=device,weights_only=False); model.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler']); start=saved['epoch']+1
 beat_tracker=madmom.features.beats.DBNBeatTrackingProcessor(min_bpm=55.,max_bpm=215.,fps=fps,transition_lambda=10,threshold=.05)
 downbeat_tracker=madmom.features.downbeats.DBNDownBeatTrackingProcessor(beats_per_bar=[3,4],min_bpm=55.,max_bpm=215.,fps=fps,transition_lambda=10)
 for epoch in range(start,a.epochs):
  t=time.time(); model.train(); random.seed(seed+epoch); np.random.seed(seed+epoch); torch.manual_seed(seed+epoch); torch.cuda.manual_seed_all(seed+epoch)
  for keys,x,b,d,tp in train_loader:
   x=x.float().to(device); b=b.to(device); d=d.to(device); tp=tp.float().to(device); gt=torch.stack((b,d),dim=-1).float()
   optimizer.zero_grad(); pred,tempo=model(x); valid=gt.clone(); valid[gt==-1]=0; loss=loss_func(pred,valid); loss=((gt!=-1).float()*loss).mean((0,1)).sum()
   vtp=tp.clone(); vtp[tp==-1]=0; lt=loss_tempo(torch.softmax(tempo,dim=-1),vtp); lt=((tp!=-1).float()*lt).mean(); total=loss+lt
   if not torch.isfinite(total): raise RuntimeError(f'non-finite loss for {keys}')
   total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),.5); optimizer.step()
  model.eval(); vals=[]
  with torch.no_grad():
   for keys,x,b,d,tp in val_loader:
    x=x.float().to(device); b=b.to(device); d=d.to(device); tp=tp.float().to(device); gt=torch.stack((b,d),dim=-1).float(); pred,tempo=model(x)
    valid=gt.clone(); valid[gt==-1]=0; lb=((gt!=-1).float()*loss_func(pred,valid)).mean((0,1)).sum(); vtp=tp.clone(); vtp[tp==-1]=0; lt=((tp!=-1).float()*loss_tempo(torch.softmax(tempo,dim=-1),vtp)).mean(); vals.append(float(lb+lt))
    infer_beat_with_DBN(pred[:,:,0],b,beat_tracker,fps)
    if bool((d != -1).any()): infer_downbeat_with_DBN(pred[:,:,0],pred[:,:,1],d,downbeat_tracker,fps)
  if not vals: raise RuntimeError('explicit BeatLab validation membership produced no native clips')
  scheduler.step(float(np.mean(vals))); state={'epoch':epoch,'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'seed':seed,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}; torch.save(state,ckpt); torch.save(state,os.path.join(a.output,f'trf_param_{epoch:03d}.pt'))
  print(f'epoch={epoch+1} train_clips={len(train_loader)} validation_clips={len(val_loader)} val_loss={np.mean(vals):.6f} elapsed={time.time()-t:.2f}s device={device}',flush=True)
 torch.save({'state_dict':model.state_dict(),'epoch':a.epochs-1},os.path.join(a.output,'inference.pt'))
 if not os.path.isfile(ckpt): raise RuntimeError('no checkpoint produced by the Beat Transformer training run')
if __name__=='__main__': main()
'''
