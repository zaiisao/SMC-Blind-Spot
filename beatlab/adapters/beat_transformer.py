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
from beatlab.features.beat_transformer import EXCLUDED_DATASETS, safe_id

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = PROJECT_ROOT / "third-party/Beat-Transformer"
PATCH_VERSION = "beatlab-explicit-membership-native-targets-seeded-augment-v1"


def _overlay_sources() -> dict[str, str]:
    return {
        "beatlab_data.py": _DATA_MODULE,
        "train.py": _TRAIN_MODULE,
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

    def prepare_data(self, context: RunContext) -> Path:
        if not context.records:
            raise ValueError("Beat Transformer requires registry records")
        by_id = {record.recording_id: record for record in context.records}
        members = context.partition["recordings"]
        ids = [rid for role in ("train", "validation", "test") for rid in members[role]]
        missing = sorted(set(ids) - set(by_id))
        if missing:
            raise ValueError(f"partition references unknown recording IDs: {missing[:10]}")
        excluded = sorted(rid for rid in ids if by_id[rid].dataset_id in EXCLUDED_DATASETS)
        if excluded:
            raise ValueError(f"controlled Beat Transformer runs exclude SMC and GTZAN: {excluded[:10]}")
        features = context.config.get("feature_cache")
        if not features:
            raise ValueError("Beat Transformer run must set feature_cache to a verified recording-level cache")
        cache_root = Path(features).expanduser().resolve()
        out = context.output_dir / "native_data"
        staging = Path(tempfile.mkdtemp(prefix=".bt-data-", dir=context.output_dir))
        try:
            data, annotation, audio = {}, {}, {}
            membership = {"train": [], "validation": [], "test": []}
            slot_role = {"test": 0, "validation": 1, "train": 2}
            for role in ("test", "validation", "train"):
                for rid in members[role]:
                    record = by_id[rid]
                    key = rid
                    cache = cache_root / safe_id(rid) / "demixed.npy"
                    metadata = cache.with_suffix(".json")
                    if not cache.is_file() or not metadata.is_file():
                        # Registry can point at a verified feature tensor in-place.
                        native = Path(record.feature_path) if record.feature_path else None
                        if not native or not native.is_file() or native.suffix != ".npy":
                            raise FileNotFoundError(f"Beat Transformer native cache missing for {rid}: expected {cache}")
                        cache = native
                    import numpy as np
                    arr = np.load(cache, mmap_mode="r", allow_pickle=False)
                    if arr.ndim != 3 or arr.shape[1:] != (5, 128):
                        raise ValueError(f"incompatible native Beat Transformer tensor for {rid}: {arr.shape} at {cache}")
                    if metadata.is_file():
                        import hashlib
                        meta = json.loads(metadata.read_text())
                        digest = hashlib.sha256(cache.read_bytes()).hexdigest()
                        if meta.get("feature_sha256") != digest:
                            raise ValueError(f"Beat Transformer feature-cache checksum mismatch for {rid}: {cache}")
                    # Each recording is a native top-level key so it retains an
                    # explicit slot and can never be selected by upstream folds.
                    data[key] = [[], [], []]
                    annotation[key] = [[], [], []]
                    audio[key] = [[], [], []]
                    data[key][slot_role[role]].append(np.asarray(arr, dtype=np.float32))
                    bt = np.asarray(record.beat_times, dtype=np.float32)
                    if record.downbeat_available and record.beat_positions and len(record.beat_positions) == len(bt):
                        ann = np.column_stack((bt, np.asarray(record.beat_positions, dtype=np.float32)))
                    else:
                        ann = bt
                    annotation[key][slot_role[role]].append(ann)
                    audio[key][slot_role[role]].append(str(cache))
                    membership[role].append(rid)
            npz_path = staging / "explicit_partition.npz"
            npz_data = {"data": data, "annotation": annotation, "audio": audio}
            # Uncompressed ZIP avoids a second expensive compression pass over
            # hundreds of MB while retaining the native NumPy object container.
            import numpy as np, zipfile
            with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_STORED) as archive:
                for key, value in npz_data.items():
                    import io
                    buf=io.BytesIO(); np.save(buf, np.asarray([value], dtype=object), allow_pickle=True)
                    archive.writestr(key + ".npy", buf.getvalue())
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
        expected = {"revision": revision, "patch_version": PATCH_VERSION}
        if marker.exists() and json.loads(marker.read_text()) == expected and (overlay / "code/beat_transformer_infer.py").is_file():
            return overlay
        if overlay.exists(): shutil.rmtree(overlay)
        overlay.mkdir(parents=True)
        archive = subprocess.check_output(["git", "-C", str(self.repository), "archive", revision, "code"])
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tf:
            tf.extractall(overlay)
        # Keep the exact pinned model, optimizer, decoder and dataset target code.
        dataset_path = overlay / "code/spectrogram_dataset.py"
        dataset_source = dataset_path.read_text()
        if dataset_source.count("        np.random.seed()") != 1:
            raise RuntimeError("pinned native dataset augmentation hook changed; refusing unreviewed patch")
        dataset_source = dataset_source.replace("        np.random.seed()", "        # BeatLab seeds NumPy and DataLoader before each epoch.")
        dataset_path.write_text(dataset_source)
        for filename, source in _overlay_sources().items():
            (overlay / "code" / filename).write_text(source)
        shutil.copy2(PROJECT_ROOT / "scripts/beatlab/beat_transformer_infer.py", overlay / "code/beat_transformer_infer.py")
        marker.write_text(json.dumps(expected, sort_keys=True, indent=2) + "\n")
        return overlay

    def training_command(self, context: RunContext):
        self._python = context.config.get("python_executable")
        overlay = self._runtime_overlay(context)
        hyper = dict(context.config.get("hyperparameters", {}))
        allowed = {"dmodel", "nhead", "d_hid", "nlayers", "dropout", "attn_len", "learning_rate", "epochs", "batch_size", "sample_seconds", "seed"}
        unknown = sorted(set(hyper) - allowed)
        if unknown: raise ValueError(f"unknown Beat Transformer hyperparameters: {unknown}")
        if "sample_seconds" in hyper and int(hyper["sample_seconds"]) != 180:
            raise ValueError("Beat Transformer native training excerpts are fixed at 180 seconds")
        return [str(self._python_executable()), str(overlay / "code/train.py"), "--data", str(context.output_dir / "native_data/explicit_partition.npz"),
                "--output", str(context.output_dir / "checkpoints"), "--seed", str(context.config.get("seed", 0)),
                "--membership", str(context.output_dir / "native_data/membership.json"),
                "--registry", str(context.output_dir / "native_data/registry.json"),
                *sum((["--" + str(k).replace("_", "-"), str(v)] for k, v in sorted(hyper.items()) if k != "seed"), [])]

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


_DATA_MODULE = r'''import numpy as np, zipfile
from torch.utils.data import DataLoader
from spectrogram_dataset import dataset_processing

def build_loaders(path, fps, sample_size, seed, batch_size=1):
    with zipfile.ZipFile(path) as z:
        payload={k:np.load(z.open(k+".npy"),allow_pickle=True).item() for k in ("data","annotation","audio")}
    # Keys are unique recording IDs; the native fold loop is reduced to exactly
    # three BeatLab slots: 0=test, 1=validation, 2=train.
    data=payload["data"]; annotation=payload["annotation"]; audio=payload["audio"]
    base=dict(full_data=data, full_annotation=annotation, fps=fps, sample_size=sample_size, num_folds=3)
    train=dataset_processing(**base, audio_files=audio, mode="train", fold=0)
    val=dataset_processing(**base, audio_files=audio, mode="validation", fold=0)
    test=dataset_processing(**base, audio_files=audio, mode="test", fold=0)
    # Re-mask invalid tempo distributions explicitly: upstream's no-tempo bin
    # index -1 aliases the final class during target creation.
    for ds in (train, val, test):
        for i, target in enumerate(ds.tempi):
            if not np.isfinite(target).all() or target.sum() <= 0:
                ds.tempi[i] = np.full(300, -1, dtype=np.float32)
    train.native_recording_keys = [k for k, slots in data.items() if slots[2]]
    val.native_recording_keys = [k for k, slots in data.items() if slots[1]]
    test.native_recording_keys = [k for k, slots in data.items() if slots[0]]
    return (DataLoader(train,batch_size=batch_size,shuffle=True), DataLoader(val,batch_size=1,shuffle=False), DataLoader(test,batch_size=1,shuffle=False))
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
