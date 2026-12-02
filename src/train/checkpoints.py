"""Atomic epoch checkpoints and safe tensor-based RNG snapshots."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import torch


def cpu_state(module):
    return {name:value.detach().cpu().clone() for name,value in module.state_dict().items()}


def atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(value,temporary)
    temporary.replace(path)


def atomic_json_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temporary.replace(path)


def capture_rng(generator):
    state = np.random.get_state()
    return {"python":random.getstate(),"numpy_name":state[0],
            "numpy_keys":torch.from_numpy(state[1].astype(np.int64)),
            "numpy_position":state[2],"numpy_has_gauss":state[3],"numpy_cached_gaussian":state[4],
            "torch_cpu":torch.get_rng_state(),"torch_cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "sampler":generator.get_state()}


def restore_rng(value, generator):
    random.setstate(value["python"])
    np.random.set_state((value["numpy_name"],value["numpy_keys"].cpu().numpy().astype(np.uint32),
                         value["numpy_position"],value["numpy_has_gauss"],value["numpy_cached_gaussian"]))
    torch.set_rng_state(value["torch_cpu"].cpu())
    if torch.cuda.is_available() and value["torch_cuda"]:
        torch.cuda.set_rng_state_all([state.cpu() for state in value["torch_cuda"]])
    generator.set_state(value["sampler"].cpu())


def data_fingerprint(project_root):
    paths = ["selected_categories.txt","configs/dataset.json","manifests/model_train.ndjson",
             "manifests/val_select.ndjson"]
    return {path:hashlib.sha256((Path(project_root)/path).read_bytes()).hexdigest() for path in paths}


def file_sha256(path):
    checksum=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def resume_stage_config(config, stage):
    """Compare only settings used by this stage; B-only edits cannot break A recovery."""
    relevant = deepcopy(config)
    for other in ("warmup","pretrain","finetune"):
        if other != stage:
            relevant.pop(other,None)
    if stage == "warmup":
        relevant.pop("temporal_regularization",None)
        relevant.pop("horizons",None)
    if stage == "pretrain":
        relevant.setdefault("pretrain",{}).setdefault("augmentation_prediction_weight",0.0)
    return relevant
