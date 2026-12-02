"""Audit data and profile the longest training drawings on the selected device."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT_ROOT))

from src.data.dataset import SketchPrefixDataset,collate_drawings
from src.models import ModelConfig,SketchModel
from src.train.engine import seed_everything,select_device,train_epoch
from src.train.checkpoints import atomic_json_save


def audit_data():
    categories=(PROJECT_ROOT/"selected_categories.txt").read_text(encoding="utf-8-sig").splitlines()
    assert len(categories)==len(set(categories))==15
    audit=json.loads((PROJECT_ROOT/"docs/dataset_selection_audit.json").read_text(encoding="utf-8"))
    for entry in audit["classes"]:
        path=PROJECT_ROOT/"data_all"/(entry["category"]+".ndjson.gz")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==entry["sha256"]
    assert len(list((PROJECT_ROOT/"data_all").glob("*.ndjson.gz")))==15
    expected={"model_train":18000,"confidence_train":3000,"val_cal":1500,"val_select":3000,"test":4500}
    seen=set()
    for name,count in expected.items():
        rows=[json.loads(line) for line in (PROJECT_ROOT/"manifests"/(name+".ndjson")).read_text(encoding="utf-8").splitlines()]
        ids={row["key_id"] for row in rows}
        assert len(rows)==len(ids)==count and not seen.intersection(ids)
        assert all(row["split"]==name and categories[row["label_id"]]==row["word"] for row in rows)
        seen.update(ids)
    return {"source_hashes_unchanged":True,"parent_splits_disjoint":True,"original_drawings":len(seen)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path,help="Completed ConvNeXt warmup/pretrain/finetune best.pt.")
    parser.add_argument("--device",default="auto")
    parser.add_argument("--stage",choices=["pretrain","finetune"],default="finetune")
    parser.add_argument("--output",type=Path,default=PROJECT_ROOT/"results/convnext_preflight/readiness.json")
    args=parser.parse_args()
    seed_everything(2026)
    device=select_device(args.device)
    report={"data":audit_data(),"device":str(device)}
    print(json.dumps({"event":"data_audit_passed",**report["data"]}),flush=True)
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    config=ModelConfig(**checkpoint["model_config"])
    if config.encoder_type!="convnext_tiny":
        raise ValueError("This verification requires a ConvNeXt checkpoint.")
    model=SketchModel(config,initialize_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    if not bool(model.target.statistics_ready):
        raise ValueError("Target calibration is incomplete.")
    del checkpoint["model_state"]
    data=SketchPrefixDataset(PROJECT_ROOT,"model_train",augment=True,image_size=config.image_size)
    indices=sorted(range(len(data)),key=lambda i:data.records[i]["num_strokes"],reverse=True)[:4]
    batch=collate_drawings([data[index] for index in indices])
    lengths=batch["valid_steps"].sum(1).tolist()
    print(json.dumps({"event":"long_sequence_profile_start","drawing_lengths":lengths}),flush=True)
    target_before=model.target.fingerprint()
    train_config=deepcopy(checkpoint["training_config"])
    if args.stage=="pretrain":
        recipe=train_config["pretrain"]
        groups=model.optimizer_groups("pretrain",recipe["learning_rate"],
                                       backbone_learning_rate=recipe.get("backbone_learning_rate"))
    else:
        groups=model.optimizer_groups("finetune",0.0001,0.0003,backbone_learning_rate=0.00001)
    optimizer=torch.optim.AdamW(groups,weight_decay=0.01)
    profile=train_epoch(model,[batch],optimizer,args.stage,train_config,device)
    assert profile["optimizer_steps"]==1 and model.target.fingerprint()==target_before
    report["longest_training_batch"]={"stage":args.stage,"original_strokes":lengths,
        "augmented_strokes":batch["augmented_valid_steps"].sum(1).tolist(),**profile,"target_unchanged":True}
    gradients={name:sum(float(p.grad.detach().abs().sum()) for p in module.parameters() if p.grad is not None)
               for name,module in [("convnext",model.frame_encoder.backbone),("temporal",model.temporal),
                                   ("decoder",model.future_decoder),("state_readout",model.state_readout)]}
    assert all(value>0 for value in gradients.values())
    report["gradient_absolute_sum"]=gradients
    model.eval()
    with torch.no_grad():
        frames=batch["frames"][:2,:6].to(device)
        full=model(frames)
        altered=frames.clone()
        altered[:,3:]=torch.rand_like(altered[:,3:])
        replaced=model(altered)
        prefix=model(frames[:,:3])
        padded=model(torch.cat([frames,torch.full_like(frames[:,:2],float("nan"))],dim=1),
                     torch.tensor([[True]*6+[False]*2]*2,device=device))
        errors={"future_replacement":float((full.logits[:,:3]-replaced.logits[:,:3]).abs().max()),
                "prefix_recompute":float((full.logits[:,:3]-prefix.logits).abs().max()),
                "padding":float((full.logits-padded.logits[:,:6]).abs().max()),
                "state_readout_prefix":float((full.state_features[:,:3]-prefix.state_features).abs().max())}
        assert all(value<1e-5 for value in errors.values()),errors
    report["causality_max_absolute_error"]=errors
    report["full_training_started"]=False
    report["classification_performance_established"]=False
    atomic_json_save(report,args.output)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
