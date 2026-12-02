"""Run pretrained ConvNeXt + causal MAE stages with epoch-boundary recovery."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import SketchPrefixDataset, collate_drawings
from src.models import ModelConfig, SketchModel
from src.models.checkpoint import restore_model_state
from src.train.checkpoints import (atomic_json_save, atomic_torch_save, capture_rng,
                                    cpu_state, data_fingerprint, file_sha256, restore_rng, resume_stage_config)
from src.train.engine import evaluate, seed_everything, select_device, train_epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["warmup","pretrain","finetune"])
    parser.add_argument("--model-config",type=Path,default=PROJECT_ROOT/"configs/model.json")
    parser.add_argument("--training-config",type=Path,default=PROJECT_ROOT/"configs/training.json")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--init-checkpoint",type=Path,help="Initialize a new stage from the preceding stage's best.pt.")
    source.add_argument("--resume",type=Path,help="Continue the same stage from its last.pt epoch boundary.")
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--device",default=None)
    parser.add_argument("--epochs",type=int,help="Total target epochs, including already completed epochs on resume.")
    parser.add_argument("--batch-size",type=int)
    parser.add_argument("--accumulation-steps",type=int)
    parser.add_argument("--max-steps",type=int,help="Limit micro-batches per epoch and validation for debugging.")
    parser.add_argument("--limit-per-class",type=int)
    parser.add_argument("--horizons",type=int,nargs="+")
    parser.add_argument("--no-temporal-regularization",action="store_true")
    parser.add_argument("--no-pretrain-augmentation",action="store_true",
                         help="Use only clean trajectories in B for an ablation.")
    parser.add_argument("--overwrite",action="store_true",help="Replace existing checkpoints in the named output directory.")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in
           (args.epochs,args.batch_size,args.accumulation_steps,args.max_steps,args.limit_per_class)):
        parser.error("Epoch, batch, accumulation, step and class limits must be positive.")
    if args.stage != "warmup" and args.init_checkpoint is None and args.resume is None:
        parser.error("pretrain/finetune requires --init-checkpoint or --resume.")
    config = json.loads(args.training_config.read_text(encoding="utf-8"))
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.accumulation_steps is not None:
        config["accumulation_steps"] = args.accumulation_steps
    if args.horizons is not None:
        config["horizons"] = args.horizons
    if args.no_temporal_regularization:
        config["temporal_regularization"] = {"alignment_weight":0,"velocity_weight":0,
                                              "smoothness_weight":0,"evidence_temperature":0.25}
    if args.no_pretrain_augmentation:
        config["pretrain"]["augmentation_prediction_weight"] = 0.0
    if config["pretrain"].get("augmentation_prediction_weight",0.0) < 0:
        raise ValueError("augmentation_prediction_weight must be nonnegative.")
    seed_everything(config["seed"])
    device = select_device(args.device or config["device"])
    model_config = ModelConfig.load(args.model_config)
    if not config["horizons"] or len(set(config["horizons"])) != len(config["horizons"]):
        raise ValueError("horizons must be nonempty and unique.")
    if any(h < 1 or h > model_config.max_horizon for h in config["horizons"]):
        raise ValueError("Requested horizon is outside the model decoder range.")
    incoming = args.resume or args.init_checkpoint
    checkpoint = torch.load(incoming,map_location="cpu",weights_only=True) if incoming else None
    model = SketchModel(model_config,initialize_pretrained=checkpoint is None).to(device)
    initialized = []
    inherited_debug = False
    if checkpoint is not None:
        if ModelConfig(**checkpoint["model_config"]).to_dict() != model_config.to_dict():
            # Lists/tuples in JSON are semantically equivalent.
            if json.dumps(ModelConfig(**checkpoint["model_config"]).to_dict(),sort_keys=True) != json.dumps(model_config.to_dict(),sort_keys=True):
                raise ValueError("Checkpoint architecture differs from the selected encoder/configuration.")
        initialized = restore_model_state(model,checkpoint["model_state"])
        inherited_debug = checkpoint["debug_run"]
        if initialized:
            print(f"Initialized new auxiliary modules: {initialized}",flush=True)
        if args.init_checkpoint and not bool(model.target.statistics_ready):
            raise ValueError("Use a completed warmup/best.pt with calibrated target statistics.")
    if inherited_debug and args.limit_per_class is None and args.max_steps is None:
        raise ValueError("A debug checkpoint cannot initialize a full run; start formal warmup from pretrained weights.")
    debug = inherited_debug or args.max_steps is not None or args.limit_per_class is not None
    output = args.output_dir or (args.resume.parent if args.resume else
                                 PROJECT_ROOT/"checkpoints"/model_config.encoder_type/args.stage)
    output.mkdir(parents=True,exist_ok=True)
    if not args.resume and not args.overwrite and any((output/name).exists() for name in ("best.pt","last.pt")):
        raise FileExistsError(f"Existing training artifacts in {output}; use --resume or choose a new --output-dir.")
    fingerprint = data_fingerprint(PROJECT_ROOT)
    if args.resume:
        if checkpoint["stage"] != args.stage or "optimizer_state" not in checkpoint:
            raise ValueError("Resume must use last.pt from the same training stage.")
        if (resume_stage_config(checkpoint["training_config"],args.stage) != resume_stage_config(config,args.stage)
                or checkpoint["data_fingerprint"] != fingerprint):
            raise ValueError("Resume requires unchanged training configuration, data manifests and augmentation settings.")
        if (checkpoint["max_steps"],checkpoint["limit_per_class"]) != (args.max_steps,args.limit_per_class):
            raise ValueError("Resume requires the same debug limits as the original run.")
    print(json.dumps({"event":"initializing","stage":args.stage,"encoder":model_config.encoder_type,
                      "pretrained_weights":model_config.pretrained_weights,"device":str(device),
                      "image_size":model_config.image_size,"debug_run":debug},ensure_ascii=False),flush=True)
    use_augmentation = (args.stage=="finetune" or
                        (args.stage=="pretrain" and config["pretrain"].get("augmentation_prediction_weight",0.0)>0))
    train_data = SketchPrefixDataset(PROJECT_ROOT,"model_train",augment=use_augmentation,
                                      limit_per_class=args.limit_per_class,image_size=model_config.image_size)
    val_data = SketchPrefixDataset(PROJECT_ROOT,"val_select",limit_per_class=args.limit_per_class,
                                    image_size=model_config.image_size)
    common = {"batch_size":config["batch_size"],"num_workers":config["num_workers"],
              "collate_fn":collate_drawings,"pin_memory":device.type=="cuda"}
    generator = torch.Generator().manual_seed(config["seed"])
    train_loader = DataLoader(train_data,shuffle=True,generator=generator,**common)
    val_loader = DataLoader(val_data,shuffle=False,**common)
    stage_config = config[args.stage]
    epochs = args.epochs or stage_config["epochs"]
    if args.stage == "finetune":
        groups = model.optimizer_groups(args.stage,stage_config.get("temporal_learning_rate",stage_config["backbone_learning_rate"]),
                                         stage_config["head_learning_rate"],backbone_learning_rate=stage_config["backbone_learning_rate"])
    else:
        groups = model.optimizer_groups(args.stage,stage_config["learning_rate"],
                                         backbone_learning_rate=stage_config.get("backbone_learning_rate"))
    optimizer = torch.optim.AdamW(groups,weight_decay=config["weight_decay"])
    metadata = {"stage":args.stage,"debug_run":debug,"model_config":model_config.to_dict(),
                "training_config":config,"torch_version":str(torch.__version__),"device":str(device),
                "cudnn_tf32":torch.backends.cudnn.allow_tf32,"matmul_tf32":torch.backends.cuda.matmul.allow_tf32,
                "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None,
                "train_drawings":len(train_data),"validation_drawings":len(val_data),
                "init_checkpoint":str(args.init_checkpoint) if args.init_checkpoint else None,
                "init_checkpoint_sha256":file_sha256(args.init_checkpoint) if args.init_checkpoint else None,
                "max_steps":args.max_steps,"limit_per_class":args.limit_per_class,
                "initialized_modules":initialized,"data_fingerprint":fingerprint,
                "render_config":train_data.render_config.to_dict(),"stage_complete":False}
    metadata["training_augmentation_enabled"] = use_augmentation
    best_score,best_state,stale_epochs,history,start_epoch = None,None,0,[],0
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        best_score,best_state = checkpoint["best_score"],checkpoint["best_model_state"]
        stale_epochs,history,start_epoch = checkpoint["stale_epochs"],checkpoint["history"],checkpoint["completed_epochs"]
        restore_rng(checkpoint["rng_state"],generator)
        metadata["init_checkpoint"] = checkpoint["init_checkpoint"]
        metadata["init_checkpoint_sha256"] = checkpoint.get("init_checkpoint_sha256")
    if start_epoch >= epochs:
        raise ValueError(f"Already completed {start_epoch} epochs; increase --epochs to continue.")
    atomic_json_save(metadata,output/"run_config.json")
    for epoch in range(start_epoch,epochs):
        print(json.dumps({"event":"epoch_start","stage":args.stage,"epoch":epoch+1,"total_epochs":epochs}),flush=True)
        train_data.set_epoch(epoch)
        training = train_epoch(model,train_loader,optimizer,args.stage,config,device,max_steps=args.max_steps)
        print(json.dumps({"event":"validation_start","epoch":epoch+1}),flush=True)
        validation = evaluate(model,val_loader,args.stage,config,device,max_steps=args.max_steps)
        score = validation["mean_budget_accuracy"] if args.stage=="finetune" else -validation["loss"]
        history.append({"epoch":epoch+1,"train":training,"validation":validation})
        print(json.dumps(history[-1],ensure_ascii=False),flush=True)
        current = cpu_state(model)
        if best_score is None or score > best_score:
            best_score,best_state,stale_epochs = score,current,0
            atomic_torch_save({**metadata,"model_state":best_state,"history":history,
                               "best_score":best_score,"target_fingerprint":model.target.fingerprint()},output/"best.pt")
        else:
            stale_epochs += 1
        atomic_torch_save({**metadata,"model_state":current,"best_model_state":best_state,
                           "optimizer_state":optimizer.state_dict(),"rng_state":capture_rng(generator),
                           "history":history,"completed_epochs":epoch+1,"stale_epochs":stale_epochs,
                           "best_score":best_score},output/"last.pt")
        atomic_json_save(history,output/"history.json")
        if stale_epochs >= config["patience"]:
            break
    if not any(row["train"]["optimizer_steps"] for row in history):
        raise ValueError("No optimizer steps were performed; increase the sample/step limit.")
    model.load_state_dict(best_state)
    calibrated = None
    if args.stage == "warmup":
        print(json.dumps({"event":"target_calibration_start","drawings":len(train_data)}),flush=True)
        model.target.freeze_from(model.frame_encoder)
        calibrated = model.target.calibrate(DataLoader(train_data,shuffle=False,**common),device)
    artifact = {**metadata,"stage_complete":True,"model_state":cpu_state(model),"history":history,
                "target_fingerprint":model.target.fingerprint(),"target_statistics_drawings":calibrated,
                "best_score":best_score,"completed_epochs":len(history)}
    atomic_torch_save(artifact,output/"best.pt")
    atomic_json_save({name:value for name,value in artifact.items() if name not in ("model_state","history")},output/"summary.json")
    print(f"Saved: {output/'best.pt'} (debug_run={debug}); resume point: {output/'last.pt'}",flush=True)


if __name__ == "__main__":
    main()
