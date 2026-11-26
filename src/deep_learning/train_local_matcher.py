#!/usr/bin/env python3
"""Fit the predefined local-matcher suite; freeze ALL checkpoints before real tests."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
from torch import nn

from local_data import load_bundle, prepare_inputs
from local_matcher import VARIANTS, make_model, reliability_loss
from neutral_corruptions import NeutralCorruptions
from occlusion_protocol import require, read_json
from protocol import ROOT, output_path, project_path, file_hash
from run_cnn import set_seed, write_csv, write_json


def utcnow():
    return datetime.now(timezone.utc).isoformat()


@torch.inference_mode()
def score(model, queries, gallery, targets, batch_size):
    model.eval()
    encoded = model.encode(gallery) if hasattr(model,"encode") else None
    losses, correct = 0., 0
    for start in range(0,len(queries),batch_size):
        x,y=queries[start:start+batch_size],targets[start:start+batch_size]
        logits=model.compare_encoded(model.encode(x),encoded) if encoded is not None else model(x)
        losses+=float(nn.functional.cross_entropy(logits,y,reduction="sum"))
        correct+=int((logits.argmax(1)==y).sum())
    return losses/len(queries),correct/len(queries)


def load_trained(path):
    cp=torch.load(path,map_location="cpu",weights_only=True)
    model=make_model(cp["variant"],cp["positions"],cp["mean"],cp["std"],cp["settings"],len(cp["classes"]))
    model.load_state_dict(cp["state_dict"])
    model.eval()
    return model,cp


def train_job(suite, arm, variant, seed):
    config=read_json(suite/"config.json")
    settings=config["training"]
    torch.set_num_threads(settings["threads"])
    set_seed(seed)
    folder=suite/arm/variant/f"seed_{seed}"
    if (folder/"training.json").is_file() and read_json(folder/"training.json").get("status")=="complete":
        require((folder/"best.pt").is_file(),"Complete job missing checkpoint")
        return
    if folder.exists():
        folder.rename(folder.with_name(folder.name+"-interrupted-"+str(time.time_ns())))
    folder.mkdir(parents=True)
    input_folder=suite/"inputs"/arm
    # Deliberately never load test.npz in this process.
    bundle=load_bundle(input_folder/"training.npz")
    bank=load_bundle(input_folder/"validation_corruptions.npz")
    train=torch.from_numpy(bundle["train_l1"])
    val=torch.from_numpy(bundle["validation_l1"])
    val_aug=torch.from_numpy(bank["views"].reshape(-1,106,33))
    labels=torch.arange(len(bundle["classes"]))
    aug_labels=labels.repeat(len(bank["views"]))
    spec=VARIANTS[variant]
    model=make_model(variant,bundle["positions"],bundle["mean"],bundle["std"],config["model"],len(labels))
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings["learning_rate"],weight_decay=settings["weight_decay"])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,factor=settings["scheduler_factor"],patience=settings["scheduler_patience"],min_lr=settings["minimum_learning_rate"])
    order_rng=np.random.default_rng(seed+config["corruptions"]["order_seed_offset"])
    corrupt=NeutralCorruptions(bundle["train_l1"].reshape(-1,106,33),np.tile(np.arange(len(labels)),2),
                              bundle["train_ids"].reshape(-1),bundle["positions"],seed+config["corruptions"]["training_seed_offset"])
    best,stale,best_epoch=float("inf"),0,0
    history,trace_rows=[],[]
    started=time.perf_counter()
    for epoch in range(1,settings["epochs"]+1):
        batches=[]
        for direction in (0,1):
            order=order_rng.permutation(len(labels))
            batches.extend((direction,order[i:i+settings["batch_size"]]) for i in range(0,len(order),settings["batch_size"]))
        order_rng.shuffle(batches)
        model.train()
        accumulated,steps=0.,0
        for direction,chosen in batches:
            query,truth,gallery=train[direction,chosen],labels[chosen],train[1-direction]
            # Genuine queries/templates are always from distinct acquisitions.
            optimizer.zero_grad(set_to_none=True)
            logits,details=model(query,gallery,return_details=True)
            loss=nn.functional.cross_entropy(logits,truth)
            if spec["regime"]=="N1":
                aug,target,trace=corrupt.apply(query.numpy(),chosen)
                logits_aug,details_aug=model(torch.from_numpy(aug),gallery,return_details=True)
                loss=.5*(loss+nn.functional.cross_entropy(logits_aug,truth))
                if spec["gate"]=="reliability":
                    clean_target=torch.ones(len(chosen),106)
                    auxiliary=.5*(reliability_loss(details["reliability"],clean_target)+reliability_loss(details_aug["reliability"],torch.from_numpy(target)))
                    loss=loss+settings["reliability_lambda"]*auxiliary
                for label,t in zip(chosen,trace):
                    trace_rows.append((epoch,direction,int(label),t["kind"],t["donor_index"],t["eta"],t["mask"]))
            require(torch.isfinite(loss).item(),"Non-finite training loss")
            loss.backward()
            optimizer.step()
            accumulated+=float(loss.detach());steps+=1
        clean_loss,clean_accuracy=score(model,val,train[0],labels,settings["validation_batch_size"])
        if spec["regime"]=="N1":
            aug_loss,aug_accuracy=score(model,val_aug,train[0],aug_labels,settings["validation_batch_size"])
            criterion=.5*(clean_loss+aug_loss)
        else:
            aug_loss,aug_accuracy,criterion=clean_loss,clean_accuracy,clean_loss
        history.append({"epoch":epoch,"train_objective":accumulated/steps,"validation_criterion":criterion,
                        "validation_clean_loss":clean_loss,"validation_clean_accuracy":clean_accuracy,
                        "validation_synthetic_loss":aug_loss,"validation_synthetic_accuracy":aug_accuracy,
                        "learning_rate":optimizer.param_groups[0]["lr"]})
        if criterion<best-settings["min_delta"]:
            best,best_epoch,stale=criterion,epoch,0
            cp={"schema_version":1,"arm":arm,"variant":variant,"seed":seed,"epoch":epoch,"validation_criterion":criterion,
                "classes":bundle["classes"].tolist(),"positions":torch.from_numpy(bundle["positions"]),
                "mean":torch.from_numpy(bundle["mean"]),"std":torch.from_numpy(bundle["std"]),"settings":config["model"],
                "state_dict":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                "gallery_l1":train[0].clone(),"gallery_ids":bundle["train_ids"][0].tolist(),
                "training_sha256":file_hash(input_folder/"training.npz"),"validation_bank_sha256":file_hash(input_folder/"validation_corruptions.npz"),
                "selection":"clean neutral CE" if spec["regime"]=="N0" else "0.5 clean neutral CE + 0.5 fixed synthetic neutral CE"}
            temporary=folder/"best.pt.tmp"
            torch.save(cp,temporary);temporary.replace(folder/"best.pt")
        else:
            stale+=1
        scheduler.step(criterion)
        if epoch==1 or epoch%25==0:
            write_csv(folder/"history.csv",history)
            print(f"{arm}/{variant}/{seed} epoch={epoch} J={criterion:.4f} val_clean={clean_accuracy:.3f} val_aug={aug_accuracy:.3f}",flush=True)
        if stale>=settings["patience"]:
            break
    write_csv(folder/"history.csv",history)
    if trace_rows:
        np.savez_compressed(folder/"augmentation_trace.npz",epoch=np.array([r[0] for r in trace_rows],dtype=np.int16),
                            direction=np.array([r[1] for r in trace_rows],dtype=np.int8),class_index=np.array([r[2] for r in trace_rows],dtype=np.int16),
                            kind=np.array([r[3] for r in trace_rows],dtype=np.int8),donor_index=np.array([r[4] for r in trace_rows],dtype=np.int16),
                            eta=np.array([r[5] for r in trace_rows],dtype=np.float32),mask_packbits=np.stack([r[6] for r in trace_rows]))
    selected,cp=load_trained(folder/"best.pt")
    with torch.inference_mode():
        if hasattr(selected,"encode"):
            np.savez_compressed(folder/"gallery_embeddings.npz",embeddings=selected.encode(train[0]).numpy(),sample_ids=bundle["train_ids"][0])
    result={"status":"complete","arm":arm,"variant":variant,"seed":seed,"best_epoch":best_epoch,"epochs_run":len(history),
            "best_validation_criterion":best,"seconds":time.perf_counter()-started,"test_evaluated":False,
            "parameters":sum(p.numel() for p in model.parameters()),"checkpoint_sha256":file_hash(folder/"best.pt")}
    write_json(folder/"training.json",result)
    print(json.dumps(result),flush=True)


def validate_config(config):
    require(set(config["variants"]).issubset(VARIANTS),"Unknown variants")
    require(config["arms"]==["registered","unregistered"],"Keep paired registration arms")
    require(config["seeds"]==[17,29,43,71,101],"Preserve five predefined seeds")
    # The generator contract is deliberately fixed for this v1 experiment.
    require(config["corruptions"]["fractions"]==[.1,.25,.4] and config["corruptions"]["eta_range"]==[.6,1.],"Unsupported corruption policy")
    require(config["corruptions"]["training_probabilities"]=={"clean":.5,"disk":.35,"independent":.15},"Unsupported corruption probabilities")
    require(config["corruptions"]["validation_kinds"]==["disk","band","independent"] and config["corruptions"]["mask_is_model_input"] is False,"Unsupported validation/mask policy")


def run_suite(config_path, override=None, dry_run=False, resume=False):
    config=read_json(config_path);validate_config(config)
    output=output_path(override or config["output_root"])
    source=project_path(config["source_evaluation"])
    require(output!=ROOT/"data" and not output.is_relative_to(source) and not source.is_relative_to(output),"Separate suite input/output directories required")
    jobs=[(arm,variant,seed) for arm in config["arms"] for variant in config["variants"] for seed in config["seeds"]]
    if dry_run:
        with tempfile.TemporaryDirectory(dir=ROOT/"data",prefix=".local-preflight-") as tmp:
            metadata=prepare_inputs(config,Path(tmp))
        print(json.dumps({"jobs":len(jobs),"subjects":len(metadata["classes"]),"variants":config["variants"],"arms":config["arms"],"epochs_max":config["training"]["epochs"],"selection_uses_real_occlusions":False},indent=2))
        return output
    if resume and (output/"run.json").is_file() and read_json(output/"run.json")["status"]=="complete":
        require(read_json(output/"config.json")==config,"Cannot change a completed suite configuration")
        frozen=read_json(output/"frozen_checkpoints.json")
        for entry in frozen["checkpoints"]:
            require(file_hash(Path(entry["path"]))==entry["sha256"],"Completed checkpoint changed")
        require((output/"REPORT.md").is_file() and (output/"evaluation/summary.json").is_file(),"Completed suite missing results")
        print(f"Suite already complete; preserved frozen checkpoints and results: {output}",flush=True)
        return output
    if output.exists():
        require(resume,"Existing suite; use --resume to continue frozen jobs")
        require(read_json(output/"config.json")==config,"Cannot change a frozen suite configuration")
        provenance=read_json(output/"provenance.json")
        for path,digest in provenance["source_sha256"].items():
            require(file_hash(ROOT/path)==digest,f"Frozen training source changed: {path}")
    else:
        output.mkdir(parents=True)
        write_json(output/"config.json",config)
        metadata=prepare_inputs(config,output)
        files=["local_matcher.py","neutral_corruptions.py","local_data.py","train_local_matcher.py","model.py","protocol.py"]
        provenance={"created_at_utc":utcnow(),"input":metadata,"config_sha256":file_hash(config_path),
                    "source_sha256":{str((ROOT/"src/deep_learning"/name).relative_to(ROOT)):file_hash(ROOT/"src/deep_learning"/name) for name in files},
                    "environment":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,"device":"cpu","threads_per_worker":config["training"]["threads"],"workers":config["training"]["workers"]},
                    "jobs":len(jobs),"scope":config["scope"]}
        write_json(output/"provenance.json",provenance)
        for relative,digest in provenance["source_sha256"].items():
            path=ROOT/relative
            require(file_hash(path)==digest,"Source changed during snapshot")
            snapshot=output/"source_snapshot"/relative
            snapshot.parent.mkdir(parents=True,exist_ok=True)
            snapshot.write_bytes(path.read_bytes())
        (output/"protocol_before_training.md").write_bytes(project_path(config["protocol_document"]).read_bytes())
        write_json(output/"run.json",{"status":"training","test_evaluated":False,"jobs":len(jobs),"created_at_utc":utcnow()})
    for path,digest in provenance["input"]["source_hashes"].items():
        require(file_hash(Path(path))==digest,f"Source input changed: {path}")
    for arm,hashes in provenance["input"]["derived_hashes"].items():
        for name,digest in hashes.items():
            require(file_hash(output/"inputs"/arm/name)==digest,f"Derived input changed: {arm}/{name}")
    def execute(job):
        arm,variant,seed=job
        log=output/"logs"/f"{arm}-{variant}-{seed}.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("a") as handle:
            process=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker",str(output),"--arm",arm,"--variant",variant,"--seed",str(seed)],stdout=handle,stderr=subprocess.STDOUT)
        require(process.returncode==0,f"Training failed; inspect {log}")
        result=read_json(output/arm/variant/f"seed_{seed}"/"training.json")
        print(f"Finished {arm}/{variant}/{seed}: epoch={result['best_epoch']} seconds={result['seconds']:.1f}",flush=True)
        return result
    results=[]
    with ThreadPoolExecutor(max_workers=config["training"]["workers"]) as executor:
        futures=[executor.submit(execute,job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
    write_csv(output/"training_summary.csv",sorted(results,key=lambda r:(r["arm"],r["variant"],r["seed"])))
    checkpoints=[]
    for arm,variant,seed in jobs:
        path=output/arm/variant/f"seed_{seed}"/"best.pt"
        cp=read_json(path.parent/"training.json")
        require(file_hash(path)==cp["checkpoint_sha256"],"Selected checkpoint changed")
        checkpoints.append({"arm":arm,"variant":variant,"seed":seed,"path":str(path),"sha256":file_hash(path),"epoch":cp["best_epoch"]})
    write_json(output/"frozen_checkpoints.json",{"frozen_at_utc":utcnow(),"checkpoints":checkpoints,"test_evaluated":False})
    write_json(output/"run.json",{"status":"checkpoints_frozen","test_evaluated":False,"jobs":len(jobs),"frozen_at_utc":utcnow()})
    from evaluate_local_matcher import evaluate_suite
    evaluate_suite(output)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/deep_learning/local_matcher_suite.json")
    parser.add_argument("--output-root")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--worker",type=Path)
    parser.add_argument("--arm");parser.add_argument("--variant");parser.add_argument("--seed",type=int)
    args=parser.parse_args()
    if args.worker:
        train_job(args.worker,args.arm,args.variant,args.seed)
    else:
        run_suite(args.config.resolve(),args.output_root,args.dry_run,args.resume)
