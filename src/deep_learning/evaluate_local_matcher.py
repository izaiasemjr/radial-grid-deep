#!/usr/bin/env python3
"""Evaluate a fully frozen matcher suite, historical CNNs and predefined controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from local_data import load_bundle
from local_matcher import VARIANTS
from occlusion_protocol import ARMS, CONDITIONS, require, read_json
from occlusion_analysis import evaluate_subsets, make_paired_rows, summarize, bootstrap_intervals
from protocol import ROOT, output_path, project_path, file_hash
from run_cnn import write_json, write_csv
from train_local_matcher import load_trained, utcnow


def softmax(logits):
    value=logits-logits.max(axis=1,keepdims=True)
    value=np.exp(value)
    return value/value.sum(axis=1,keepdims=True)


@torch.inference_mode()
def infer(model, queries, gallery, batch_size=8, candidate_block=29, collect=False):
    model.eval()
    gallery_encoded=model.encode(gallery) if hasattr(model,"encode") else None
    logits,detail_rows=[],{}
    for start in range(0,len(queries),batch_size):
        query=queries[start:start+batch_size]
        if gallery_encoded is None:
            logits.append(model(query).numpy())
            continue
        q=model.encode(query)
        blocks,details=[],{}
        for ci in range(0,len(gallery),candidate_block):
            result=model.compare_encoded(q,gallery_encoded[ci:ci+candidate_block],return_details=collect)
            block,detail=result if collect else (result,{})
            blocks.append(block.numpy())
            for key,value in detail.items():
                details.setdefault(key,[]).append(value.numpy())
        logits.append(np.concatenate(blocks,axis=1))
        for key,value in details.items():
            detail_rows.setdefault(key,[]).append(np.concatenate(value,axis=1))
    return np.concatenate(logits),{key:np.concatenate(value) for key,value in detail_rows.items()}


def local_distances(queries,gallery):
    rows=[]
    for start in range(0,len(queries),8):
        rows.append(np.abs(queries[start:start+8,None]-gallery[None]).sum(-1)/6.)
    return np.concatenate(rows)


def select_classical(bundle,bank,ks):
    clean=np.sort(local_distances(bundle["validation_l1"],bundle["train_l1"][0]),axis=-1)
    synthetic=np.sort(local_distances(bank["views"].reshape(-1,106,33),bundle["train_l1"][0]),axis=-1)
    targets=np.arange(len(bundle["classes"]))
    rows=[]
    for k in ks:
        a=float((clean[...,:k].mean(-1).argmin(1)==targets).mean())
        b=float((synthetic[...,:k].mean(-1).argmin(1)==np.tile(targets,len(bank["views"]))).mean())
        rows.append({"k":k,"validation_clean_accuracy":a,"validation_synthetic_accuracy":b,"criterion_accuracy":.5*(a+b)})
    selected=max(rows,key=lambda r:(r["criterion_accuracy"],-r["k"]))["k"]
    return selected,rows


def persist_predictions(output,arm,variant,seed,probabilities,test,classes,common,details=None,all_weights=False):
    folder=output/arm/variant/f"seed_{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    y=test["y"];ids=test["sample_ids"];subjects=test["subjects"];conditions=test["conditions"]
    ranked=np.argsort(-probabilities,axis=1,kind="stable")
    rows=[];arrays={}
    for condition in CONDITIONS:
        chosen=np.flatnonzero(conditions==condition)
        arrays[condition]=y[chosen],probabilities[chosen],ids[chosen],subjects[chosen]
    for i in range(len(y)):
        pred=int(ranked[i,0])
        rows.append({"arm":arm,"variant":variant,"seed":seed,"condition":conditions[i],"sample_id":ids[i],"subject":subjects[i],
                     "true_class":int(y[i]),"predicted_class":pred,"predicted_subject":classes[pred],"correct":int(pred==y[i]),
                     "confidence":float(probabilities[i,pred]),"true_class_probability":float(probabilities[i,y[i]]),
                     "true_class_rank":int(np.flatnonzero(ranked[i]==y[i])[0])+1,"in_common_subset":int(subjects[i] in common)})
    write_csv(folder/"predictions.csv",rows)
    np.savez_compressed(folder/"predictions.npz",probabilities=probabilities,targets=y,sample_ids=ids,conditions=conditions)
    metrics,metric_details=evaluate_subsets(arm,seed,arrays,classes,common)
    for row in metrics:
        row["variant"]=variant
    write_csv(folder/"metrics.csv",metrics)
    means=[]
    for (scope,condition),result in metric_details.items():
        if condition=="O_CATEGORY_MEAN":
            means.append({"arm":arm,"variant":variant,"seed":seed,"scope":scope,"condition":condition,**result})
            continue
        values,report,cm=result
        write_csv(folder/f"{scope}_{condition}_classification_report.csv",report)
        np.savetxt(folder/f"{scope}_{condition}_confusion.csv",cm,delimiter=",",fmt="%d")
    if details:
        impostor=probabilities.copy();impostor[np.arange(len(y)),y]=-1
        candidates=np.stack((y,ranked[:,0],impostor.argmax(1)),axis=1)
        weights={key:value[np.arange(len(y))[:,None],candidates] for key,value in details.items()}
        np.savez_compressed(folder/"local_weights.npz",**weights,candidate_indices=candidates,sample_ids=ids,
                            roles=np.array(["true","predicted","best_impostor"]))
        if all_weights:
            np.savez_compressed(folder/"all_candidate_weights.npz",weight=details["weight"],sample_ids=ids)
        diag=[]
        for condition in CONDITIONS:
            selected=np.flatnonzero(conditions==condition)
            for role_index,role in enumerate(("true","predicted","best_impostor")):
                w=weights["weight"][selected,role_index]
                normalized=w/np.maximum(w.sum(-1,keepdims=True),1e-12)
                diag.append({"arm":arm,"variant":variant,"seed":seed,"condition":condition,"candidate_role":role,
                             "mass_mean":float(w.sum(-1).mean()),"n_eff_mean":float((w.sum(-1)**2/np.maximum((w*w).sum(-1),1e-12)).mean()),
                             "normalized_entropy_mean":float(-(normalized*np.log(np.maximum(normalized,1e-12))).sum(-1).mean()),
                             "reliability_mean":float(weights["reliability"][selected,role_index].mean()),
                             "utility_mean":float(weights["utility"][selected,role_index].mean())})
        write_csv(folder/"gate_diagnostics.csv",diag)
    return metrics,rows,means


def corruption_diagnostics(model,bundle,bank,config):
    queries=torch.from_numpy(bank["views"].reshape(-1,106,33))
    _,details=infer(model,queries,torch.from_numpy(bundle["train_l1"][0]),batch_size=8,collect=True)
    if not details:
        return {}
    labels=np.tile(np.arange(len(bundle["classes"])),len(bank["views"]))
    reliability=details["reliability"][np.arange(len(labels)),labels]
    targets=bank["targets"].reshape(-1,106)
    corrupted=targets<1
    positive=(1-reliability)[corrupted].reshape(-1)
    negative=(1-reliability)[~corrupted].reshape(-1)
    # Mann–Whitney AUROC with tie-aware search, without an extra library.
    ordered=np.sort(negative)
    auc=float((np.searchsorted(ordered,positive,side="left")+.5*(np.searchsorted(ordered,positive,side="right")-np.searchsorted(ordered,positive,side="left"))).sum()/(len(positive)*len(negative)))
    return {"synthetic_corruption_auroc_true_candidate":auc,"reliability_intact_mean":float(reliability[~corrupted].mean()),
            "reliability_corrupted_mean":float(reliability[corrupted].mean()),"soft_target_mae":float(np.abs(reliability-targets).mean()),
            "scope":"fixed synthetic neutral validation; not physical occlusion segmentation"}


def evaluate_suite(suite):
    config=read_json(suite/"config.json")
    frozen=read_json(suite/"frozen_checkpoints.json")
    require(len(frozen["checkpoints"])==len(config["arms"])*len(config["variants"])*len(config["seeds"]),"Freeze every job before test")
    torch.set_num_threads(config["training"]["threads"])
    torch.use_deterministic_algorithms(True)
    classes=list(read_json(suite/"classes.json"));common=read_json(suite/"common_subjects.json")
    output=suite/"evaluation"
    require(not (output/"summary.json").exists(),"Evaluation already exists; rebuild reports without recalculating predictions")
    output.mkdir(exist_ok=True)
    provenance=read_json(suite/"provenance.json")
    for arm,hashes in provenance["input"]["derived_hashes"].items():
        for name,digest in hashes.items():
            require(file_hash(suite/"inputs"/arm/name)==digest,f"Suite input changed: {arm}/{name}")
    for entry in frozen["checkpoints"]:
        require(file_hash(Path(entry["path"]))==entry["sha256"],"Frozen checkpoint changed")
    source=project_path(config["source_evaluation"])
    references={}
    for arm in config["arms"]:
        for seed in config["seeds"]:
            path=source/arm/f"seed_{seed}"/"predictions.npz"
            references[str(path)]=file_hash(path)
    write_json(output/"provenance.json",{"frozen_before_test_at_utc":utcnow(),"checkpoint_manifest_sha256":file_hash(suite/"frozen_checkpoints.json"),
                                        "reference_sha256":references,"source_sha256":{p.name:file_hash(p) for p in (Path(__file__),ROOT/"src/deep_learning/occlusion_analysis.py")},
                                        "definitions":"Predefined models, metrics and interventions; no architecture/seed selection from real tests"})
    write_json(suite/"run.json",{"status":"evaluating","test_evaluated":False,"jobs":len(frozen["checkpoints"]),"checkpoints_frozen_at_utc":frozen["frozen_at_utc"]})
    all_metrics,all_predictions,all_means,timings=[],[],[],[]
    for arm in config["arms"]:
        bundle=load_bundle(suite/"inputs"/arm/"training.npz")
        bank=load_bundle(suite/"inputs"/arm/"validation_corruptions.npz")
        test=load_bundle(suite/"inputs"/arm/"test.npz")
        k,selection=select_classical(bundle,bank,config["classical"]["k_values"])
        write_json(output/f"{arm}_classical_selection.json",{"selected_k":k,"selection":"maximum 0.5 clean + 0.5 synthetic validation accuracy; smaller k on ties","candidates":selection,"features":"L1 normalized FPFH, indexed correspondences"})
        classic=np.sort(local_distances(test["l1"],bundle["train_l1"][0]),axis=-1)
        for seed in config["seeds"]:
            previous=load_bundle(source/arm/f"seed_{seed}"/"predictions.npz")
            indexed={str(sample_id):p for c in CONDITIONS for sample_id,p in zip(previous[f"{c}_sample_ids"],previous[f"{c}_probabilities"])}
            p=np.stack([indexed[str(i)] for i in test["sample_ids"]])
            for name,probability in (("cnn_historical",p),("classical_all",softmax(-classic.mean(-1)/config["model"]["temperature"])),
                                     ("classical_selected_k",softmax(-classic[...,:k].mean(-1)/config["model"]["temperature"]))):
                m,r,c=persist_predictions(output,arm,name,seed,probability,test,classes,common)
                all_metrics.extend(m);all_predictions.extend(r);all_means.extend(c)
        for variant in config["variants"]:
            for seed in config["seeds"]:
                path=suite/arm/variant/f"seed_{seed}"/"best.pt"
                model,cp=load_trained(path)
                require(cp["classes"]==classes and cp["arm"]==arm and cp["variant"]==variant and cp["seed"]==seed,"Incompatible checkpoint")
                require(cp["training_sha256"]==file_hash(suite/"inputs"/arm/"training.npz") and cp["validation_bank_sha256"]==file_hash(suite/"inputs"/arm/"validation_corruptions.npz"),"Checkpoint/input fingerprints differ")
                require(np.array_equal(cp["gallery_l1"].numpy(),bundle["train_l1"][0]),"Gallery changed")
                started=time.perf_counter()
                logits,details=infer(model,torch.from_numpy(test["l1"]),cp["gallery_l1"],config["evaluation"]["batch_size"],config["evaluation"]["candidate_block_size"],True)
                elapsed=time.perf_counter()-started
                timings.append({"arm":arm,"variant":variant,"seed":seed,"test_faces":len(logits),"seconds":elapsed,"milliseconds_per_probe":elapsed*1000/len(logits),"parameters":sum(p.numel() for p in model.parameters())})
                m,r,c=persist_predictions(output,arm,variant,seed,softmax(logits),test,classes,common,details,seed==config["evaluation"]["representative_seed"])
                all_metrics.extend(m);all_predictions.extend(r);all_means.extend(c)
                if seed==config["evaluation"]["representative_seed"] and details:
                    write_json(output/arm/variant/f"seed_{seed}"/"validation_gate_diagnostics.json",corruption_diagnostics(model,bundle,bank,config))
                if details and variant in ("utility_n0","reliability_n1"):
                    for intervention in ("uniform","permuted"):
                        weights=np.ones_like(details["weight"]) if intervention=="uniform" else details["weight"][...,::-1]
                        d=details["distance"]
                        cost=(weights*d+(1-weights)*config["model"]["rejection_cost"]).mean(-1)
                        m,r,c=persist_predictions(output,arm,variant+"_"+intervention,seed,softmax(-cost/config["model"]["temperature"]),test,classes,common)
                        all_metrics.extend(m);all_predictions.extend(r);all_means.extend(c)
                if variant=="mean_n1":
                    cost=np.minimum(details["distance"],config["model"]["rejection_cost"]).mean(-1)
                    m,r,c=persist_predictions(output,arm,"mean_n1_clipped",seed,softmax(-cost/config["model"]["temperature"]),test,classes,common)
                    all_metrics.extend(m);all_predictions.extend(r);all_means.extend(c)
                print(f"Tested frozen {arm}/{variant}/{seed}",flush=True)
    write_csv(output/"metrics_by_seed.csv",all_metrics)
    write_csv(output/"predictions.csv",all_predictions)
    write_csv(output/"category_means_by_seed.csv",all_means)
    write_csv(output/"inference_timings.csv",timings)
    metric_summary=summarize(all_metrics,("arm","variant","scope","condition"),("accuracy","macro_f1_supported","macro_f1_all_classes","top5_accuracy","cross_entropy"))
    mean_summary=summarize(all_means,("arm","variant","scope","condition"),("accuracy",))
    write_csv(output/"summary_metrics.csv",metric_summary)
    write_csv(output/"category_mean_summary.csv",mean_summary)
    registration=[]
    variants=list(dict.fromkeys(r["variant"] for r in all_predictions))
    for variant in variants:
        rows,correct=make_paired_rows([r for r in all_predictions if r["variant"]==variant],config["seeds"],classes,common)
        registration.extend({**r,"variant":variant} for r in rows)
    write_csv(output/"registration_paired_by_seed.csv",registration)
    comparisons=[]
    pairs=[(v,baseline) for v in config["variants"] for baseline in ("cnn_historical","cnn_n1") if v!=baseline]
    pairs.extend([("reliability_n1","utility_n1"),("utility_n1","utility_n0"),("utility_n0","mean_n0"),("utility_n1","mean_n1"),("reliability_n1","classical_selected_k"),("reliability_n1","mean_n1_clipped")])
    for arm in config["arms"]:
        for left,right in pairs:
            rows=[]
            for r in all_predictions:
                if r["arm"]==arm and r["variant"] in (left,right):
                    rows.append({**r,"arm":"registered" if r["variant"]==left else "unregistered"})
            _,correct=make_paired_rows(rows,config["seeds"],classes,common)
            for interval in bootstrap_intervals(correct,config["bootstrap"]):
                if interval["arm_or_comparison"]=="registered_minus_unregistered":
                    comparisons.append({"arm":arm,"model":left,"baseline":right,"condition":interval["condition"],
                                        "difference_pp":interval["estimate"],"lower_pp":interval["lower"],"upper_pp":interval["upper"],
                                        "resamples":interval["resamples"],"scope":"all_available"})
    write_csv(output/"model_comparison_bootstrap.csv",comparisons)
    write_json(output/"summary.json",{"metrics":metric_summary,"category_means":mean_summary,"comparisons":comparisons,"variants":variants,
                                      "interpretation":"Development on previously observed real occlusions; no tuning after these suite tests. Historical and classical baselines are labelled. Seeds share test faces."})
    for entry in frozen["checkpoints"]:
        require(file_hash(Path(entry["path"]))==entry["sha256"],"Checkpoint changed during evaluation")
    for path,digest in references.items():
        require(file_hash(Path(path))==digest,"Historical reference changed")
    from local_report import generate_report
    generate_report(suite)
    write_json(suite/"run.json",{"status":"complete","test_evaluated":True,"jobs":len(frozen["checkpoints"]),"checkpoints_frozen_at_utc":frozen["frozen_at_utc"],"completed_at_utc":utcnow(),"checkpoints_unchanged":True})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",required=True)
    args=parser.parse_args()
    evaluate_suite(output_path(args.output_root))
