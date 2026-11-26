#!/usr/bin/env python3
"""Enroll 47 identities disjoint from weight training; evaluate frozen local models."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import platform

import numpy as np
import torch

from evaluate_local_matcher import infer,softmax,local_distances
from local_data import load_bundle
from occlusion_analysis import summarize
from occlusion_protocol import OCCLUSIONS,condition_metrics,require,read_json
from protocol import ROOT,output_path,project_path,file_hash
from run_cnn import write_csv,write_json
from train_local_matcher import load_trained,utcnow
from unseen_gallery_protocol import prepare,export_population,subject_bootstrap


def state_hash(model):
    digest=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        digest.update(key.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def score_subsets(probabilities,population):
    records=population["probes"]
    y=np.array([r["class_index"] for r in records])
    subjects=np.array([r["subject"] for r in records])
    conditions=np.array([r["condition"] for r in records])
    metrics,details,category_means=[],{},[]
    for scope in ("all_available","common_subjects"):
        selected_subjects=np.ones(len(y),bool) if scope=="all_available" else np.isin(subjects,population["common"])
        per_category=[]
        for condition in (*OCCLUSIONS,"O_ALL"):
            selected=selected_subjects & (conditions==condition) if condition!="O_ALL" else selected_subjects
            values,report,cm=condition_metrics(y[selected],probabilities[selected],population["classes"])
            metrics.append({"scope":scope,"condition":condition,**{k:v for k,v in values.items() if isinstance(v,(float,int))}})
            details[scope,condition]=(values,report,cm)
            if condition!="O_ALL":
                per_category.append(values)
        category_means.append({"scope":scope,"condition":"O_CATEGORY_MEAN","accuracy":float(np.mean([v["accuracy"] for v in per_category])),
                               "subject_balanced_accuracy":float(np.mean([v["balanced_accuracy"] for v in per_category]))})
    return metrics,details,category_means


def save_result(output,arm,variant,seed,probabilities,population,details=None):
    folder=output/arm/variant/f"seed_{seed}";folder.mkdir(parents=True)
    records=population["probes"];classes=population["classes"]
    y=np.array([r["class_index"] for r in records]);ids=np.array([r["sample_id"] for r in records])
    ranked=np.argsort(-probabilities,axis=1,kind="stable")
    predictions=[]
    for i,row in enumerate(records):
        pred=int(ranked[i,0])
        predictions.append({"arm":arm,"variant":variant,"seed":seed,"sample_id":row["sample_id"],"subject":row["subject"],
                            "condition":row["condition"],"sample_number":row["sample_number"],"true_class":int(y[i]),
                            "predicted_class":pred,"predicted_subject":classes[pred],"correct":int(pred==y[i]),
                            "confidence":float(probabilities[i,pred]),"true_class_probability":float(probabilities[i,y[i]]),
                            "true_class_rank":int(np.flatnonzero(ranked[i]==y[i])[0])+1,"in_common_subset":int(row["subject"] in population["common"])})
    write_csv(folder/"predictions.csv",predictions)
    np.savez_compressed(folder/"predictions.npz",probabilities=probabilities,targets=y,sample_ids=ids)
    metrics,metric_details,means=score_subsets(probabilities,population)
    rows=[{"arm":arm,"variant":variant,"seed":seed,**r} for r in metrics]
    write_csv(folder/"metrics.csv",rows)
    for (scope,condition),(values,report,cm) in metric_details.items():
        write_csv(folder/f"{scope}_{condition}_classification_report.csv",report)
        np.savetxt(folder/f"{scope}_{condition}_confusion.csv",cm,delimiter=",",fmt="%d")
    if details:
        impostor=probabilities.copy();impostor[np.arange(len(y)),y]=-1
        candidates=np.stack((y,ranked[:,0],impostor.argmax(1)),axis=1)
        np.savez_compressed(folder/"local_weights.npz",**{k:v[np.arange(len(y))[:,None],candidates] for k,v in details.items()},
                            candidate_indices=candidates,sample_ids=ids,roles=np.array(["true","predicted","best_impostor"]))
    return rows,predictions,[{"arm":arm,"variant":variant,"seed":seed,**r} for r in means]


def summarize_bootstrap(predictions,populations,config):
    indexed={(r["arm"],r["variant"],r["seed"],r["sample_id"]):r for r in predictions}
    require(len(indexed)==len(predictions),"Duplicate predictions")
    variants=list(dict.fromkeys(r["variant"] for r in predictions))
    draws,estimates,intervals={},{},[]
    weights=None
    for arm,pop in populations.items():
        subjects=np.array([r["subject"] for r in pop["probes"]]);conditions=np.array([r["condition"] for r in pop["probes"]])
        for variant in variants:
            correct=np.array([[indexed[arm,variant,seed,r["sample_id"]]["correct"] for r in pop["probes"]] for seed in config["seeds"]])
            estimates[arm,variant],draws[arm,variant],weights=subject_bootstrap(correct,subjects,conditions,pop["classes"],config["bootstrap"],weights)
    alpha=(1-config["bootstrap"]["confidence"])/2
    def append(arm,model,baseline,condition,estimate,values):
        low,high=np.quantile(values,[alpha,1-alpha])
        intervals.append({"arm":arm,"model":model,"baseline":baseline,"condition":condition,"estimate_pct_or_pp":estimate,
                          "lower":float(low),"upper":float(high),"resamples":config["bootstrap"]["resamples"],
                          "unit":"percent" if baseline=="none" else "percentage_points","subject_clusters":len(populations["registered"]["classes"]),
                          "method":"paired subject-cluster percentile; all acquisitions and fixed seeds kept together"})
    pairs=[("reliability_n1",v) for v in ("utility_n0","utility_n1","mean_n1","mean_n1_clipped","classical_selected_k")]
    pairs.extend([("utility_n0","mean_n0"),("utility_n1","utility_n0")])
    for arm in populations:
        for variant in variants:
            for condition,values in draws[arm,variant].items():
                append(arm,variant,"none",condition,estimates[arm,variant][condition],values)
        for model,baseline in pairs:
            for condition in draws[arm,model]:
                append(arm,model,baseline,condition,estimates[arm,model][condition]-estimates[arm,baseline][condition],draws[arm,model][condition]-draws[arm,baseline][condition])
    for variant in variants:
        for condition in draws["registered",variant]:
            append("registered_minus_unregistered",variant,"same_model_without_registration",condition,
                   estimates["registered",variant][condition]-estimates["unregistered",variant][condition],
                   draws["registered",variant][condition]-draws["unregistered",variant][condition])
    return intervals


def run(config_path,override=None,dry_run=False):
    config=read_json(config_path)
    require(config["variants"]==["mean_n0","mean_n1","utility_n0","utility_n1","reliability_n1"],"Freeze the predefined local comparators")
    require(config["seeds"]==[17,29,43,71,101],"Preserve original seeds")
    output=output_path(override or config["output_root"])
    source=project_path(config["source_suite"])
    require(output!=ROOT/"data" and not source.is_relative_to(output) and not output.is_relative_to(source),"Separate original/new experiment directories required")
    require(dry_run or not output.exists(),"Output exists; choose a new --output-root")
    torch.set_num_threads(config["threads"]);torch.use_deterministic_algorithms(True)
    populations,entries,hashes,trained=prepare(config)
    source_config=read_json(source/"config.json")
    # Validate every old model/normalization before any new-gallery inference.
    for entry in entries:
        model,cp=load_trained(Path(entry["path"]))
        original=load_bundle(populations[entry["arm"]]["training_path"])
        require(hasattr(model,"encode"),"A fixed CNN classifier cannot enroll new output identities")
        require(cp["classes"]==trained and cp["variant"]==entry["variant"] and cp["seed"]==entry["seed"] and cp["arm"]==entry["arm"],"Incompatible original checkpoint")
        require(np.array_equal(cp["mean"].numpy(),original["mean"]) and np.array_equal(cp["std"].numpy(),original["std"]),"Original normalization changed")
        require(cp["settings"]==source_config["model"] and cp["epoch"]==entry["epoch"],"Original settings/selection changed")
    plan={"enrolled_subjects":len(populations["registered"]["classes"]),"gallery_per_arm":47,"probes_per_arm":169,
          "counts":config["expected_probes"],"common_subjects":len(populations["registered"]["common"]),
          "checkpoints_reused":len(entries),"training":False,"normalization_refitted":False,"output":str(output)}
    print(__import__('json').dumps(plan,indent=2),flush=True)
    if dry_run:
        return output
    output.mkdir(parents=True)
    write_json(output/"config.json",config);write_json(output/"training_subjects.json",trained)
    classes=populations["registered"]["classes"]
    write_json(output/"classes.json",{s:i for i,s in enumerate(classes)})
    write_json(output/"common_subjects.json",populations["registered"]["common"])
    for arm,population in populations.items():
        export_population(output/"inputs"/arm,arm,population)
    protocol=project_path(config["protocol_document"])
    (output/"protocol_before_inference.md").write_bytes(protocol.read_bytes())
    frozen={"frozen_at_utc":utcnow(),"plan":plan,"checkpoints":entries,"input_sha256":hashes,
            "source_sha256":{p.name:file_hash(p) for p in [Path(__file__),ROOT/"src/deep_learning/unseen_gallery_protocol.py",ROOT/"src/deep_learning/local_matcher.py",ROOT/"src/deep_learning/evaluate_local_matcher.py"]},
            "protocol_sha256":file_hash(protocol),"config_sha256":file_hash(config_path),
            "environment":{"torch":torch.__version__,"numpy":np.__version__,"python":platform.python_version(),"threads":config["threads"]},
            "scope":config["scope"],"classical_k":{arm:pop["classical_k"] for arm,pop in populations.items()}}
    write_json(output/"provenance.json",frozen)
    write_json(output/"run.json",{"status":"frozen_before_inference","test_evaluated":False,"trained":False})
    all_metrics,predictions,means,immutability=[],[],[],[]
    for arm,pop in populations.items():
        probe_indices=[r["index"] for r in pop["probes"]];gallery_indices=[r["index"] for r in pop["gallery"]]
        query=torch.from_numpy(pop["l1"][probe_indices]);gallery=torch.from_numpy(pop["l1"][gallery_indices])
        classical=np.sort(local_distances(query.numpy(),gallery.numpy()),axis=-1)
        for seed in config["seeds"]:
            for variant,k in (("classical_all",106),("classical_selected_k",pop["classical_k"])):
                probabilities=softmax(-classical[...,:k].mean(-1)/source_config["model"]["temperature"])
                m,p,c=save_result(output,arm,variant,seed,probabilities,pop)
                all_metrics.extend(m);predictions.extend(p);means.extend(c)
        for entry in [e for e in entries if e["arm"]==arm]:
            variant,seed=entry["variant"],entry["seed"]
            model,cp=load_trained(Path(entry["path"]))
            model.requires_grad_(False);model.eval()
            before=state_hash(model)
            logits,details=infer(model,query,gallery,config["batch_size"],config["candidate_block_size"],collect=True)
            m,p,c=save_result(output,arm,variant,seed,softmax(logits),pop,details)
            all_metrics.extend(m);predictions.extend(p);means.extend(c)
            with torch.inference_mode():
                embeddings=model.encode(gallery).numpy()
            folder=output/arm/variant/f"seed_{seed}"
            np.savez_compressed(folder/"enrolled_embeddings.npz",embeddings=embeddings,classes=np.array(classes),sample_ids=np.array([r["sample_id"] for r in pop["gallery"]]))
            after=state_hash(model)
            require(before==after,"Model weights or buffers changed while enrolling/evaluating")
            immutability.append({"arm":arm,"variant":variant,"seed":seed,"original_checkpoint_sha256":entry["sha256"],
                                 "state_before":before,"state_after":after,"unchanged":True,
                                 "normalization_mean_sha256":hashlib.sha256(cp["mean"].numpy().tobytes()).hexdigest(),
                                 "normalization_std_sha256":hashlib.sha256(cp["std"].numpy().tobytes()).hexdigest()})
            if variant=="mean_n1":
                cost=np.minimum(details["distance"],cp["settings"]["rejection_cost"]).mean(-1)
                m,p,c=save_result(output,arm,"mean_n1_clipped",seed,softmax(-cost/cp["settings"]["temperature"]),pop)
                all_metrics.extend(m);predictions.extend(p);means.extend(c)
            print(f"Evaluated frozen {arm}/{variant}/{seed} with 47 NEW gallery subjects",flush=True)
    write_csv(output/"metrics_by_seed.csv",all_metrics);write_csv(output/"predictions.csv",predictions)
    write_csv(output/"category_means_by_seed.csv",means);write_json(output/"model_immutability.json",immutability)
    summary=summarize(all_metrics,("arm","variant","scope","condition"),("accuracy","balanced_accuracy","macro_f1_supported","macro_f1_all_classes","top5_accuracy","cross_entropy"))
    category_summary=summarize(means,("arm","variant","scope","condition"),("accuracy","subject_balanced_accuracy"))
    intervals=summarize_bootstrap(predictions,populations,config)
    write_csv(output/"summary_metrics.csv",summary);write_csv(output/"category_mean_summary.csv",category_summary)
    write_csv(output/"bootstrap_intervals.csv",intervals)
    write_json(output/"summary.json",{"plan":plan,"metrics":summary,"category_means":category_summary,"bootstrap_intervals":intervals,
                                     "interpretation":"47 identities absent from weight training but enrolled with a neutral. Closed-gallery identification, not unknown-person rejection. Registered preprocessing saw all enrollment identities through the historical global mask."})
    for path,digest in hashes.items():
        require(file_hash(Path(path))==digest,f"Original checkpoint/source changed: {path}")
    from unseen_gallery_report import generate_report
    generate_report(output)
    write_json(output/"run.json",{"status":"complete","trained":False,"test_evaluated":True,"checkpoints_reused":len(entries),
                                 "frozen_at_utc":frozen["frozen_at_utc"],"completed_at_utc":utcnow(),"original_inputs_and_checkpoints_unchanged":True})
    print(f"Complete: {output}",flush=True)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/deep_learning/unseen_gallery47.json")
    parser.add_argument("--output-root");parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    run(args.config.resolve(),args.output_root,args.dry_run)
