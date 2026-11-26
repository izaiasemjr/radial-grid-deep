"""Audit enrollment/test populations disjoint from neural training identities."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path

import numpy as np

from occlusion_protocol import SAMPLE, OCCLUSIONS, channels_from_raw, read_fpfh, read_json, require
from protocol import ROOT, project_path, file_hash
from run_cnn import write_csv,write_json


def audit_population(descriptors,trained,config):
    files=sorted(descriptors.rglob("*.pcd"))
    metadata=[];seen=set()
    for path in files:
        match=SAMPLE.fullmatch(path.name)
        require(match is not None,f"Unexpected descriptor name: {path}")
        sid=path.stem.removesuffix("-desc")
        require(sid not in seen and path.parent.name==match["subject"],"Duplicate ID or wrong subject directory")
        seen.add(sid)
        metadata.append((path,match["subject"],match["condition"],int(match["number"]),sid))
    classes=sorted({s for _,s,_,_,_ in metadata}-set(trained))
    require(len(classes)==config["expected_subjects"],f"Expected 47 new identities; found {len(classes)}")
    require(not set(classes)&set(trained),"Enrollment identities overlap neural training")
    labels={subject:i for i,subject in enumerate(classes)}
    records,raw,hashes=[],[],{}
    for path,subject,condition,number,sid in metadata:
        if subject not in labels:
            continue
        digest=file_hash(path)
        values=read_fpfh(path)
        require(file_hash(path)==digest,"Source descriptor changed during reading")
        role="gallery" if condition=="N_N" and number==0 else "probe" if condition in OCCLUSIONS else "unused_neutral"
        records.append({"index":len(records),"sample_id":sid,"subject":subject,"class_index":labels[subject],
                        "condition":condition,"sample_number":number,"role":role,"source":str(path),"source_sha256":digest})
        raw.append(values);hashes[str(path)]=digest
    require(dict(Counter(r["condition"] for r in records))==config["expected_inventory"],"Unexpected unseen descriptor inventory")
    gallery=[r for r in records if r["role"]=="gallery"]
    probes=[r for r in records if r["role"]=="probe"]
    require([r["subject"] for r in gallery]==classes,"Each identity needs exactly one N_N_0 enrollment")
    require(dict(Counter(r["condition"] for r in probes))==config["expected_probes"],"Unexpected probe counts")
    require(not {r["sample_id"] for r in gallery}&{r["sample_id"] for r in probes},"Gallery/probe acquisition overlap")
    raw=np.stack(raw)
    l1=channels_from_raw(raw).transpose(0,2,1,3).reshape(-1,106,33).copy()
    tensor_hashes={}
    for row,values in zip(records,l1):
        digest=hashlib.sha256(values.tobytes()).hexdigest()
        require(digest not in tensor_hashes,f"Duplicated descriptor tensor: {tensor_hashes.get(digest)} / {row['sample_id']}")
        tensor_hashes[digest]=row["sample_id"];row["tensor_sha256"]=digest
    present=[{r["subject"] for r in probes if r["condition"]==c} for c in OCCLUSIONS]
    common=sorted(set.intersection(*present))
    require(len(common)==config["expected_common_subjects"],"Unexpected complete-category population")
    context_path=descriptors.parents[2]/"pipeline/resolved-context.json"
    hashes[str(context_path)]=file_hash(context_path)
    return {"classes":classes,"common":common,"records":records,"raw":raw,"l1":l1,"gallery":gallery,"probes":probes,
            "hashes":hashes,"context":read_json(context_path)}


def prepare(config):
    suite=project_path(config["source_suite"])
    require(read_json(suite/"run.json")["status"]=="complete","Source training suite is incomplete")
    trained=list(read_json(suite/"classes.json"))
    require(len(trained)==58,"Expected 58 original training identities")
    old_provenance=read_json(suite/"provenance.json")
    model_source="src/deep_learning/local_matcher.py"
    require(file_hash(ROOT/model_source)==old_provenance["source_sha256"][model_source],"Local architecture changed since training")
    frozen=read_json(suite/"frozen_checkpoints.json")
    lookup={(r["arm"],r["variant"],r["seed"]):r for r in frozen["checkpoints"]}
    populations={arm:audit_population(project_path(path),trained,config) for arm,path in config["arms"].items()}
    a,b=populations.values()
    require(a["classes"]==b["classes"] and a["common"]==b["common"],"Different enrolled subjects between arms")
    keys=("sample_id","subject","class_index","condition","sample_number","role")
    require([tuple(r[k] for k in keys) for r in a["records"]]==[tuple(r[k] for k in keys) for r in b["records"]],"Unpaired acquisitions between arms")
    for key in ("preprocessing","crop","keypoints","feature_extraction"):
        require(a["context"]["resolved"]["experiment"][key]==b["context"]["resolved"]["experiment"][key],f"Different upstream {key}")
    require(b["context"]["resolved"]["experiment"]["registration"]["mode"]=="none","Unregistered source must bypass registration")
    checkpoints=[];hashes={}
    for arm in config["arms"]:
        for variant in config["variants"]:
            for seed in config["seeds"]:
                entry=lookup[arm,variant,seed]
                path=Path(entry["path"])
                require(file_hash(path)==entry["sha256"],f"Original checkpoint changed: {path}")
                checkpoints.append(dict(entry));hashes[str(path)]=entry["sha256"]
        selection=suite/"evaluation"/f"{arm}_classical_selection.json"
        hashes[str(selection)]=file_hash(selection)
        populations[arm]["classical_k"]=read_json(selection)["selected_k"]
        training=suite/"inputs"/arm/"training.npz"
        require(file_hash(training)==old_provenance["input"]["derived_hashes"][arm]["training.npz"],"Original training bundle changed")
        hashes[str(training)]=file_hash(training)
        populations[arm]["training_path"]=training
    for path in (suite/"classes.json",suite/"provenance.json",suite/"frozen_checkpoints.json",suite/"config.json"):
        hashes[str(path)]=file_hash(path)
    for population in populations.values():
        hashes.update(population["hashes"])
    return populations,checkpoints,hashes,trained


def export_population(folder,arm,population):
    folder.mkdir(parents=True)
    records=population["records"]
    write_csv(folder/"manifest.csv",records)
    write_csv(folder/"gallery_manifest.csv",population["gallery"])
    write_csv(folder/"probe_manifest.csv",population["probes"])
    write_csv(folder/"unused_neutrals.csv",[r for r in records if r["role"]=="unused_neutral"])
    coverage=Counter((r["subject"],r["condition"]) for r in population["probes"])
    write_csv(folder/"coverage.csv",[{"subject":s,"condition":c,"acquisitions":coverage[s,c]} for s in population["classes"] for c in OCCLUSIONS])
    write_json(folder/"source-context.json",population["context"])
    np.savez_compressed(folder/"dataset.npz",X_raw=population["raw"],l1=population["l1"],
                        sample_ids=np.array([r["sample_id"] for r in records]),conditions=np.array([r["condition"] for r in records]),
                        subjects=np.array([r["subject"] for r in records]),roles=np.array([r["role"] for r in records]))
    gallery_indices=[r["index"] for r in population["gallery"]]
    np.savez_compressed(folder/"gallery.npz",l1=population["l1"][gallery_indices],classes=np.array(population["classes"]),
                        sample_ids=np.array([r["sample_id"] for r in population["gallery"]]),arm=np.array(arm))


def subject_bootstrap(correct,subjects,conditions,classes,settings,weights=None):
    """Cluster ALL acquisitions of a subject, including the two bs003 hair scans.

    correct: seed x probe. Fixed seeds are averaged; no fake neutral controls.
    """
    correct=np.asarray(correct,dtype=float)
    require(correct.ndim==2 and correct.shape[1]==len(subjects),"Misaligned correctness")
    counts=np.zeros((len(classes),len(OCCLUSIONS)))
    sums=np.zeros_like(counts)
    mean=correct.mean(axis=0)
    for ui,subject in enumerate(classes):
        for ci,condition in enumerate(OCCLUSIONS):
            selected=(subjects==subject)&(conditions==condition)
            counts[ui,ci]=selected.sum();sums[ui,ci]=mean[selected].sum()
    require((counts.sum(0)>0).all(),"Empty condition in bootstrap")
    if weights is None:
        rng=np.random.default_rng(settings["seed"])
        weights=rng.multinomial(len(classes),np.full(len(classes),1/len(classes)),size=settings["resamples"])
    denominator=weights@counts
    require((denominator>0).all(),"Bootstrap draw missing a whole category")
    draws={c:100*(weights@sums[:,i])/denominator[:,i] for i,c in enumerate(OCCLUSIONS)}
    estimates={c:100*sums[:,i].sum()/counts[:,i].sum() for i,c in enumerate(OCCLUSIONS)}
    draws["O_ALL"]=100*(weights@sums.sum(1))/(weights@counts.sum(1))
    estimates["O_ALL"]=100*sums.sum()/counts.sum()
    draws["O_CATEGORY_MEAN"]=np.mean([draws[c] for c in OCCLUSIONS],axis=0)
    estimates["O_CATEGORY_MEAN"]=float(np.mean([estimates[c] for c in OCCLUSIONS]))
    return estimates,draws,weights
