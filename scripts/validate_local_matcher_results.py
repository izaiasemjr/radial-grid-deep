#!/usr/bin/env python3
"""Independently audit persisted matcher results, splits and augmentation traces."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src/deep_learning"))
from protocol import file_hash


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validate(suite):
    config=read_json(suite/"config.json")
    provenance=read_json(suite/"provenance.json")
    frozen=read_json(suite/"frozen_checkpoints.json")
    evaluation=suite/"evaluation"
    result={"checkpoints":len(frozen["checkpoints"]),"test_metric_rows":0,"prediction_rows":0,"traces_verified":0}
    for path,digest in provenance["input"]["source_hashes"].items():
        assert file_hash(Path(path))==digest,path
    for path,digest in provenance["source_sha256"].items():
        assert file_hash(suite/"source_snapshot"/path)==digest,path
    for entry in frozen["checkpoints"]:
        path=Path(entry["path"])
        assert file_hash(path)==entry["sha256"],path
        training=read_json(path.parent/"training.json")
        history=read_csv(path.parent/"history.csv")
        best,best_epoch=float("inf"),0
        for row in history:
            value=float(row["validation_criterion"])
            if value<best-config["training"]["min_delta"]:
                best,best_epoch=value,int(row["epoch"])
        assert best_epoch==training["best_epoch"]==entry["epoch"]
        assert np.isclose(best,training["best_validation_criterion"],rtol=1e-12,atol=1e-12)
        assert training["test_evaluated"] is False
        assert len(history)==training["epochs_run"]<=config["training"]["epochs"]
        assert path.stat().st_mtime <= datetime.fromisoformat(frozen["frozen_at_utc"]).timestamp()
    for arm in config["arms"]:
        for name,digest in provenance["input"]["derived_hashes"][arm].items():
            assert file_hash(suite/"inputs"/arm/name)==digest
        with np.load(suite/"inputs"/arm/"training.npz",allow_pickle=False) as bundle:
            donor_labels=np.tile(np.arange(len(bundle["classes"])),2)
            train_ids=bundle["train_ids"]
            assert train_ids.shape==(2,58)
            assert all(s.endswith("_N_N_0") for s in train_ids[0])
            assert all(s.endswith("_N_N_1") for s in train_ids[1])
            assert not set(train_ids.reshape(-1)) & set(bundle["validation_ids"])
            blocks=bundle["train_l1"].reshape(-1,106,3,11).astype(np.float64)
            assert np.array_equal(np.repeat(blocks.mean(axis=(0,1,3)).astype(np.float32),11),bundle["mean"])
        for seed in config["seeds"]:
            traces=[]
            for variant in ("cnn_n1","mean_n1","utility_n1","reliability_n1"):
                path=suite/arm/variant/f"seed_{seed}"/"augmentation_trace.npz"
                with np.load(path,allow_pickle=False) as archive:
                    trace={key:archive[key] for key in archive.files}
                changed=trace["donor_index"]>=0
                assert (donor_labels[trace["donor_index"][changed]]!=trace["class_index"][changed]).all()
                assert np.isin(trace["direction"],[0,1]).all()
                assert np.isfinite(trace["eta"]).all()
                assert ((trace["eta"][changed]>=.6)&(trace["eta"][changed]<=1)).all()
                assert (trace["eta"][~changed]==0).all()
                for direction in (0,1):
                    queries=train_ids[direction,trace["class_index"]]
                    templates=train_ids[1-direction,trace["class_index"]]
                    assert (queries!=templates).all()
                traces.append(trace)
                result["traces_verified"]+=1
            length=min(len(t["epoch"]) for t in traces)
            for trace in traces[1:]:
                for key in traces[0]:
                    assert np.array_equal(trace[key][:length],traces[0][key][:length]),(arm,seed,key)
    rows=read_csv(evaluation/"predictions.csv")
    assert len({(r["arm"],r["variant"],r["seed"],r["sample_id"]) for r in rows})==len(rows)
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["arm"],row["variant"],row["seed"]].append(row)
        assert int(row["correct"])==int(row["subject"]==row["predicted_subject"])
    assert all(len(group)==270 for group in grouped.values())
    metrics=read_csv(evaluation/"metrics_by_seed.csv")
    summarized=defaultdict(list)
    for metric in metrics:
        predictions=grouped[metric["arm"],metric["variant"],metric["seed"]]
        chosen=[r for r in predictions if (r["condition"]!="N_N" if metric["condition"]=="O_ALL" else r["condition"]==metric["condition"])
                and (metric["scope"]=="all_available" or r["in_common_subset"]=="1")]
        n=len(chosen);correct=sum(int(r["correct"]) for r in chosen)
        assert (n,correct)==(int(metric["samples"]),int(metric["correct"]))
        assert np.isclose(correct/n,float(metric["accuracy"]),rtol=0,atol=1e-14)
        cm=np.zeros((58,58),dtype=int)
        for row in chosen:
            cm[int(row["true_class"]),int(row["predicted_class"])]+=1
        denominator=cm.sum(0)+cm.sum(1)
        f1=np.divide(2*np.diag(cm),denominator,out=np.zeros(58),where=denominator>0)
        assert np.isclose(f1[cm.sum(1)>0].mean(),float(metric["macro_f1_supported"]),rtol=0,atol=1e-14)
        assert np.isclose(f1.mean(),float(metric["macro_f1_all_classes"]),rtol=0,atol=1e-14)
        folder=evaluation/metric["arm"]/metric["variant"]/("seed_"+metric["seed"])
        stored=np.loadtxt(folder/(metric["scope"]+"_"+metric["condition"]+"_confusion.csv"),delimiter=",")
        assert np.array_equal(cm,stored)
        assert np.isclose(sum(int(r["true_class_rank"])<=5 for r in chosen)/n,float(metric["top5_accuracy"]),rtol=0,atol=1e-14)
        assert np.isclose(-np.log(np.maximum([float(r["true_class_probability"]) for r in chosen],1e-12)).mean(),float(metric["cross_entropy"]),rtol=1e-6,atol=1e-6)
        summarized[metric["arm"],metric["variant"],metric["scope"],metric["condition"]].append(metric)
    for aggregate in read_csv(evaluation/"summary_metrics.csv"):
        values=summarized[aggregate["arm"],aggregate["variant"],aggregate["scope"],aggregate["condition"]]
        assert len(values)==5
        for key in ("accuracy","macro_f1_supported","top5_accuracy","cross_entropy"):
            array=np.array([float(v[key]) for v in values])
            assert np.isclose(array.mean(),float(aggregate[key+"_mean"]),atol=1e-12)
            assert np.isclose(array.std(ddof=1),float(aggregate[key+"_std"]),atol=1e-12)
    for row in read_csv(evaluation/"registration_paired_by_seed.csv"):
        assert sum(int(row[k]) for k in ("both_correct","only_registered_correct","only_unregistered_correct","both_wrong"))==int(row["samples"])
    result.update(prediction_rows=len(rows),test_metric_rows=len(metrics),all_normalization_training_only=True,
                  positive_acquisitions_disjoint=True,common_augmentation_sequences_verified=True,
                  f1_accuracy_top5_loss_verified=True,confusion_matrices_verified=True,aggregate_means_sd_verified=True,
                  checkpoints_unchanged=True,training_sources_snapshotted=True)
    (suite/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",type=Path,default=ROOT/"data/results/BOSPHORUS/experiments/local-matcher-neutrals-v1")
    args=parser.parse_args()
    validate(args.output_root.resolve())
