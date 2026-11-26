"""Create train/validation-only bundles physically separate from real test arrays."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from neutral_corruptions import fixed_validation_bank
from occlusion_protocol import CONDITIONS, require, read_json
from protocol import ROOT, file_hash, project_path
from run_cnn import write_json, write_csv


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_bundle(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def prepare_inputs(config, output):
    source = project_path(config["source_evaluation"])
    prior = read_json(source / "provenance.json")
    require(read_json(source / "run.json")["status"] == "complete", "Source evaluation is incomplete")
    classes = list(read_json(source / "classes.json"))
    require(len(classes) == 58, "Expected the same 58 classes")
    source_hashes = {}
    for name in ("classes.json", "provenance.json", "run.json"):
        source_hashes[str(source / name)] = file_hash(source / name)
    common = read_json(source / "common_subjects.json")
    metadata, identities = {}, None
    for arm in config["arms"]:
        folder = output / "inputs" / arm
        folder.mkdir(parents=True)
        dataset = source / arm / "dataset.npz"
        require(file_hash(dataset) == prior["export_sha256"][arm]["dataset.npz"], "Source dataset changed since audited export")
        arrays = load_bundle(dataset)
        ids = arrays["sample_ids"].tolist()
        lookup = {sample_id: i for i, sample_id in enumerate(ids)}
        require(len(lookup) == len(ids), "Duplicate source IDs")
        if identities is None:
            identities = ids
        require(ids == identities, "Different sample IDs between registration arms")
        train_ids = np.array([[f"{s}_N_N_{n}" for s in classes] for n in (0, 1)])
        val_ids = np.array([f"{s}_N_N_2" for s in classes])
        train_indices = np.array([[lookup[s] for s in group] for group in train_ids])
        val_indices = np.array([lookup[s] for s in val_ids])
        # X_three_channel in this export is L1 only, without fitted normalization.
        l1 = arrays["X_three_channel"].transpose(0, 2, 1, 3).reshape(-1, 106, 33).copy()
        train, val = l1[train_indices], l1[val_indices]
        blocks = train.reshape(-1, 106, 3, 11).astype(np.float64)
        mean3 = blocks.mean(axis=(0, 1, 3)).astype(np.float32)
        std3 = np.maximum(blocks.std(axis=(0, 1, 3)).astype(np.float32),np.float32(1e-6))
        normalization = load_bundle(source / arm / "normalization.npz")
        require(np.array_equal(mean3, normalization["mean"].reshape(3)) and np.array_equal(std3,normalization["std"].reshape(3)), "Normalization must reproduce neutral training statistics")
        # Source feature conversion metadata names the layout path; use the original run config.
        previous_root = project_path(read_json(source / "config.json")["arms"][arm]["checkpoint_root"])
        previous_dataset = project_path(read_json(previous_root / "config.json")["dataset"])
        layout_path = previous_dataset.parent / "row_layout.json"
        layout = read_json(layout_path)
        require([r["row"] for r in layout] == list(range(106)), "Incorrect nominal row order")
        positions = np.array([[r["template_x"]/66,r["template_y"]/66,r["radius"]/66] for r in layout],dtype=np.float32)
        labels = np.tile(np.arange(58),2)
        bank, targets, trace = fixed_validation_bank(train.reshape(-1,106,33),labels,train_ids.reshape(-1),positions,val,np.arange(58),config["corruptions"]["validation_seed"])
        np.savez_compressed(folder / "training.npz",train_l1=train,validation_l1=val,train_ids=train_ids,validation_ids=val_ids,
                            classes=np.array(classes),positions=positions,mean=np.repeat(mean3,11),std=np.repeat(std3,11))
        np.savez_compressed(folder / "validation_corruptions.npz",views=bank,targets=targets)
        trace_rows=[]
        for i,t in enumerate(trace):
            trace_rows.append({"view": i//58,"validation_id": val_ids[i%58],"kind": t["kind"],
                               "donor_id": train_ids.reshape(-1)[t["donor_index"]],"eta":t["eta"],"changed":t["changed"],
                               "mask_packbits_hex":t["mask"].tobytes().hex()})
        write_csv(folder / "validation_corruptions.csv",trace_rows)
        test_indices = np.flatnonzero(arrays["splits"] == "test")
        np.savez_compressed(folder / "test.npz",l1=l1[test_indices],y=arrays["y"][test_indices],sample_ids=arrays["sample_ids"][test_indices],
                            subjects=arrays["subjects"][test_indices],conditions=arrays["conditions"][test_indices])
        require(dict(zip(*np.unique(arrays["conditions"][test_indices],return_counts=True))) == {"N_N":58,"O_EYE":58,"O_GLASSES":57,"O_HAIR":39,"O_MOUTH":58}, "Test population changed")
        manifests=read_csv(source / arm / "manifest.csv")
        write_csv(folder / "split_manifest.csv",manifests)
        write_csv(folder / "gallery_manifest.csv",[r for r in manifests if r["sample_id"] in set(train_ids[0])])
        require(all(r["condition"] == "N_N" and r["sample_number"] == "0" and r["split"] == "train" for r in read_csv(folder/"gallery_manifest.csv")),"Gallery leakage")
        source_hashes.update({str(path):file_hash(path) for path in (dataset,layout_path,source/arm/"manifest.csv",source/arm/"normalization.npz",source/arm/"source-context.json")})
        metadata[arm]={p.name:file_hash(p) for p in folder.iterdir() if p.is_file()}
    write_json(output/"classes.json",{s:i for i,s in enumerate(classes)})
    write_json(output/"common_subjects.json",common)
    return {"source_hashes":source_hashes,"derived_hashes":metadata,"classes":classes,"common_subjects":common}
