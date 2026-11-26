"""Audit descriptor populations and frozen neutral-only checkpoints before inference."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import torch

from protocol import ROOT, file_hash, load_protocol, project_path
from run_cnn import load_checkpoint

sys.path.insert(0, str(ROOT / "src/feature_images"))
from run_feature_images import read_fpfh, normalize_blocks

CONDITIONS = ("N_N", "O_MOUTH", "O_EYE", "O_HAIR", "O_GLASSES")
OCCLUSIONS = CONDITIONS[1:]
ARMS = ("registered", "unregistered")
SAMPLE = re.compile(r"(?P<subject>bs\d+)_(?P<condition>N_N|O_MOUTH|O_EYE|O_HAIR|O_GLASSES)_(?P<number>\d+)-desc\.pcd")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def channels_from_raw(raw):
    return normalize_blocks(raw).reshape(-1, 106, 3, 11).transpose(0, 2, 1, 3).copy()


def condition_metrics(y, probabilities, classes):
    from metrics import classification_metrics
    metrics, report, cm = classification_metrics(y, probabilities, classes)
    metrics["macro_f1_all_classes"] = metrics.pop("macro_f1")
    supported = [row for row in report if row["support"] > 0]
    metrics["macro_f1_supported"] = float(np.mean([row["f1"] for row in supported]))
    metrics["supported_classes"] = len(supported)
    return metrics, report, cm


def load_arm(name, settings, config):
    origin = project_path(settings["checkpoint_root"])
    descriptors = project_path(settings["descriptor_root"])
    previous = read_json(origin / "config.json")
    provenance = read_json(origin / "provenance.json")
    require(read_json(origin / "run.json")["status"] == "complete", f"{name}: incomplete neutral run")
    require(previous["training"]["seeds"] == config["seeds"], f"{name}: seed mismatch")
    dataset = project_path(previous["dataset"])
    neutral = load_protocol(dataset, previous["protocol"])
    classes = neutral["classes"]
    require(len(classes) == config["expected_subjects"], f"{name}: unexpected classes")
    require(neutral["dataset_sha256"] == provenance["dataset_sha256"], f"{name}: neutral archive changed")
    require(read_json(origin / "classes.json") == {s: i for i, s in enumerate(classes)}, f"{name}: class mapping mismatch")
    require(provenance["source_sha256"]["model.py"] == file_hash(ROOT / "src/deep_learning/model.py"), f"{name}: model implementation changed")
    context_path = descriptors.parents[2] / "pipeline/resolved-context.json"
    context = read_json(context_path)
    require(context == read_json(origin / "feature-source-context.json"), f"{name}: source context changed")
    feature_summary = read_json(dataset.parent / "summary.json")
    require(Path(feature_summary["descriptor_root"]).resolve() == descriptors, f"{name}: wrong descriptor origin")
    require(file_hash(context_path) == feature_summary["source_context"]["sha256"], f"{name}: source context hash changed")
    with np.load(dataset, allow_pickle=False) as archive:
        original_raw = dict(zip(archive["sample_ids"].tolist(), archive["X_raw"][:, 0]))

    class_map = {s: i for i, s in enumerate(classes)}
    records, inventory, raw, seen, hashes = [], [], [], set(), {}
    for path in sorted(descriptors.rglob("*.pcd")):
        match = SAMPLE.fullmatch(path.name)
        require(match is not None, f"Unsupported sample name: {path}")
        subject, condition, number = match["subject"], match["condition"], int(match["number"])
        sample_id = path.stem.removesuffix("-desc")
        require(sample_id not in seen and path.parent.name == subject, f"Duplicate ID or incorrect subject directory: {path}")
        require(subject not in class_map or condition == "N_N" or number == 0, f"Unexpected selected occlusion acquisition: {path}")
        seen.add(sample_id)
        before = file_hash(path)
        matrix = read_fpfh(path)
        require(file_hash(path) == before, f"Descriptor changed while reading: {path}")
        hashes[str(path)] = before
        if condition == "N_N":
            require(sample_id in original_raw and np.array_equal(matrix, original_raw[sample_id]), f"Neutral FPFH changed: {sample_id}")
        included = subject in class_map
        item = {"sample_id": sample_id, "subject": subject, "condition": condition, "sample_number": number,
                "source": str(path), "source_sha256": before, "included": int(included),
                "reason": "eligible neutral-trained identity" if included else "identity lacks exactly four neutrals"}
        inventory.append(item)
        if not included:
            continue
        split = ("train" if number in previous["protocol"]["train_samples"] else
                 "validation" if number in previous["protocol"]["validation_samples"] else "test") if condition == "N_N" else "test"
        records.append({"index": len(records), **item, "class_index": class_map[subject], "split": split})
        raw.append(matrix)
    require(dict(Counter(r["condition"] for r in inventory)) == config["expected_inventory"], f"{name}: unexpected source coverage")
    require({r["sample_id"] for r in inventory if r["condition"] == "N_N"} == set(original_raw), f"{name}: missing neutral descriptors")
    raw = np.stack(raw)
    channels = channels_from_raw(raw)
    tensor_hashes = {}
    for row, tensor in zip(records, channels):
        digest = hashlib.sha256(tensor.tobytes()).hexdigest()
        require(digest not in tensor_hashes, f"{name}: identical tensors for {tensor_hashes.get(digest)} and {row['sample_id']}")
        tensor_hashes[digest] = row["sample_id"]
        row["tensor_sha256"] = digest
    test_counts = dict(Counter(r["condition"] for r in records if r["split"] == "test"))
    require(test_counts == config["expected_test_counts"], f"{name}: unexpected test coverage: {test_counts}")
    neutral_manifest = {r["sample_id"]: r for r in neutral["manifest"]}
    for r in records:
        if r["condition"] == "N_N":
            old = neutral_manifest[r["sample_id"]]
            require(all(r[key] == old[key] for key in ("subject", "class_index", "split", "tensor_sha256")), f"{name}: changed neutral split/tensor")

    checkpoints = []
    for seed in config["seeds"]:
        path = origin / f"seed_{seed}/best.pt"
        model, cp = load_checkpoint(path, torch.device("cpu"))
        training = read_json(origin / f"seed_{seed}/training.json")
        require(cp["classes"] == classes and cp["seed"] == seed, f"{name}: incompatible checkpoint classes/seed")
        require(cp["dataset_sha256"] == neutral["dataset_sha256"] and cp["protocol"] == previous["protocol"], f"{name}: incompatible checkpoint dataset/protocol")
        require(cp["model_settings"] == previous["model"] and cp["epoch"] == training["best_epoch"], f"{name}: incompatible model/epoch")
        for key, expected in (("channel_mean", neutral["mean"]), ("channel_std", neutral["std"])):
            require(np.array_equal(cp[key].numpy(), expected), f"{name}: checkpoint normalization is not neutral-train-only")
        checkpoints.append({"seed": seed, "path": path, "sha256": file_hash(path), "epoch": cp["epoch"], "model": model, "checkpoint": cp})
    hashes.update({str(path): file_hash(path) for path in (dataset, context_path, origin / "config.json", origin / "provenance.json")})
    return {"name": name, "origin": origin, "previous": previous, "context": context, "classes": classes,
            "records": records, "inventory": inventory, "raw": raw, "channels": channels,
            "checkpoints": checkpoints, "input_hashes": hashes, "test_counts": test_counts}


def validate_pair(arms, config):
    a, b = (arms[key] for key in ARMS)
    require(a["classes"] == b["classes"], "Different arm classes")
    for key in ("model", "training", "protocol"):
        require(a["previous"][key] == b["previous"][key], f"Different arm {key}")
    for key in ("preprocessing", "crop", "keypoints", "feature_extraction"):
        require(a["context"]["resolved"]["experiment"][key] == b["context"]["resolved"]["experiment"][key], f"Different upstream {key}")
    require(b["context"]["resolved"]["experiment"]["registration"]["mode"] == "none", "Unregistered origin does not bypass registration")
    require(a["context"]["resolved"]["experiment"]["registration"].get("mode", "cp_icp") != "none", "Registered origin bypasses registration")
    keys = ("sample_id", "subject", "condition", "sample_number", "class_index", "split")
    require([tuple(r[k] for k in keys) for r in a["records"]] == [tuple(r[k] for k in keys) for r in b["records"]], "Different selected sample IDs/splits between arms")
    require([r["sample_id"] for r in a["inventory"]] == [r["sample_id"] for r in b["inventory"]], "Different inventory IDs between arms")
    groups = [{r["subject"] for r in a["records"] if r["condition"] == c} for c in OCCLUSIONS]
    common = sorted(set.intersection(*groups))
    require(len(common) == config["expected_common_subjects"], "Unexpected common occlusion coverage")
    return common
