#!/usr/bin/env python3
"""Evaluate frozen neutral-trained CNNs on paired neutral/occluded acquisitions."""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from occlusion_protocol import ARMS, CONDITIONS, ROOT, load_arm, read_json, require, validate_pair
from occlusion_analysis import bootstrap_intervals, evaluate_subsets, make_paired_rows, summarize
from protocol import file_hash, output_path, project_path
from run_cnn import write_csv, write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def export_arm(arm, output):
    folder = output / arm["name"]
    folder.mkdir()
    records = arm["records"]
    write_csv(folder / "manifest.csv", records)
    write_csv(folder / "inventory.csv", arm["inventory"])
    write_json(folder / "source-context.json", arm["context"])
    write_json(folder / "classes.json", {s: i for i, s in enumerate(arm["classes"])})
    np.savez_compressed(folder / "dataset.npz", X_raw=arm["raw"], X_three_channel=arm["channels"],
                        y=np.array([r["class_index"] for r in records]),
                        sample_ids=np.array([r["sample_id"] for r in records]),
                        subjects=np.array([r["subject"] for r in records]),
                        conditions=np.array([r["condition"] for r in records]),
                        splits=np.array([r["split"] for r in records]))
    cp = arm["checkpoints"][0]["checkpoint"]
    np.savez(folder / "normalization.npz", mean=cp["channel_mean"].numpy(), std=cp["channel_std"].numpy())
    coverage = []
    available = {(r["subject"], r["condition"]) for r in records}
    for subject in arm["classes"]:
        for condition in CONDITIONS:
            coverage.append({"subject": subject, "condition": condition, "available": int((subject, condition) in available),
                             "reason": "present" if (subject, condition) in available else "not present in source archive"})
    write_csv(folder / "coverage.csv", coverage)
    return {name: file_hash(folder / name) for name in ("dataset.npz", "manifest.csv", "inventory.csv", "normalization.npz", "source-context.json")}


@torch.inference_mode()
def evaluate_checkpoint(arm, entry, common, output):
    seed = entry["seed"]
    require(file_hash(entry["path"]) == entry["sha256"], "Checkpoint changed after freeze")
    folder = output / arm["name"] / f"seed_{seed}"
    folder.mkdir()
    cp, model = entry["checkpoint"], entry["model"]
    model.eval()
    classes = arm["classes"]
    records = arm["records"]
    arrays, persisted, predictions = {}, {}, []
    for condition in CONDITIONS:
        indices = [r["index"] for r in records if r["split"] == "test" and r["condition"] == condition]
        rows = [records[i] for i in indices]
        features = np.ascontiguousarray((arm["channels"][indices] - cp["channel_mean"].numpy()) / cp["channel_std"].numpy())
        probabilities = model(torch.from_numpy(features)).softmax(1).numpy()
        y = np.array([r["class_index"] for r in rows])
        ids = np.array([r["sample_id"] for r in rows])
        subjects = np.array([r["subject"] for r in rows])
        arrays[condition] = y, probabilities, ids, subjects
        for suffix, value in (("probabilities", probabilities), ("targets", y), ("sample_ids", ids)):
            persisted[f"{condition}_{suffix}"] = value
        ranked = np.argsort(-probabilities, axis=1, kind="stable")
        for j, row in enumerate(rows):
            pred = int(ranked[j, 0])
            predictions.append({"arm": arm["name"], "seed": seed, "condition": condition, "sample_id": row["sample_id"],
                                "subject": row["subject"], "true_class": int(y[j]), "predicted_class": pred,
                                "predicted_subject": classes[pred], "correct": int(pred == y[j]),
                                "confidence": float(probabilities[j, pred]), "true_class_probability": float(probabilities[j, y[j]]),
                                "true_class_rank": int(np.flatnonzero(ranked[j] == y[j])[0]) + 1,
                                "in_common_subset": int(row["subject"] in common)})
    # Reproduce the historical neutral test without refitting or selecting anything.
    with np.load(arm["origin"] / f"seed_{seed}/predictions.npz", allow_pickle=False) as historical:
        y, probabilities, ids, subjects = arrays["N_N"]
        require(np.array_equal(ids, historical["test_sample_ids"]) and np.array_equal(y, historical["test_targets"]), "Neutral control IDs changed")
        require(np.allclose(probabilities, historical["test_probabilities"], rtol=1e-5, atol=1e-6), "Neutral control probabilities do not reproduce historical run")
        require(np.array_equal(probabilities.argmax(1), historical["test_probabilities"].argmax(1)), "Neutral control decisions changed")
        max_difference = float(np.abs(probabilities - historical["test_probabilities"]).max())
    metrics, details = evaluate_subsets(arm["name"], seed, arrays, classes, common)
    np.savez_compressed(folder / "predictions.npz", **persisted)
    write_csv(folder / "predictions.csv", predictions)
    write_csv(folder / "metrics.csv", metrics)
    grouped = {}
    for (scope, condition), result in details.items():
        grouped.setdefault(scope, {})
        if condition == "O_CATEGORY_MEAN":
            grouped[scope][condition] = result
            continue
        values, report, cm = result
        grouped[scope][condition] = values
        write_csv(folder / f"{scope}_{condition}_classification_report.csv", report)
        np.savetxt(folder / f"{scope}_{condition}_confusion.csv", cm, delimiter=",", fmt="%d")
    grouped["historical_neutral_control"] = {"decisions_identical": True, "max_probability_difference": max_difference}
    write_json(folder / "metrics.json", grouped)
    return metrics, predictions, [{"arm": arm["name"], "seed": seed, "scope": scope,
                                   "condition": "O_CATEGORY_MEAN", **details[scope, "O_CATEGORY_MEAN"]}
                                  for scope in ("all_available", "common_subjects")]


def run(config_path, override=None, dry_run=False):
    config = read_json(config_path)
    require(tuple(config["arms"]) == ARMS, "Arms must be registered then unregistered")
    output = output_path(override or config["output_root"])
    require(output != ROOT / "data", "Use a separate experiment directory")
    for settings in config["arms"].values():
        for key in ("checkpoint_root", "descriptor_root"):
            source = project_path(settings[key])
            require(not source.is_relative_to(output) and not output.is_relative_to(source), "Input/output trees overlap")
    require(dry_run or not output.exists(), f"Output exists: {output}; use a new --output-root")
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    arms = {name: load_arm(name, settings, config) for name, settings in config["arms"].items()}
    common = validate_pair(arms, config)
    plan = {"subjects": len(arms[ARMS[0]]["classes"]), "seeds": config["seeds"], "common_subjects": common,
            "per_arm": {name: {"selected_faces": len(arm["records"]), "test_counts": arm["test_counts"],
                                "inventory_faces": len(arm["inventory"])} for name, arm in arms.items()},
            "output": str(output), "training": "none; evaluate frozen neutral-only checkpoints", "bootstrap": config["bootstrap"]}
    print(json.dumps(plan, indent=2), flush=True)
    if dry_run:
        return output
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    write_json(output / "classes.json", {s: i for i, s in enumerate(arms[ARMS[0]]["classes"])})
    write_json(output / "common_subjects.json", common)
    input_hashes, checkpoint_records, exports = {}, [], {}
    for name, arm in arms.items():
        exports[name] = export_arm(arm, output)
        input_hashes.update(arm["input_hashes"])
        for entry in arm["checkpoints"]:
            checkpoint_records.append({"arm": name, "seed": entry["seed"], "path": str(entry["path"]),
                                       "sha256": entry["sha256"], "selected_epoch": entry["epoch"]})
            input_hashes[str(entry["path"])] = entry["sha256"]
            for filename in ("predictions.npz", "training.json"):
                path = entry["path"].parent / filename
                input_hashes[str(path)] = file_hash(path)
    protocol = project_path(config["protocol_document"])
    # Persist the original written plan and all fingerprints before any inference.
    (output / "protocol_at_freeze.md").write_bytes(protocol.read_bytes())
    provenance = {"frozen_at_utc": now(), "plan": plan, "config_sha256": file_hash(config_path),
                  "protocol_document_sha256": file_hash(protocol), "checkpoints": checkpoint_records,
                  "input_sha256": input_hashes, "export_sha256": exports,
                  "source_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in
                                    [*sorted((ROOT / "src/deep_learning").glob("*.py")), ROOT / "src/feature_images/run_feature_images.py"]},
                  "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                                  "device": "cpu", "threads": torch.get_num_threads(), "deterministic_algorithms": True},
                  "scope": "Extension of existing frozen neutral-trained models; no optimization, epoch/seed selection or normalization refitting on occlusions.",
                  "metric_definitions": {"primary": "top-1 accuracy by condition", "f1": "mean over classes with true support; full 58-class confusion matrix",
                                         "occlusion_drop_pp": "neutral accuracy on same subjects minus occluded accuracy, times 100",
                                         "registration_effect_pp": "registered accuracy minus unregistered accuracy, times 100",
                                         "O_ALL": "pool 212 available occlusions (156 on common-subject subset)",
                                         "O_CATEGORY_MEAN": "equal arithmetic weight for each of four category accuracies",
                                         "bootstrap": "10000 paired subject-cluster draws; all five seeds fixed and kept together; percentile 95% intervals"}}
    write_json(output / "provenance.json", provenance)
    write_json(output / "run.json", {"status": "frozen_before_inference", "test_evaluated": False, "trained": False, "frozen_at_utc": provenance["frozen_at_utc"]})
    metric_rows, predictions, category_means = [], [], []
    for arm in arms.values():
        for entry in arm["checkpoints"]:
            m, p, cm = evaluate_checkpoint(arm, entry, common, output)
            metric_rows.extend(m)
            predictions.extend(p)
            category_means.extend(cm)
            print(f"Evaluated {arm['name']} seed={entry['seed']} (frozen epoch={entry['epoch']})", flush=True)
    write_csv(output / "metrics_by_seed.csv", metric_rows)
    write_csv(output / "predictions.csv", predictions)
    write_csv(output / "category_means_by_seed.csv", category_means)
    classes = arms[ARMS[0]]["classes"]
    paired, correct = make_paired_rows(predictions, config["seeds"], classes, common)
    write_csv(output / "paired_metrics_by_seed.csv", paired)
    intervals = bootstrap_intervals(correct, config["bootstrap"])
    write_csv(output / "bootstrap_intervals.csv", intervals)
    metric_keys = ("accuracy", "macro_f1_supported", "macro_f1_all_classes", "top5_accuracy", "cross_entropy")
    summary_rows = summarize(metric_rows, ("arm", "scope", "condition"), metric_keys)
    write_csv(output / "summary_metrics.csv", summary_rows)
    paired_keys = ("registration_effect_pp", "registered_occlusion_drop_pp", "unregistered_occlusion_drop_pp",
                   "registered_matched_neutral_accuracy", "unregistered_matched_neutral_accuracy")
    paired_summary = summarize(paired, ("scope", "condition"), paired_keys)
    write_csv(output / "paired_summary.csv", paired_summary)
    mean_summary = summarize(category_means, ("arm", "scope", "condition"), ("accuracy",))
    write_csv(output / "category_mean_summary.csv", mean_summary)
    summary = {"plan": plan, "metrics": summary_rows, "paired_metrics": paired_summary,
               "category_means": mean_summary, "bootstrap_intervals": intervals,
               "interpretation": "Mean and sample SD across five fixed seeds on the same faces; bootstrap resamples subjects, not seeds. Known identities only; historical neutral controls reused."}
    write_json(output / "summary.json", summary)
    for path, digest in input_hashes.items():
        require(file_hash(Path(path)) == digest, f"Input changed since freeze: {path}")
    from occlusion_plots import generate_report
    generate_report(output)
    write_json(output / "run.json", {"status": "complete", "test_evaluated": True, "trained": False,
                                     "checkpoints_reused": len(checkpoint_records), "frozen_at_utc": provenance["frozen_at_utc"],
                                     "completed_at_utc": now(), "all_inputs_unchanged": True})
    print(f"Completed: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deep_learning/cnn_occlusion_evaluation.json")
    parser.add_argument("--output-root")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.config.resolve(), args.output_root, args.dry_run)
