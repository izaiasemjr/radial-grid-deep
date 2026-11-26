#!/usr/bin/env python3
"""Compare frozen CNN runs on paired subjects, acquisitions and seeds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "data/results/BOSPHORUS/experiments"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(registered: Path, unregistered: Path, output: Path):
    require(output.is_relative_to(ROOT / "data"), "Comparison output must stay in project data")
    require(all(not output.is_relative_to(p) and not p.is_relative_to(output) for p in (registered, unregistered)),
            "Comparison output must be separate from both training runs")
    configs = [read_json(p / "config.json") for p in (registered, unregistered)]
    provenances = [read_json(p / "provenance.json") for p in (registered, unregistered)]
    for key in ("model", "protocol", "training"):
        require(configs[0][key] == configs[1][key], f"Different {key}")
    require(read_json(registered / "classes.json") == read_json(unregistered / "classes.json"), "Different classes")
    model_hashes = [p["source_sha256"]["model.py"] for p in provenances]
    require(model_hashes[0] == model_hashes[1], "Different model implementation")
    for key in ("torch", "numpy", "python", "device", "threads", "deterministic_algorithms"):
        require(provenances[0]["environment"][key] == provenances[1]["environment"][key], f"Different environment: {key}")
    manifests = [read_csv(p / "split_manifest.csv") for p in (registered, unregistered)]
    pairing = lambda rows: sorted((r["sample_id"], r["subject"], r["class_index"], r["split"]) for r in rows)
    require(pairing(manifests[0]) == pairing(manifests[1]), "Different sample IDs or splits")
    for folder in (registered, unregistered):
        require(read_json(folder / "run.json")["status"] == "complete", f"Incomplete run: {folder}")

    metrics = [read_csv(p / "metrics_by_seed.csv") for p in (registered, unregistered)]
    seeds = configs[0]["training"]["seeds"]
    require(all([int(r["seed"]) for r in rows] == seeds for rows in metrics), "Different seed order")
    rows, predictions = [], []
    for a, b in zip(*metrics):
        seed = int(a["seed"])
        pair = {"seed": seed, "registered_epoch": int(a["best_epoch"]), "unregistered_epoch": int(b["best_epoch"])}
        for metric in ("correct", "accuracy", "macro_f1", "top5_accuracy", "cross_entropy"):
            pair[f"registered_{metric}"] = float(a[f"test_{metric}"])
            pair[f"unregistered_{metric}"] = float(b[f"test_{metric}"])
            pair[f"delta_{metric}"] = float(b[f"test_{metric}"]) - float(a[f"test_{metric}"])
        indexed = [{r["sample_id"]: r for r in read_csv(p / f"seed_{seed}/predictions.csv") if r["split"] == "test"}
                   for p in (registered, unregistered)]
        require(indexed[0].keys() == indexed[1].keys(), "Different prediction IDs")
        paired_rows = []
        for sample_id, x in sorted(indexed[0].items()):
            y = indexed[1][sample_id]
            require(x["true_subject"] == y["true_subject"], "Different ground truth")
            paired_rows.append({"seed": seed, "sample_id": sample_id, "true_subject": x["true_subject"],
                                "registered_prediction": x["predicted_subject"], "unregistered_prediction": y["predicted_subject"],
                                "registered_correct": int(x["correct"]), "unregistered_correct": int(y["correct"])})
        require(len(paired_rows) == int(a["test_samples"]) == int(b["test_samples"]), "Different support")
        for prefix, values in (("registered", a), ("unregistered", b)):
            require(sum(r[f"{prefix}_correct"] for r in paired_rows) == int(values["test_correct"]), "Incorrect metrics")
        for x, y, label in ((1, 1, "both_correct"), (1, 0, "only_registered_correct"),
                            (0, 1, "only_unregistered_correct"), (0, 0, "both_wrong")):
            pair[label] = sum(r["registered_correct"] == x and r["unregistered_correct"] == y for r in paired_rows)
        predictions.extend(paired_rows)
        rows.append(pair)

    feature_audit = {}
    datasets = [(ROOT / c["dataset"]).resolve() for c in configs]
    for path, provenance in zip(datasets, provenances):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == provenance["dataset_sha256"], "Dataset changed since training")
    with np.load(datasets[0], allow_pickle=False) as a, np.load(datasets[1], allow_pickle=False) as b:
        require(np.array_equal(a["sample_ids"], b["sample_ids"]), "Different full dataset IDs")
        differences = np.abs(a["X_three_channel"] - b["X_three_channel"])
        feature_audit = {"full_dataset_samples": len(differences), "mean_absolute_difference_l1": float(differences.mean()),
                         "max_absolute_difference_l1": float(differences.max()),
                         "exactly_equal_faces": int((differences == 0).all(axis=(1, 2, 3)).sum())}
    # Confirm that "no registration" really bypassed both galleries and probes.
    feature_summary = read_json(datasets[1].parent / "summary.json")
    source = Path(feature_summary["descriptor_root"]).parents[2]
    registered_source = Path(read_json(datasets[0].parent / "summary.json")["descriptor_root"]).parents[2]
    source_run = read_json(source / "registration/run.json")
    require(source_run["mode"] == "none" and source_run["failed"] == 0, "Source did not bypass registration cleanly")
    for row in manifests[1]:
        relative = Path(row["subject"]) / (row["sample_id"] + ".pcd")
        require((registered_source / "preprocessing/clouds" / relative).read_bytes() ==
                (source / "preprocessing/clouds" / relative).read_bytes(), f"Different preprocessing: {relative}")
        require((source / "preprocessing/clouds" / relative).read_bytes() ==
                (source / "registration/registrations" / relative).read_bytes(), f"Cloud changed: {relative}")
        require(np.array_equal(np.loadtxt(source / "registration/transforms" / relative.with_suffix(".mat")), np.eye(4)),
                f"Nonidentity transform: {relative}")
    feature_audit["source_registration"] = {"root": str(source), "run": source_run,
                                             "selected_preprocessed_clouds_identical_between_sources": len(manifests[1]),
                                             "selected_clouds_unchanged_with_identity_transform": len(manifests[1])}
    aggregate = {}
    for key in rows[0]:
        if key.startswith(("registered_", "unregistered_", "delta_")) and not key.endswith("epoch"):
            values = np.array([r[key] for r in rows])
            aggregate[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    summary = {"registered": str(registered), "unregistered": str(unregistered), "seeds": seeds,
               "paired_samples": len(manifests[0]), "test_samples_per_seed": len(indexed[0]),
               "same_classes_splits_model_training_environment": True, "feature_audit": feature_audit,
               "aggregate": aggregate, "delta_direction": "without registration minus with registration",
               "interpretation": "Five paired seeds on the same test faces; sample SD is training variability, not a confidence interval or five independent datasets.",
               "source_hashes": {p.name: {name: hashlib.sha256((p / name).read_bytes()).hexdigest()
                                         for name in ("config.json", "provenance.json", "metrics_by_seed.csv", "split_manifest.csv")}
                                 for p in (registered, unregistered)}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_csv(output / "metrics_by_seed.csv", rows)
    write_csv(output / "paired_test_predictions.csv", predictions)

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/.cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, metric, title in zip(axes, ("accuracy", "macro_f1"), ("Acurácia top-1 (%)", "F1 macro (%)")):
        for prefix, label in (("registered", "Com registro"), ("unregistered", "Sem registro")):
            ax.plot(range(len(seeds)), [r[f"{prefix}_{metric}"] * 100 for r in rows], "o-", label=label)
        ax.set(xticks=range(len(seeds)), xticklabels=seeds, xlabel="Semente", ylabel=title, ylim=(0, 102))
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("CNN híbrida · mesmas 58 identidades e faces de teste · checkpoints por validação neutra")
    for suffix in ("png", "svg"):
        fig.savefig(output / f"registration_comparison.{suffix}", dpi=200)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registered", type=Path, default=DEFAULT / "bosphorus-neutrals-four-cnn3")
    parser.add_argument("--unregistered", type=Path, default=DEFAULT / "bosphorus-neutrals-four-cnn3-no-registration")
    parser.add_argument("--output-root", type=Path, default=DEFAULT / "cnn3-registration-comparison")
    args = parser.parse_args()
    compare(args.registered.resolve(), args.unregistered.resolve(), args.output_root.resolve())
