#!/usr/bin/env python3
"""Train a three-channel FPFH CNN, select on validation, then evaluate fixed tests."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from metrics import classification_metrics
from model import ThreeChannelCNN
from protocol import ROOT, file_hash, load_protocol, output_path, project_path


def write_json(path: Path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path: Path, records: list[dict]):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def validate_config(config: dict):
    training, model = config["training"], config["model"]
    for key in ("epochs", "batch_size", "patience", "scheduler_patience", "threads"):
        if not isinstance(training[key], int) or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    seeds = training["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError("Seeds must be distinct non-negative integers")
    if not 0 <= model["dropout"] < 1 or not 0 < training["scheduler_factor"] < 1:
        raise ValueError("Invalid dropout or scheduler factor")
    for key in ("learning_rate", "minimum_learning_rate", "weight_decay", "min_delta"):
        if not np.isfinite(training[key]) or training[key] < 0:
            raise ValueError(f"Invalid training.{key}")
    if training["learning_rate"] <= 0 or training["minimum_learning_rate"] > training["learning_rate"]:
        raise ValueError("Invalid learning-rate range")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


@torch.inference_mode()
def score(model, X, y):
    model.eval()
    logits = model(X)
    return float(nn.functional.cross_entropy(logits, y)), float((logits.argmax(1) == y).float().mean())


def train_seed(data: dict, config: dict, output: Path, seed: int, device: torch.device) -> dict:
    set_seed(seed)
    settings = config["training"]
    folder = output / f"seed_{seed}"
    folder.mkdir()
    # Test tensors are never given to the optimizer or the selection routine.
    X_train = torch.from_numpy(data["X"][data["indices"]["train"]]).to(device)
    y_train = torch.from_numpy(data["y"][data["indices"]["train"]]).to(device)
    X_val = torch.from_numpy(data["X"][data["indices"]["validation"]]).to(device)
    y_val = torch.from_numpy(data["y"][data["indices"]["validation"]]).to(device)
    model = ThreeChannelCNN(len(data["classes"]), config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=settings["scheduler_factor"],
        patience=settings["scheduler_patience"], min_lr=settings["minimum_learning_rate"])
    history, best_loss, stale, best_epoch = [], float("inf"), 0, 0
    started = time.perf_counter()
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        permutation = torch.randperm(len(y_train), device=device)
        lr = optimizer.param_groups[0]["lr"]
        for batch in permutation.split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(X_train[batch]), y_train[batch])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        # Evaluate train and validation in eval mode: dropout is disabled in both curves.
        train_loss, train_accuracy = score(model, X_train, y_train)
        val_loss, val_accuracy = score(model, X_val, y_val)
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                        "train_accuracy": train_accuracy, "validation_accuracy": val_accuracy,
                        "learning_rate": lr})
        if val_loss < best_loss - settings["min_delta"]:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            checkpoint = {
                "schema_version": 1, "model_settings": config["model"],
                "classes": data["classes"], "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "channel_mean": torch.from_numpy(data["mean"]), "channel_std": torch.from_numpy(data["std"]),
                "seed": seed, "epoch": epoch, "validation_loss": val_loss,
                "dataset_sha256": data["dataset_sha256"], "protocol": config["protocol"],
                "input_representation": "L1 per 11-bin histogram; N,3,106,11; train-only channel standardization",
            }
            torch.save(checkpoint, folder / "best.pt")
        else:
            stale += 1
        scheduler.step(val_loss)
        if epoch == 1 or epoch % 25 == 0:
            write_csv(folder / "history.csv", history)
            print(f"seed={seed} epoch={epoch} train={train_accuracy:.3f} val={val_accuracy:.3f} val_loss={val_loss:.4f}", flush=True)
        if stale >= settings["patience"]:
            break
    write_csv(folder / "history.csv", history)
    result = {"seed": seed, "best_epoch": best_epoch, "epochs_run": len(history),
              "best_validation_loss": best_loss, "seconds": round(time.perf_counter()-started, 3)}
    write_json(folder / "training.json", result)
    print(f"seed={seed} training complete; selected epoch={best_epoch}, validation loss={best_loss:.4f}", flush=True)
    return result


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = ThreeChannelCNN(len(checkpoint["classes"]), checkpoint["model_settings"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


@torch.inference_mode()
def evaluate_seed(data: dict, output: Path, seed: int, device: torch.device) -> dict:
    folder = output / f"seed_{seed}"
    model, checkpoint = load_checkpoint(folder / "best.pt", device)
    if checkpoint["dataset_sha256"] != data["dataset_sha256"] or checkpoint["classes"] != data["classes"]:
        raise ValueError("Checkpoint and evaluation population do not match")
    result, predictions, arrays = {}, [], {}
    for split, indices in data["indices"].items():
        X = torch.from_numpy(data["X"][indices]).to(device)
        probabilities = model(X).softmax(1).cpu().numpy()
        y = data["y"][indices]
        metrics, report, cm = classification_metrics(y, probabilities, data["classes"])
        result[split] = metrics
        write_csv(folder / f"{split}_classification_report.csv", report)
        np.savetxt(folder / f"{split}_confusion.csv", cm, fmt="%d", delimiter=",")
        arrays[f"{split}_probabilities"] = probabilities
        arrays[f"{split}_targets"] = y
        arrays[f"{split}_sample_ids"] = data["sample_ids"][indices]
        ranked = np.argsort(-probabilities, axis=1, kind="stable")
        for j, i in enumerate(indices):
            prediction = int(ranked[j, 0])
            predictions.append({"seed": seed, "split": split, "sample_id": data["sample_ids"][i],
                                "true_subject": data["subjects"][i], "predicted_subject": data["classes"][prediction],
                                "correct": int(prediction == y[j]), "confidence": float(probabilities[j, prediction]),
                                "true_class_probability": float(probabilities[j, y[j]]),
                                "true_class_rank": int(np.flatnonzero(ranked[j] == y[j])[0]) + 1})
    np.savez_compressed(folder / "predictions.npz", **arrays)
    write_csv(folder / "predictions.csv", predictions)
    write_json(folder / "metrics.json", result)
    return {"seed": seed, **result}


def run(config_path: Path, override: str | None = None, dry_run: bool = False) -> Path:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    validate_config(config)
    dataset = project_path(config["dataset"])
    output = output_path(override or config["output_root"])
    if output == ROOT / "data" or dataset.is_relative_to(output):
        raise ValueError("Output must be a separate experiment directory")
    data = load_protocol(dataset, config["protocol"])
    plan = {"subjects": len(data["classes"]), "shape": list(data["X"].shape),
            "splits": {k: len(v) for k, v in data["indices"].items()}, "output": str(output),
            "seeds": config["training"]["seeds"], "selection": "minimum validation cross-entropy per seed"}
    print(json.dumps(plan, indent=2), flush=True)
    if dry_run:
        return output
    if output.exists():
        raise ValueError(f"Experiment already exists: {output}; supply a new --output-root to preserve it")
    device = torch.device(config["training"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable in the installed PyTorch")
    torch.set_num_threads(config["training"]["threads"])
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    write_json(output / "classes.json", {s: i for i, s in enumerate(data["classes"])})
    write_csv(output / "split_manifest.csv", data["manifest"])
    write_csv(output / "excluded_subjects.csv", data["excluded"])
    np.savez(output / "normalization.npz", mean=data["mean"], std=data["std"])
    context = dataset.parent / "source-context.json"
    if context.is_file():
        write_json(output / "feature-source-context.json", json.loads(context.read_text()))
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "torch": torch.__version__, "numpy": np.__version__, "device": str(device),
                   "cuda_runtime": torch.version.cuda, "threads": torch.get_num_threads(),
                   "deterministic_algorithms": True,
                   "packages": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "matplotlib", "Pillow")}}
    model = ThreeChannelCNN(len(data["classes"]), config["model"])
    provenance = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "dataset": str(dataset),
                  "dataset_sha256": data["dataset_sha256"], "config_sha256": file_hash(config_path),
                  "source_sha256": {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                  "environment": environment, "parameters": sum(p.numel() for p in model.parameters()),
                  "architecture": str(model), "plan": plan,
                  "limitation": config.get("limitation", "Inherited CP-ICP uses the shared global mask via target_special, built from the 105 subjects' N_N_0 gallery faces (including 47 excluded classes). It is frozen here, not rebuilt from the 58 selected classes. Closed-set descriptor classification; no claim about unseen identities.")}
    write_json(output / "provenance.json", provenance)
    write_json(output / "run.json", {"status": "training", "test_evaluated": False})
    trained = [train_seed(data, config, output, seed, device) for seed in config["training"]["seeds"]]
    # Freeze every checkpoint before inspecting any held-out test result.
    write_json(output / "run.json", {"status": "evaluating", "training": trained, "test_evaluated": False})
    results = [evaluate_seed(data, output, seed, device) for seed in config["training"]["seeds"]]
    rows = []
    for trained_row, evaluated in zip(trained, results):
        rows.append({**trained_row,
                     **{f"{split}_{key}": value for split in ("train", "validation", "test")
                        for key, value in evaluated[split].items() if isinstance(value, (int, float))}})
    write_csv(output / "metrics_by_seed.csv", rows)
    names = ["accuracy", "macro_f1", "macro_precision", "macro_recall", "balanced_accuracy", "top5_accuracy", "cross_entropy"]
    aggregated = {}
    for split in ("train", "validation", "test"):
        aggregated[split] = {}
        for metric in names:
            values = np.array([r[split][metric] for r in results])
            aggregated[split][metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                                         "per_seed": values.tolist()}
    summary = {"protocol": config["protocol"], "subjects": len(data["classes"]),
               "split_counts": plan["splits"], "seeds": config["training"]["seeds"],
               "representative_seed": config["training"]["seeds"][0], "aggregate": aggregated,
               "chance_accuracy": 1/len(data["classes"]),
               "interpretation": "Mean and sample SD describe initialization variability on the same test faces. Repeated seeds are not independent test samples or an ensemble."}
    write_json(output / "summary.json", summary)
    from plots import generate_plots
    generate_plots(output)
    write_json(output / "run.json", {"status": "complete", "training": trained, "test_evaluated": True,
                                     "completed_at_utc": datetime.now(timezone.utc).isoformat()})
    print(json.dumps(summary, indent=2), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deep_learning/cnn_three_channel.json")
    parser.add_argument("--output-root", help="New experiment directory inside radial-grid-deep/data")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        run(args.config.resolve(), args.output_root, args.dry_run)
        return 0
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        print(f"CNN error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
