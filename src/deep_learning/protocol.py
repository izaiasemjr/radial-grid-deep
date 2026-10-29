"""Closed-set protocol over exactly four distinct neutral acquisitions per subject."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project_path(value: str | Path) -> Path:
    candidate = Path(value)
    return (candidate if candidate.is_absolute() else ROOT / candidate).resolve()


def output_path(value: str | Path) -> Path:
    result = project_path(value)
    if not result.is_relative_to(ROOT / "data"):
        raise ValueError("Training outputs must stay inside radial-grid-deep/data")
    return result


def load_protocol(path: Path, settings: dict) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        required = {"X_raw", "X_three_channel", "subjects", "sample_ids", "sample_numbers"}
        if not required.issubset(archive.files):
            raise ValueError(f"Missing dataset keys: {sorted(required - set(archive.files))}")
        raw = archive["X_raw"]
        X = np.array(archive["X_three_channel"], dtype=np.float32, copy=True)
        subjects = archive["subjects"].astype(str)
        ids = archive["sample_ids"].astype(str)
        numbers = archive["sample_numbers"]
    n = len(subjects)
    if X.shape != (n, 3, 106, 11) or raw.shape != (n, 1, 106, 33):
        raise ValueError("Expected aligned N×3×106×11 and N×1×106×33 tensors")
    if ids.shape != (n,) or numbers.shape != (n,) or len(set(ids)) != n:
        raise ValueError("Unaligned metadata or duplicate sample IDs")
    for subject, sample_id, number in zip(subjects, ids, numbers):
        if not re.fullmatch(r"bs\d+", subject) or sample_id != f"{subject}_N_N_{int(number)}":
            raise ValueError(f"Invalid neutral acquisition metadata: {sample_id}")
    if not np.isfinite(X).all() or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Invalid FPFH values")
    blocks = raw[:, 0].reshape(n, 106, 3, 11)
    masses = blocks.sum(-1, keepdims=True)
    if (masses <= 0).any():
        raise ValueError("Empty FPFH histogram")
    expected = (blocks / masses).transpose(0, 2, 1, 3)
    if not np.allclose(X, expected, rtol=1e-6, atol=1e-7):
        raise ValueError("Three-channel tensor does not match L1-normalized raw FPFH")
    required_numbers = settings["required_samples"]
    parts = {name: settings[f"{name}_samples"] for name in ("train", "validation", "test")}
    flattened = [number for values in parts.values() for number in values]
    if sorted(required_numbers) != [0, 1, 2, 3] or sorted(flattened) != [0, 1, 2, 3]:
        raise ValueError("Splits must partition exactly acquisitions 0,1,2,3 without overlap")
    if sorted(map(len, parts.values())) != [1, 1, 2] or len(parts["train"]) != 2:
        raise ValueError("Protocol requires two train, one validation and one test acquisition")
    eligible, excluded = [], []
    for subject in sorted(set(subjects)):
        observed = sorted(numbers[subjects == subject].tolist())
        if observed == sorted(required_numbers):
            eligible.append(str(subject))
        else:
            excluded.append({"subject": subject, "available_samples": ",".join(map(str, observed)),
                             "reason": "does not have exactly N_N_0,1,2,3"})
    if len(eligible) != settings["expected_subjects"] or len(eligible) < 2:
        raise ValueError(f"Expected {settings['expected_subjects']} eligible subjects; found {len(eligible)}")
    classes = {subject: i for i, subject in enumerate(eligible)}
    keep = np.flatnonzero(np.isin(subjects, eligible))
    X, subjects, ids, numbers = X[keep], subjects[keep], ids[keep], numbers[keep]
    y = np.array([classes[s] for s in subjects], dtype=np.int64)
    split = {name: np.flatnonzero(np.isin(numbers, values)) for name, values in parts.items()}
    records = []
    sample_hashes = set()
    for name, indices in split.items():
        for i in indices:
            digest = hashlib.sha256(X[i].tobytes()).hexdigest()
            if digest in sample_hashes:
                raise ValueError("Identical feature tensors in distinct selected acquisitions")
            sample_hashes.add(digest)
            records.append({"dataset_index": int(keep[i]), "selected_index": int(i), "sample_id": ids[i],
                            "subject": subjects[i], "class_index": int(y[i]), "sample_number": int(numbers[i]),
                            "split": name, "tensor_sha256": digest})
    # Channel-wise statistics use training faces only, including spatial dimensions.
    train = X[split["train"]].astype(np.float64)
    mean = train.mean(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    std = train.std(axis=(0, 2, 3), keepdims=True).astype(np.float32)
    std = np.maximum(std, np.float32(1e-6))
    return {"X": np.ascontiguousarray((X - mean) / std), "y": y, "subjects": subjects,
            "sample_ids": ids, "classes": eligible, "indices": split, "manifest": records,
            "excluded": excluded, "mean": mean, "std": std, "dataset_sha256": file_hash(path)}
