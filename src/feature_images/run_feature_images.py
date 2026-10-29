#!/usr/bin/env python3
"""Convert neutral sparse_15 PCL FPFH descriptors into lossless image tensors."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

NEUTRAL = re.compile(r"(?P<subject>bs\d+)_N_N_(?P<sample>\d+)-desc\.pcd")
RING_SIZES = (1, 6, 9, 18, 24, 24, 24)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_fpfh(path: Path) -> np.ndarray:
    """Read PCL's ASCII or uncompressed binary FPFHSignature33 PCD format.

    Reject unsupported schemas explicitly; never infer/reorder/drop keypoints.
    """
    header = {}
    with path.open("rb") as handle:
        for raw in handle:
            line = raw.decode("ascii").strip()
            if not line or line.startswith("#"):
                continue
            key, *values = line.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                break
        payload = handle.read()
    expected = {"FIELDS": ["fpfh"], "SIZE": ["4"], "TYPE": ["F"], "COUNT": ["33"]}
    if any(header.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{path}: expected one float32 fpfh field with COUNT 33")
    if header.get("POINTS") != ["106"] or header.get("WIDTH") != ["106"] or header.get("HEIGHT") != ["1"]:
        raise ValueError(f"{path}: sparse_15 must contain exactly 106 keypoints")
    mode = header.get("DATA", [""])[0]
    if mode == "ascii":
        matrix = np.loadtxt(io.BytesIO(payload), dtype=np.float32, ndmin=2)
    elif mode == "binary":
        if len(payload) != 106 * 33 * 4:
            raise ValueError(f"{path}: truncated or oversized binary payload")
        matrix = np.frombuffer(payload, dtype="<f4").reshape(106, 33).copy()
    else:
        raise ValueError(f"{path}: unsupported PCD DATA {mode!r}; use ascii or binary")
    if matrix.shape != (106, 33):
        raise ValueError(f"{path}: expected (106, 33), received {matrix.shape}")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError(f"{path}: FPFH contains NaN, infinity or negative values")
    if (matrix.reshape(106, 3, 11).sum(axis=-1) <= 0).any():
        raise ValueError(f"{path}: empty FPFH sub-histogram; sample cannot be normalized")
    return matrix


def normalize_blocks(raw: np.ndarray) -> np.ndarray:
    """L1 per 11-bin sub-histogram, independently of other faces or splits."""
    blocks = raw.reshape(*raw.shape[:-1], 3, 11)
    return (blocks / blocks.sum(axis=-1, keepdims=True)).reshape(raw.shape)


def row_layout() -> list[dict]:
    rows = []
    for ring, size in enumerate(RING_SIZES):
        for sector in range(size):
            angle = 360.0 * sector / size if ring else 0.0
            radius = 11.0 * ring
            rows.append({"row": len(rows), "ring": ring, "sector": sector,
                         "radius": radius, "angle_degrees": angle,
                         "template_x": radius * np.cos(np.deg2rad(angle)),
                         "template_y": radius * np.sin(np.deg2rad(angle))})
    return rows


def collect_sources(descriptor_root: Path) -> list[Path]:
    if not descriptor_root.is_dir():
        raise ValueError(f"Descriptor directory missing: {descriptor_root}")
    sources = sorted(p for p in descriptor_root.rglob("*.pcd") if NEUTRAL.fullmatch(p.name))
    if not sources:
        raise ValueError("No neutral descriptors matched bs<subject>_N_N_<sample>-desc.pcd")
    ids = [p.stem.removesuffix("-desc") for p in sources]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs in descriptor tree")
    subjects = {NEUTRAL.fullmatch(p.name)["subject"] for p in sources}
    galleries = Counter(NEUTRAL.fullmatch(p.name)["subject"] for p in sources
                        if int(NEUTRAL.fullmatch(p.name)["sample"]) == 0)
    if any(galleries[subject] != 1 for subject in subjects):
        raise ValueError("Each selected subject must have exactly one neutral N_N_0 gallery")
    return sources


def export_dataset(descriptor_root: Path, output_root: Path, overwrite: bool = False,
                   dry_run: bool = False, source_context: Path | None = None) -> dict:
    descriptor_root, output_root = descriptor_root.resolve(), output_root.resolve()
    # Restrict writes, even when an absolute output override is supplied.
    if not output_root.is_relative_to(ROOT) or output_root == ROOT:
        raise ValueError(f"Outputs must be inside {ROOT}")
    if descriptor_root == output_root or descriptor_root.is_relative_to(output_root) or output_root.is_relative_to(descriptor_root):
        raise ValueError("Descriptor input and output trees must be separate")
    if output_root.exists() and not overwrite and not dry_run:
        raise ValueError(f"Output already exists: {output_root}; use --overwrite to replace")
    if output_root.exists() and not dry_run and not all((output_root / name).is_file() for name in ("summary.json", "manifest.csv", "dataset.npz")):
        raise ValueError("Refusing to replace a directory that is not a complete feature-image export")
    sources = collect_sources(descriptor_root)
    matrices, hashes = [], []
    for source in sources:
        # Hash the same bytes parsed, detecting input changes during conversion.
        before = sha256(source)
        matrices.append(read_fpfh(source))
        if sha256(source) != before:
            raise ValueError(f"Source changed during conversion: {source}")
        hashes.append(before)
    raw = np.stack(matrices)[:, None, :, :]
    normalized = normalize_blocks(raw)
    three_channel = normalized[:, 0].reshape(-1, 106, 3, 11).transpose(0, 2, 1, 3).copy()
    matches = [NEUTRAL.fullmatch(p.name) for p in sources]
    subjects = np.array([m["subject"] for m in matches])
    sample_numbers = np.array([int(m["sample"]) for m in matches], dtype=np.int64)
    ids = np.array([p.stem.removesuffix("-desc") for p in sources])
    classes = sorted(set(subjects.tolist()))
    class_map = {subject: i for i, subject in enumerate(classes)}
    labels = np.array([class_map[s] for s in subjects], dtype=np.int64)
    roles = np.where(sample_numbers == 0, "gallery", "probe")
    histogram = Counter(Counter(subjects.tolist()).values())
    summary = {
        "schema_version": 1, "variant": "sparse_15", "keypoint_method": "sparse_15_11_11_6",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "descriptor_root": str(descriptor_root), "output_root": str(output_root),
        "samples": len(sources), "subjects": len(classes), "shape": list(raw.shape),
        "dtype": str(raw.dtype), "gallery": int((roles == "gallery").sum()),
        "probe": int((roles == "probe").sum()), "samples_per_subject": dict(sorted(histogram.items())),
        "raw_range": [float(raw.min()), float(raw.max())],
        "preview_clipped_values": int((raw > 100).sum()),
        "normalization": "L1 separately for each of the three 11-bin blocks; no fitted statistics",
        "row_order": "nose, rings 1..6, increasing angle; sizes 1,6,9,18,24,24,24",
        "input_provenance": "Row order is inherited from the source extractor; PCD histograms alone cannot prove geometry.",
        "roles_are_training_splits": False,
    }
    if source_context is None:
        candidate = descriptor_root.parent.parent.parent / "pipeline/resolved-context.json"
        source_context = candidate if candidate.is_file() else None
    if source_context is not None:
        source_context = source_context.resolve()
        json.loads(source_context.read_text(encoding="utf-8"))
        summary["source_context"] = {"path": str(source_context), "sha256": sha256(source_context)}
    if dry_run:
        return summary
    # Validate the entire population before publishing any dataset artifact.
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_root.name}-", dir=output_root.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir()
        records = []
        for i, source in enumerate(sources):
            relative = Path(str(subjects[i])) / str(ids[i])
            array_path = Path("arrays") / relative.with_suffix(".npy")
            preview_path = Path("previews") / relative.with_suffix(".png")
            (staging / array_path).parent.mkdir(parents=True, exist_ok=True)
            (staging / preview_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(staging / array_path, raw[i, 0], allow_pickle=False)
            preview = np.rint(np.clip(raw[i, 0] / 100.0, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(preview).save(staging / preview_path)
            records.append({"index": i, "sample_id": ids[i], "subject": subjects[i],
                            "label": int(labels[i]), "sample_number": int(sample_numbers[i]),
                            "role": roles[i], "source": str(source), "source_sha256": hashes[i],
                            "array": str(array_path), "preview": str(preview_path)})
        np.savez_compressed(staging / "dataset.npz", X_raw=raw, X=normalized,
                            X_three_channel=three_channel, y=labels, subjects=subjects,
                            sample_ids=ids, sample_numbers=sample_numbers, roles=roles)
        with (staging / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        for name, value in [("summary.json", summary), ("labels.json", class_map), ("row_layout.json", row_layout())]:
            (staging / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if source_context is not None:
            shutil.copyfile(source_context, staging / "source-context.json")
        # Preserve the previous complete export until the new one is ready.
        backup = Path(temporary) / "previous"
        if output_root.exists():
            output_root.rename(backup)
        try:
            staging.rename(output_root)
        except OSError:
            if backup.exists():
                backup.rename(output_root)
            raise
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--descriptor-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--source-context", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text()) if args.config else {}
        if config and (config.get("variant") != "sparse_15" or config.get("expected_keypoints") != 106):
            raise ValueError("Only sparse_15 with 106 keypoints is supported")
        descriptor_root = args.descriptor_root or config.get("input", {}).get("descriptor_root")
        output_root = args.output_root or config.get("output", {}).get("root")
        if not descriptor_root or not output_root:
            raise ValueError("Supply --config or both --descriptor-root and --output-root")
        def resolve(value):
            path = Path(value)
            return path if path.is_absolute() else args.project_root.resolve() / path
        summary = export_dataset(resolve(descriptor_root), resolve(output_root),
                                 args.overwrite or config.get("output", {}).get("overwrite", False),
                                 args.dry_run, args.source_context)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError, UnicodeError) as error:
        print(f"Feature-image error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
