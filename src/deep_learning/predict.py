#!/usr/bin/env python3
"""Classify a raw 106×33 FPFH .npy using a selected three-channel CNN checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from protocol import output_path
from run_cnn import load_checkpoint, write_json


def prepare_features(raw: np.ndarray, checkpoint: dict) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (106, 33) or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Expected a finite, non-negative raw 106×33 FPFH matrix")
    blocks = raw.reshape(106, 3, 11)
    mass = blocks.sum(-1, keepdims=True)
    if (mass <= 0).any():
        raise ValueError("Empty FPFH histogram")
    channels = (blocks / mass).transpose(1, 0, 2)[None]
    return np.ascontiguousarray((channels-checkpoint["channel_mean"].numpy())/checkpoint["channel_std"].numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", help="Optional JSON inside radial-grid-deep/data")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, checkpoint = load_checkpoint(args.checkpoint, torch.device("cpu"))
    raw = np.load(args.features, allow_pickle=False)
    features = prepare_features(raw, checkpoint)
    with torch.inference_mode():
        probabilities = model(torch.from_numpy(features)).softmax(1)[0].numpy()
    indices = np.argsort(-probabilities, kind="stable")[:5]
    result = {"features": str(args.features.resolve()), "seed": checkpoint["seed"],
              "checkpoint_epoch": checkpoint["epoch"], "predicted_subject": checkpoint["classes"][int(indices[0])],
              "top5": [{"subject": checkpoint["classes"][int(i)], "probability": float(probabilities[i])} for i in indices],
              "scope": "Closed-set prediction among trained identities; softmax is not calibrated"}
    if args.output:
        destination = output_path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
