#!/usr/bin/env python3
"""Plot one neutral face's FPFH as a scientific feature image and three channels."""
import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Exported dataset.npz")
    parser.add_argument("--sample-id", default="bs000_N_N_0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if not output.is_relative_to(root):
        parser.error("A saída deve ficar dentro de radial-grid-deep")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with np.load(args.dataset, allow_pickle=False) as data:
        indices = np.flatnonzero(data["sample_ids"] == args.sample_id)
        if len(indices) != 1:
            parser.error("A amostra deve existir exatamente uma vez no dataset")
        index = int(indices[0])
        raw = data["X_raw"][index, 0]
        channels = data["X_three_channel"][index]

    fig, axes = plt.subplots(1, 4, figsize=(13, 8), layout="constrained",
                             gridspec_kw={"width_ratios": [3, 1.4, 1.4, 1.4]})
    image = axes[0].imshow(raw, cmap="gray", vmin=0, vmax=100, aspect="auto", interpolation="nearest")
    axes[0].set_title("FPFH original · 106 × 33")
    axes[0].set_xlabel("Bin FPFH")
    axes[0].set_ylabel("Keypoint (índice fixo da grade)")
    for boundary in (10.5, 21.5):
        axes[0].axvline(boundary, color="tab:orange", linewidth=1)
    fig.colorbar(image, ax=axes[0], label="Valor original", shrink=0.5)
    for c, axis in enumerate(axes[1:]):
        block = axis.imshow(channels[c], cmap="gray", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        axis.set_title(f"Canal {c + 1} · 106 × 11")
        axis.set_xlabel("Bin do bloco")
    fig.colorbar(block, ax=list(axes[1:]), label="FPFH após L1 por bloco", shrink=0.5)
    for axis in axes:
        for boundary in (0.5, 6.5, 15.5, 33.5, 57.5, 81.5):
            axis.axhline(boundary, color="tab:blue", alpha=0.5, linewidth=0.6)
        axis.set_yticks([0, 6, 15, 33, 57, 81, 105])
    fig.suptitle(f"Imagem de atributos da face neutra {args.sample_id}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
