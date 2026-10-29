#!/usr/bin/env python3
"""Rebuild classification figures from persisted predictions; never retrain."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from protocol import ROOT, output_path

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/.cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def generate_plots(output: Path):
    summary = json.loads((output / "summary.json").read_text())
    classes = list(json.loads((output / "classes.json").read_text()))
    seeds = summary["seeds"]
    reference = summary["representative_seed"]
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
        fig.savefig(folder / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    colors = plt.get_cmap("tab10")(np.arange(len(seeds)))
    for color, seed in zip(colors, seeds):
        history = read_csv(output / f"seed_{seed}/history.csv")
        training = json.loads((output / f"seed_{seed}/training.json").read_text())
        epochs = [int(row["epoch"]) for row in history]
        for ax, metric in zip(axes, ("loss", "accuracy")):
            scale = 100 if metric == "accuracy" else 1
            ax.plot(epochs, [float(r[f"train_{metric}"]) * scale for r in history], color=color, linestyle="--", alpha=.5)
            ax.plot(epochs, [float(r[f"validation_{metric}"]) * scale for r in history], color=color, label=f"Semente {seed}")
            selected = history[training["best_epoch"] - 1]
            ax.scatter(training["best_epoch"], float(selected[f"validation_{metric}"]) * scale, color=color, marker="o", s=25, zorder=4)
            ax.set_xlabel("Época")
            ax.grid(alpha=.2)
    axes[0].set(title="Perda de entropia cruzada", ylabel="Perda")
    axes[1].set(title="Acurácia durante o treinamento", ylabel="Acurácia (%)", ylim=(-2, 102))
    axes[0].legend(fontsize=8)
    axes[1].legend(handles=[Line2D([0], [0], color="black", linestyle="--", label="Treino (eval mode)"),
                            Line2D([0], [0], color="black", label="Validação"),
                            Line2D([0], [0], color="black", marker="o", linestyle="", label="Checkpoint selecionado")], fontsize=8)
    fig.suptitle("CNN de três canais · treino 0/1, validação 2 · teste ausente destas curvas")
    save(fig, "learning_curves")

    metrics = read_csv(output / "metrics_by_seed.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, metric, title in zip(axes, ("accuracy", "macro_f1", "top5_accuracy"), ("Acurácia", "F1 macro", "Acurácia top-5")):
        for split, label, color in (("train", "Treino", "#469B6B"), ("validation", "Validação", "#D99032"), ("test", "Teste", "#306FA7")):
            ax.plot(np.arange(len(seeds)), [float(r[f"{split}_{metric}"]) * 100 for r in metrics], "o-", label=label, color=color)
        if metric != "macro_f1":
            chance = min(5, len(classes))/len(classes) if metric == "top5_accuracy" else 1/len(classes)
            ax.axhline(chance*100, linestyle=":", color="gray", label="Escolha uniforme")
        ax.set(title=title, ylabel="%", xlabel="Semente", xticks=np.arange(len(seeds)), xticklabels=seeds, ylim=(-2, 102))
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"Classificação fechada · {len(classes)} identidades · mesmas {summary['split_counts']['test']} faces de teste em todas as sementes")
    save(fig, "metrics_by_seed")

    cms = np.stack([np.loadtxt(output / f"seed_{seed}/test_confusion.csv", delimiter=",") for seed in seeds])
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.6), layout="constrained")
    matrices = [cms[seeds.index(reference)], cms.mean(0)]
    for ax, cm, title in zip(axes, matrices, (f"Teste · semente {reference} (fixada antes do treino)", "Teste · média das matrizes nas cinco sementes" if len(seeds) == 5 else "Teste · média entre sementes")):
        image = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set(title=title, xlabel="Identidade predita", ylabel="Identidade verdadeira",
               xticks=np.arange(len(classes)), yticks=np.arange(len(classes)),
               xticklabels=classes, yticklabels=classes)
        ax.tick_params(axis="x", rotation=90, labelsize=6)
        ax.tick_params(axis="y", labelsize=6)
        for y, x in zip(*np.where(cm > 0)):
            ax.text(x, y, f"{cm[y,x]:.1f}" if cm[y,x] != 1 else "1", ha="center", va="center", fontsize=4.7,
                    color="white" if cm[y,x] >= .6 else "black")
    fig.colorbar(image, ax=list(axes), shrink=.65, label="Fração das previsões por identidade (uma face por semente)")
    fig.suptitle("Matrizes de confusão · linhas verdadeiras, colunas preditas · não há novas faces ao repetir sementes")
    save(fig, "confusion_matrices")

    recall = np.diagonal(cms, axis1=1, axis2=2).mean(0)
    fig, ax = plt.subplots(figsize=(11, 12), layout="constrained")
    ax.barh(np.arange(len(classes)), recall*100, color=plt.get_cmap("Blues")(.3+.65*recall))
    ax.set(yticks=np.arange(len(classes)), yticklabels=classes, xlim=(0, 108),
           xlabel="Acertos na mesma face de teste entre sementes (%)",
           title="Estabilidade por identidade · não são aquisições independentes")
    ax.tick_params(axis="y", labelsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    for i, fraction in enumerate(recall):
        ax.text(fraction*100+1, i, f"{round(fraction*len(seeds))}/{len(seeds)}", va="center", fontsize=7)
    save(fig, "per_subject_stability")

    with np.load(output / f"seed_{reference}/predictions.npz", allow_pickle=False) as data:
        probabilities, targets = data["test_probabilities"], data["test_targets"]
        ids = data["test_sample_ids"]
    predictions = probabilities.argmax(1)
    confidence = probabilities.max(1)
    order = np.argsort(confidence)
    fig, ax = plt.subplots(figsize=(13, 5), layout="constrained")
    for correct, color, marker, label in ((True, "#378961", "o", "Acerto"), (False, "#CA4D44", "x", "Erro")):
        chosen = np.flatnonzero((predictions == targets)[order] == correct)
        ax.scatter(chosen, confidence[order][chosen]*100, color=color, marker=marker, s=40, label=label)
    ax.set(xticks=np.arange(len(ids)), xticklabels=[str(ids[i]).split("_")[0] for i in order],
           xlabel="Pessoa (mesma aquisição N_N_3)", ylabel="Maior probabilidade softmax (%)", ylim=(-2, 102),
           title=f"Confiança e erros no teste · semente {reference} · softmax não foi calibrado")
    ax.tick_params(axis="x", rotation=90, labelsize=7)
    ax.grid(alpha=.2)
    ax.legend()
    save(fig, "confidence_errors")

    main_metrics = json.loads((output / f"seed_{reference}/metrics.json").read_text())["test"]
    rows = ["# Resultados: CNN de três canais", "",
            f"Classificação fechada de {len(classes)} sujeitos com N_N_0,1,2,3. Treino: 0/1; validação: 2; teste: 3.", "",
            f"{summary['split_counts']['train']} faces de treino, {summary['split_counts']['validation']} de validação e {summary['split_counts']['test']} de teste.", "",
            "Todos os checkpoints foram selecionados por entropia cruzada de validação antes de avaliar qualquer teste.", "",
            "| Semente | Época selecionada | Acertos de teste | Acurácia | F1 macro | Top-5 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in metrics:
        rows.append(f"| {row['seed']} | {row['best_epoch']} | {row['test_correct']}/{row['test_samples']} | {float(row['test_accuracy']):.2%} | {float(row['test_macro_f1']):.4f} | {float(row['test_top5_accuracy']):.2%} |")
    acc = summary["aggregate"]["test"]["accuracy"]
    f1 = summary["aggregate"]["test"]["macro_f1"]
    rows += ["", f"Acurácia média ± desvio padrão amostral entre sementes: **{acc['mean']:.2%} ± {acc['std']*100:.2f} pontos percentuais**.",
             f"F1 macro médio: **{f1['mean']:.4f} ± {f1['std']:.4f}**. Acurácia de escolha uniforme: {summary['chance_accuracy']:.2%}.", "",
             f"Semente representativa fixada previamente: {reference}. IC Wilson 95% da sua acurácia: [{main_metrics['accuracy_wilson95'][0]:.2%}, {main_metrics['accuracy_wilson95'][1]:.2%}], aproximação binomial sobre {main_metrics['samples']} faces.", "",
             "As sementes reutilizam as mesmas faces: não são 290 amostras independentes, não definem um ensemble e o desvio entre sementes não é um intervalo de generalização.", "",
             "## Gráficos", "",
             "- [Curvas de aprendizado](figures/learning_curves.png)",
             "- [Métricas por semente](figures/metrics_by_seed.png)",
             "- [Matrizes de confusão](figures/confusion_matrices.png)",
             "- [Estabilidade por sujeito](figures/per_subject_stability.png)",
             "- [Confiança e erros](figures/confidence_errors.png)", "",
             "Os mesmos gráficos estão disponíveis em SVG. As tabelas e probabilidades por semente ficam em seed_<n>/.", "",
             "## Limitações", "",
             "Uma face de teste por pessoa e uma única partição por aquisição; o resultado não mede identidades novas. O CP-ICP herdado usa a máscara global por target_special, construída com N_N_0 dos 105 sujeitos, incluindo 47 classes excluídas desta CNN. Essa máscara é preservada, não reconstruída com os 58 selecionados. As métricas descrevem classificação dos descritores nesse protocolo; não validam generalização para identidades novas.", "",
             "A avaliação segue acurácia/F1 de classificação multiclasse. Não usa CMC por galeria nem limiares de verificação biométrica. Consulte docs/cnn_tres_canais.md para arquitetura, métricas e protocolo."]
    (output / "REPORT.md").write_text("\n".join(rows)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    generate_plots(output_path(args.output_root))
