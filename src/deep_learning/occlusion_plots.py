"""Rebuild reports and scientific figures from persisted occlusion results."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from occlusion_protocol import ARMS, CONDITIONS, ROOT
from protocol import output_path

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data/.cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {"N_N": "Neutra", "O_MOUTH": "Boca", "O_EYE": "Olhos", "O_HAIR": "Cabelo", "O_GLASSES": "Óculos", "O_ALL": "Todas as oclusões"}
ARM_LABELS = {"registered": "Com registro", "unregistered": "Sem registro"}
COLORS = {"registered": "#306FA8", "unregistered": "#D27B25"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def generate_report(output: Path):
    summary = json.loads((output / "summary.json").read_text())
    provenance = json.loads((output / "provenance.json").read_text())
    config = json.loads((output / "config.json").read_text())
    metrics = read_csv(output / "metrics_by_seed.csv")
    predictions = read_csv(output / "predictions.csv")
    table = {(r["arm"], r["scope"], r["condition"]): r for r in summary["metrics"]}
    paired = {(r["scope"], r["condition"]): r for r in summary["paired_metrics"]}
    intervals = {(r["arm_or_comparison"], r["condition"], r["metric"]): r for r in summary["bootstrap_intervals"]}
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        for extension in ("png", "svg"):
            fig.savefig(figures / f"{name}.{extension}", dpi=200, bbox_inches="tight")
        plt.close(fig)

    def bar_plot(scope, filename, title):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
        for ax, metric, label in zip(axes, ("accuracy", "macro_f1_supported", "top5_accuracy"), ("Acurácia top-1 (%)", "F1 macro com suporte (%)", "Acurácia top-5 (%)")):
            for ai, arm in enumerate(ARMS):
                rows = [table[arm, scope, c] for c in CONDITIONS]
                x = np.arange(len(CONDITIONS)) + (ai-.5)*.34
                ax.bar(x, [r[f"{metric}_mean"]*100 for r in rows], .34, yerr=[r[f"{metric}_std"]*100 for r in rows],
                       capsize=3, color=COLORS[arm], label=ARM_LABELS[arm])
            ax.set(xticks=np.arange(len(CONDITIONS)), xticklabels=[f"{LABELS[c]}\n(n={table[ARMS[0], scope, c]['samples_per_seed']})" for c in CONDITIONS],
                   ylabel=label, ylim=(0, 105))
            ax.axhline(100/58 if metric != "top5_accuracy" else 500/58, color="gray", linestyle=":", linewidth=1) if metric != "macro_f1_supported" else None
            ax.grid(axis="y", alpha=.2)
        axes[0].legend(fontsize=9)
        fig.suptitle(title + "\nMédia ± desvio entre cinco sementes; 58 classes de saída")
        save(fig, filename)

    bar_plot("all_available", "metrics_by_condition", "Treino somente neutro · avaliação por condição disponível")
    bar_plot("common_subjects", "common_subject_metrics", "Mesmos 39 sujeitos presentes em todas as condições")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    x = np.arange(4)
    for ai, arm in enumerate(ARMS):
        rows = [paired["all_available", c] for c in CONDITIONS[1:]]
        axes[0].bar(x+(ai-.5)*.34, [r[f"{arm}_occlusion_drop_pp_mean"] for r in rows], .34,
                    yerr=[r[f"{arm}_occlusion_drop_pp_std"] for r in rows], capsize=3, color=COLORS[arm], label=ARM_LABELS[arm])
    effects = [intervals["registered_minus_unregistered", c, "registration_effect_pp"] for c in CONDITIONS]
    axes[1].scatter(np.arange(5), [r["estimate"] for r in effects], color="#426D47", zorder=3)
    axes[1].vlines(np.arange(5), [r["lower"] for r in effects], [r["upper"] for r in effects], color="#426D47")
    axes[0].set(xticks=x, xticklabels=[LABELS[c] for c in CONDITIONS[1:]], ylabel="Queda frente à neutra pareada (p.p.)", title="Controle neutro dos mesmos sujeitos · média ± DP")
    axes[1].set(xticks=np.arange(5), xticklabels=[LABELS[c] for c in CONDITIONS], ylabel="Com registro − sem registro (p.p.)", title="Efeito do registro · IC bootstrap 95% por sujeito")
    axes[0].legend()
    for ax in axes:
        ax.axhline(0, color="gray", linewidth=1)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Comparações pareadas · DP entre sementes e IC por sujeitos são medidas diferentes")
    save(fig, "paired_effects")

    classes = list(json.loads((output / "classes.json").read_text()))
    fig, axes = plt.subplots(1, 2, figsize=(13, 15), layout="constrained")
    for ax, arm in zip(axes, ARMS):
        stability = np.full((len(classes), len(CONDITIONS)), np.nan)
        for ui, subject in enumerate(classes):
            for ci, condition in enumerate(CONDITIONS):
                values = [int(r["correct"]) for r in predictions if r["arm"] == arm and r["subject"] == subject and r["condition"] == condition]
                if values:
                    stability[ui, ci] = np.mean(values)
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#D8D8D8")
        im = ax.imshow(stability, vmin=0, vmax=1, cmap=cmap, aspect="auto", interpolation="nearest")
        ax.set(title=ARM_LABELS[arm], xticks=np.arange(5), xticklabels=[LABELS[c] for c in CONDITIONS],
               yticks=np.arange(len(classes)), yticklabels=classes)
        ax.tick_params(axis="y", labelsize=7)
    fig.colorbar(im, ax=list(axes), shrink=.5, label="Fração de sementes corretas na mesma face")
    fig.suptitle("Estabilidade por sujeito e condição · cinza = aquisição ausente")
    save(fig, "subject_stability")

    def percent(row, metric="accuracy"):
        return f"{row[metric+'_mean']*100:.2f}% ± {row[metric+'_std']*100:.2f} p.p."

    def ci(arm, condition, metric):
        r = intervals[arm, condition, metric]
        return f"{r['estimate']:.2f} [{r['lower']:.2f}; {r['upper']:.2f}]"

    text = ["# Avaliação de oclusões: modelos treinados somente com neutras", "",
            "Execução de 16/11/2026. Extensão de dez checkpoints neutros já selecionados: cinco com registro e cinco sem registro. Nenhum treinamento, ajuste de normalização ou seleção usando oclusões.", "",
            "58 identidades conhecidas; treino N_N_0/1, validação N_N_2 e controle N_N_3. Foram avaliadas 212 oclusões e 58 controles neutros por braço e semente. A classe prevista é a identidade, não o tipo de oclusão.", "",
            "## Resultados por condição", "",
            "Média ± desvio padrão amostral entre cinco sementes nas mesmas faces. O desvio não é intervalo de confiança. F1 usa somente identidades com suporte verdadeiro, mantendo as 58 saídas possíveis.", "",
            "| Condição | Faces por semente | Acurácia com registro | Acurácia sem registro | F1 com registro | F1 sem registro |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for c in (*CONDITIONS, "O_ALL"):
        a, b = (table[arm, "all_available", c] for arm in ARMS)
        text.append(f"| {LABELS[c]} | {a['samples_per_seed']} | {percent(a)} | {percent(b)} | {a['macro_f1_supported_mean']:.4f} | {b['macro_f1_supported_mean']:.4f} |")
    text += ["", "O agregado `O_ALL` pondera pela quantidade de faces de cada categoria. A média com peso igual por categoria é:", ""]
    for r in summary["category_means"]:
        if r["scope"] == "all_available":
            text.append(f"- {ARM_LABELS[r['arm']]}: **{percent(r)}**.")
    text += ["", "## Queda em relação ao controle e efeito do registro", "",
             "Valores em pontos percentuais; estimativa e IC bootstrap pareado de 95%. Queda positiva = neutra melhor que oclusão; efeito positivo = com registro melhor que sem registro. O controle neutro é restrito aos sujeitos disponíveis naquela categoria.", "",
             "| Condição | Queda com registro [IC] | Queda sem registro [IC] | Efeito do registro [IC] |",
             "| --- | ---: | ---: | ---: |"]
    for c in CONDITIONS[1:]:
        text.append(f"| {LABELS[c]} | {ci('registered', c, 'occlusion_drop_pp')} | {ci('unregistered', c, 'occlusion_drop_pp')} | {ci('registered_minus_unregistered', c, 'registration_effect_pp')} |")
    text += ["", "Bootstrap de 10.000 reamostragens dos 58 sujeitos, semente 20261107, percentis 2,5/97,5. Cada sujeito carrega juntas suas condições, cinco sementes e dois braços; ausências permanecem ausentes. As sementes são fixas e não reamostradas. Não são 1.060 oclusões independentes por braço.", "",
             "## Análise dos mesmos 39 sujeitos", "",
             "Mantêm-se as 58 classes de saída; apenas a população avaliada é restrita a quem tem todas as quatro oclusões. São 39 controles e 156 faces ocluídas.", "",
             "| Condição | Faces | Acurácia com registro | Acurácia sem registro |", "| --- | ---: | ---: | ---: |"]
    for c in (*CONDITIONS, "O_ALL"):
        a, b = (table[arm, "common_subjects", c] for arm in ARMS)
        text.append(f"| {LABELS[c]} | {a['samples_per_seed']} | {percent(a)} | {percent(b)} |")
    text += ["", "## Acertos por semente", "",
             "| Braço | Semente | Neutra | Boca | Olhos | Cabelo | Óculos | Oclusões reunidas |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    indexed = {(r["arm"], int(r["seed"]), r["condition"]): r for r in metrics if r["scope"] == "all_available"}
    for arm in ARMS:
        for seed in config["seeds"]:
            counts = [f"{indexed[arm, seed, c]['correct']}/{indexed[arm, seed, c]['samples']}" for c in (*CONDITIONS, "O_ALL")]
            text.append(f"| {ARM_LABELS[arm]} | {seed} | " + " | ".join(counts) + " |")
    text += ["", "## Gráficos", "",
             "- [Métricas por condição](figures/metrics_by_condition.png)",
             "- [Comparações pareadas](figures/paired_effects.png)",
             "- [Subconjunto comum de 39 sujeitos](figures/common_subject_metrics.png)",
             "- [Estabilidade por sujeito](figures/subject_stability.png)", "",
             "Também disponíveis em SVG. Matrizes 58 × 58 e relatórios por classe estão nas subpastas de cada semente.", "",
             "## Integridade e proveniência", "",
             "Os descritores foram validados antes da inferência e os manifestos dos dois braços foram pareados por ID. Não houve preenchimento de valores inválidos, exclusões silenciosas ou mudança de classes. As neutras coincidem com os datasets históricos; os dez checkpoints usam exatamente a normalização estimada apenas no treino neutro. Todos os controles reproduziram as decisões históricas.", "",
             f"O congelamento foi registrado em `{provenance['frozen_at_utc']}` (UTC), antes de qualquer previsão nesta extensão. `provenance.json` registra hashes dos descritores, arquivos de referência, datasets e dez checkpoints, código, ambiente e métricas. O plano escrito anterior à inferência está em `protocol_at_freeze.md`.", "",
             "`manifest.csv` contém todas as 444 aquisições elegíveis por braço: 116 treino, 58 validação e 270 teste. Treino e validação são referências auditadas; somente as 270 faces de teste receberam inferência nesta execução. `inventory.csv` registra os 680 descritores de cada origem, inclusive identidades fora das 58 classes. `coverage.csv` registra as aquisições ausentes.", "",
             "## Limites da interpretação", "",
             "Mede-se transferência para novas condições de aquisição das mesmas identidades conhecidas. O modelo não detecta a oclusão, não recebe máscara e não rejeita identidades desconhecidas. Os testes neutros são controles históricos já conhecidos. Os resultados de oclusão agora também são conhecidos e não devem orientar ajustes apresentados depois como avaliação independente nas mesmas faces.", "",
             "Cabelo tem 39 sujeitos e óculos 57; o agregado de 212 faces dá pesos diferentes às categorias. A diferença neutra/oclusão compara aquisições reais distintas, não isola apenas a área coberta. Os intervalos são condicionais ao acervo e ao protocolo e não estabelecem generalização populacional.", "",
             "O braço registrado herda a máscara global CP-ICP construída com N_N_0 dos 105 sujeitos. O braço sem registro mantém recorte por landmark, grid radial e FPFH. A comparação avalia os dois sistemas completos; os pesos e a normalização foram aprendidos separadamente somente com neutras.", "",
             "## Arquivos para análise", "",
             "- `summary_metrics.csv`: métricas médias e desvios por braço, condição e subconjunto.",
             "- `metrics_by_seed.csv`: acertos, acurácia, F1 com suporte e sobre todas as classes, top-5 e perda por semente.",
             "- `paired_metrics_by_seed.csv` e `paired_summary.csv`: quedas com controle neutro pareado e mudanças acerto/erro entre braços.",
             "- `bootstrap_intervals.csv`: intervalos por sujeito para acurácias, quedas e efeito do registro.",
             "- `category_means_by_seed.csv` e `category_mean_summary.csv`: médias com peso igual por categoria.",
             "- `predictions.csv`: uma linha por face, braço e semente; probabilidades completas em `registered/seed_<n>/predictions.npz` e `unregistered/seed_<n>/predictions.npz`.",
             "- `registered/` e `unregistered/`: datasets, manifestos, cobertura e resultados por semente."]
    (output / "REPORT.md").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    generate_report(output_path(args.output_root))
