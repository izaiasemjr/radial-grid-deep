"""Reports for frozen neural matching against a newly enrolled identity gallery."""
from __future__ import annotations

import argparse
from datetime import datetime
import os

import numpy as np

from occlusion_protocol import OCCLUSIONS,read_json
from protocol import ROOT,output_path

os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"data/.cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES={"mean_n0":"Local uniforme N0","mean_n1":"Local uniforme N1","utility_n0":"Local N0: utilidade",
       "utility_n1":"Local N1: utilidade","reliability_n1":"Local N1 completo","mean_n1_clipped":"Encoder N1 + clipping",
       "classical_all":"FPFH L1: todos","classical_selected_k":"FPFH L1: k congelado"}
ARM={"registered":"Com registro","unregistered":"Sem registro"}
COND={"O_MOUTH":"Boca","O_EYE":"Olhos","O_HAIR":"Cabelo","O_GLASSES":"Óculos","O_ALL":"Oclusões reunidas","O_CATEGORY_MEAN":"Média categorias"}
ORDER=("utility_n0","reliability_n1","utility_n1","mean_n0","mean_n1","mean_n1_clipped","classical_all","classical_selected_k")


def generate_report(output):
    config=read_json(output/"config.json");summary=read_json(output/"summary.json")
    provenance=read_json(output/"provenance.json")
    metrics={(r["arm"],r["variant"],r["scope"],r["condition"]):r for r in summary["metrics"]}
    means={(r["arm"],r["variant"],r["scope"]):r for r in summary["category_means"]}
    intervals={(r["arm"],r["model"],r["baseline"],r["condition"]):r for r in summary["bootstrap_intervals"]}
    figures=output/"figures";figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        for suffix in ("png","svg"):
            fig.savefig(figures/f"{name}.{suffix}",dpi=200,bbox_inches="tight")
        plt.close(fig)
    displayed=("utility_n0","reliability_n1","mean_n1","mean_n1_clipped","classical_selected_k")
    fig,axes=plt.subplots(1,2,figsize=(16,6),layout="constrained")
    for ax,arm in zip(axes,ARM):
        for i,variant in enumerate(displayed):
            rows=[metrics[arm,variant,"all_available",c] for c in OCCLUSIONS]
            ax.bar(np.arange(4)+(i-2)*.15,[100*r["accuracy_mean"] for r in rows],.15,
                   yerr=[100*r["accuracy_std"] for r in rows],capsize=2,label=NAMES[variant])
        ax.set(title=ARM[arm],xticks=np.arange(4),xticklabels=[f"{COND[c]}\n(n={config['expected_probes'][c]})" for c in OCCLUSIONS],ylabel="Acurácia (%)",ylim=(0,106))
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(fontsize=8,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.15))
    fig.suptitle("47 identidades novas para os pesos · matrícula neutra · média ± DP nas mesmas cinco sementes")
    save(fig,"unseen_accuracy_by_condition")
    fig,axes=plt.subplots(1,2,figsize=(15,6),layout="constrained")
    for ax,arm in zip(axes,ARM):
        rows=[metrics[arm,v,"all_available","O_ALL"] for v in ORDER]
        ax.barh(np.arange(len(ORDER)),[r["accuracy_mean"]*100 for r in rows],xerr=[r["accuracy_std"]*100 for r in rows],capsize=3,color="#3E789B")
        ax.set(yticks=np.arange(len(ORDER)),yticklabels=[NAMES[v] for v in ORDER],title=ARM[arm],xlabel="Acurácia nas 169 probes (%)",xlim=(0,100))
        ax.invert_yaxis();ax.grid(axis="x",alpha=.2)
    fig.suptitle("Pesos e normalização congelados · 47 candidatos · nenhuma matrícula avaliada contra si mesma")
    save(fig,"unseen_aggregate")
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for ax,variant in zip(axes,("utility_n0","reliability_n1")):
        rows=[intervals["registered_minus_unregistered",variant,"same_model_without_registration",c] for c in (*OCCLUSIONS,"O_ALL")]
        x=np.arange(len(rows));ax.scatter(x,[r["estimate_pct_or_pp"] for r in rows],color="#38804B")
        ax.vlines(x,[r["lower"] for r in rows],[r["upper"] for r in rows],color="#38804B")
        ax.axhline(0,color="gray",linewidth=1)
        ax.set(title=NAMES[variant],xticks=x,xticklabels=[COND[c] if c!="O_ALL" else "Todas" for c in (*OCCLUSIONS,"O_ALL")],ylabel="Com − sem registro (p.p.)")
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Efeito do registro · bootstrap pareado por sujeito · as duas aquisições de cabelo ficam juntas")
    save(fig,"unseen_registration_effect")
    def percentage(row,key="accuracy"):
        return f"{row[key+'_mean']*100:.2f}% ± {row[key+'_std']*100:.2f}"
    day=datetime.strptime(config["execution_date"],"%Y-%m-%d").strftime("%d/%m/%Y")
    text=["# Nova galeria: reconhecimento dos 47 sujeitos sem treino de pesos", "",
          f"Avaliação de **{day}**. Reutilização de 50 checkpoints locais da bateria de 58 sujeitos, sem treinamento, ajuste de normalização ou escolha por estes novos resultados.", "",
          "A nova galeria contém uma **N_N_0 de cada um dos 47 sujeitos**. Todos são distintos das 58 identidades usadas para aprender os pesos. As 169 probes ocluídas são comparadas exclusivamente contra esses 47 candidatos. Acurácia de escolha uniforme: 1/47, aproximadamente 2,13%.", "",
          "## Cobertura e correção da hipótese de cinco faces por pessoa", "",
          "| Condição | Aquisições | Sujeitos | Uso |", "| --- | ---: | ---: | --- |",
          "| N_N_0 | 47 | 47 | Matrícula |", "| Outras neutras | 20 | 18 | Não usadas |",
          "| Boca | 47 | 47 | Probes |", "| Olhos | 47 | 47 | Probes |", "| Óculos | 47 | 47 | Probes |",
          "| Cabelo | 28 | 27 | Probes, incluindo O_HAIR_0/1 de bs003 |", "",
          "Há 20 sujeitos sem cabelo, 26 com uma face em cada uma das quatro categorias e bs003 com duas faces de cabelo. Foram usadas **216 aquisições distintas por braço**: 47 matrículas e 169 probes. Nenhuma ausência foi preenchida e nenhuma das duas faces de cabelo foi descartada.", "",
          "## Resultados por condição", "",
          "Acurácia média ± desvio padrão amostral entre cinco sementes. Os números após ± são pontos percentuais, não intervalos de confiança. O clássico é determinístico; repeti-lo nos índices de semente não cria cinco treinamentos.", ""]
    for arm in ARM:
        text += [f"### {ARM[arm]}","","| Modelo | Boca | Olhos | Cabelo | Óculos | O_ALL: 169 faces | Média das categorias |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for variant in ORDER:
            values=[percentage(metrics[arm,variant,"all_available",c]) for c in (*OCCLUSIONS,"O_ALL")]
            text.append(f"| {NAMES[variant]} | "+" | ".join(values+[percentage(means[arm,variant,"all_available"])])+" |")
        text.append("")
    text += ["## Comparação das hipóteses N1 e N0", "",
             "Diferença N1 completo menos N0, em pontos percentuais, com IC bootstrap de 95%. Cada sujeito carrega juntas condições, modelos, sementes e todas as suas aquisições; bs003 carrega suas duas probes de cabelo.", "",
             "| Braço | Condição | Diferença [IC 95%] |", "| --- | --- | ---: |"]
    for arm in ARM:
        for condition in (*OCCLUSIONS,"O_ALL","O_CATEGORY_MEAN"):
            r=intervals[arm,"reliability_n1","utility_n0",condition]
            text.append(f"| {ARM[arm]} | {COND[condition]} | {r['estimate_pct_or_pp']:+.2f} [{r['lower']:+.2f}; {r['upper']:+.2f}] |")
    text += ["", "10.000 reamostragens dos 47 sujeitos, semente 20261118, percentis 2,5/97,5; as cinco sementes ficam fixas e juntas. Os intervalos não são testes ajustados para múltiplas comparações.", "",
             "## Os mesmos 27 sujeitos com todas as categorias", "",
             "São 109 probes, pois bs003 mantém duas aquisições de cabelo. Permanecem 47 candidatos na galeria. A composição de sujeitos é igual entre condições; o número de aquisições de cabelo ainda é diferente.", "",
             "| Braço | Modelo | Acurácia nas 109 probes | Média categorias | Média categorias balanceada por sujeito |",
             "| --- | --- | ---: | ---: | ---: |"]
    for arm in ARM:
        for variant in ("utility_n0","reliability_n1","mean_n1","mean_n1_clipped","classical_selected_k"):
            text.append(f"| {ARM[arm]} | {NAMES[variant]} | {percentage(metrics[arm,variant,'common_subjects','O_ALL'])} | {percentage(means[arm,variant,'common_subjects'])} | {percentage(means[arm,variant,'common_subjects'],'subject_balanced_accuracy')} |")
    text += ["", "A média balanceada usa recall médio por sujeito dentro de cada categoria e depois média das quatro categorias. Diferentemente de acurácia por aquisição, ela não dá peso duplo a bs003 dentro de cabelo. F1 macro usa classes com suporte verdadeiro, da matriz completa 47 × 47; as demais classes continuam candidatas válidas e previsões erradas contam como erros.", "",
             "## Reutilização e integridade", "",
             "Os 50 arquivos best.pt foram identificados por hash antes da inferência e permaneceram inalterados. Também foram conferidos os hashes dos parâmetros e buffers em memória antes e depois da matrícula/avaliação. Os embeddings das matrículas são novos dados derivados, não atualizações dos pesos. A média, o desvio e as posições são os originais dos checkpoints, estimados nos 58 sujeitos de treino.", "",
             f"Congelamento desta avaliação: `{provenance['frozen_at_utc']}` UTC. Configuração, fontes, protocolo e hashes estão em provenance.json e protocol_before_inference.md. model_immutability.json registra a verificação por modelo e semente.", "",
             "O clássico é indexado e usa FPFH L1 normalizados. Os k foram congelados na validação dos 58 sujeitos: **106 com registro e 50 sem registro**. O clipping reutiliza mean_n1 com ρ=0,5. Nenhuma dessas opções foi sintonizada nas 169 probes.", "",
             "## Limites da generalização", "",
             "Os sujeitos são inéditos para o aprendizado dos pesos e são cadastrados na galeria por uma aquisição neutra. Isso não é identificação de alguém sem matrícula nem rejeição de desconhecidos.", "",
             "No braço com registro, as galerias dos 47 sujeitos já contribuíram para a máscara global CP-ICP herdada dos 105 sujeitos. Assim, a novidade das identidades vale para os pesos da rede, mas não para toda a preparação dos dados. O braço sem registro não usa essa máscara de alinhamento, mantendo crop, landmarks e grid herdados.", "",
             "O acervo pertence aos experimentos clássicos já conhecidos. Este é um teste de transferência dos modelos congelados para identidades fora do treino, não uma validação em outra base. Não comparar diretamente os percentuais com os da antiga galeria de 58 pessoas como se populações, dificuldade e número de candidatos fossem iguais.", "",
             "## Gráficos e arquivos", "",
             "- [Acurácia por condição](figures/unseen_accuracy_by_condition.png)",
             "- [Agregado de 169 probes](figures/unseen_aggregate.png)",
             "- [Efeito pareado do registro](figures/unseen_registration_effect.png)", "",
             "Os gráficos também estão em SVG. summary_metrics.csv e metrics_by_seed.csv trazem F1, acurácia balanceada, top-5 e perda. category_mean_summary.csv inclui médias balanceadas por sujeito. predictions.csv tem uma linha por probe/modelo/braço/semente. bootstrap_intervals.csv contém intervalos de acurácia e diferenças entre modelos e braços.", "",
             "inputs/<braço>/ contém a galeria exportável, manifestos, cobertura, dados e as neutras não usadas. Nas pastas de cada modelo e semente estão as previsões, matrizes 47 × 47, relatórios por classe, embeddings da nova galeria e pesos locais para os candidatos verdadeiro, previsto e melhor impostor."]
    (output/"REPORT.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",required=True)
    args=parser.parse_args()
    generate_report(output_path(args.output_root))
