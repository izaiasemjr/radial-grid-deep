"""Scientific figures and a Portuguese report for the fixed N0/N1 matcher study."""
from __future__ import annotations

import argparse
from pathlib import Path
import os

import numpy as np

from local_data import read_csv
from occlusion_protocol import CONDITIONS, read_json
from protocol import ROOT, output_path

os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"data/.cache/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES={"cnn_historical":"CNN histórica","cnn_n1":"CNN + corrupções (C1)","mean_n0":"Local uniforme N0",
       "mean_n1":"Local uniforme N1","utility_n0":"Local N0: utilidade","utility_n1":"Local N1: utilidade",
       "reliability_n1":"Local N1: confiabilidade × utilidade","classical_all":"FPFH L1: todos",
       "classical_selected_k":"FPFH L1: k pela validação","mean_n1_clipped":"Encoder N1 + min(d,ρ)"}
COND={"N_N":"Neutra","O_MOUTH":"Boca","O_EYE":"Olhos","O_HAIR":"Cabelo","O_GLASSES":"Óculos","O_ALL":"Oclusões reunidas","O_CATEGORY_MEAN":"Média das quatro categorias"}
ARM={"registered":"Com registro","unregistered":"Sem registro"}
MAIN=("cnn_historical","cnn_n1","mean_n0","mean_n1","utility_n0","utility_n1","reliability_n1","classical_selected_k","mean_n1_clipped")


def generate_report(suite):
    output=suite/"evaluation"
    summary=read_json(output/"summary.json")
    config=read_json(suite/"config.json")
    frozen=read_json(suite/"frozen_checkpoints.json")
    metrics={(r["arm"],r["variant"],r["scope"],r["condition"]):r for r in summary["metrics"]}
    category={(r["arm"],r["variant"],r["scope"]):r for r in summary["category_means"]}
    comparisons={(r["arm"],r["model"],r["baseline"],r["condition"]):r for r in summary["comparisons"]}
    figures=suite/"figures";figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})

    def save(fig,name):
        for ext in ("png","svg"):
            fig.savefig(figures/f"{name}.{ext}",dpi=200,bbox_inches="tight")
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(17,6),layout="constrained")
    displayed=("cnn_historical","cnn_n1","utility_n0","utility_n1","reliability_n1")
    colors=plt.get_cmap("tab10")(np.arange(len(displayed)))
    for ax,arm in zip(axes,ARM):
        for vi,(variant,color) in enumerate(zip(displayed,colors)):
            rows=[metrics[arm,variant,"all_available",c] for c in CONDITIONS]
            x=np.arange(5)+(vi-2)*.15
            ax.bar(x,[r["accuracy_mean"]*100 for r in rows],.15,yerr=[r["accuracy_std"]*100 for r in rows],capsize=2,color=color,label=NAMES[variant])
        ax.set(title=ARM[arm],xticks=np.arange(5),xticklabels=[COND[c] for c in CONDITIONS],ylabel="Acurácia (%)",ylim=(0,106))
        ax.grid(axis="y",alpha=.2)
    axes[0].legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2)
    fig.suptitle("Treino a partir de neutras · média ± DP de cinco sementes · mesmas faces de teste")
    save(fig,"accuracy_by_condition")

    fig,axes=plt.subplots(1,2,figsize=(14,6),layout="constrained")
    labels=[NAMES[v] for v in MAIN]
    for ax,arm in zip(axes,ARM):
        values=[category[arm,v,"all_available"] for v in MAIN]
        ax.barh(np.arange(len(MAIN)),[r["accuracy_mean"]*100 for r in values],xerr=[r["accuracy_std"]*100 for r in values],color="#3F7AA2",capsize=3)
        ax.set(yticks=np.arange(len(MAIN)),yticklabels=labels,xlim=(0,100),xlabel="Média das quatro acurácias de oclusão (%)",title=ARM[arm])
        ax.invert_yaxis();ax.grid(axis="x",alpha=.2)
    fig.suptitle("Cada categoria tem peso igual; não é o agregado de 212 faces")
    save(fig,"occlusion_category_mean")

    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for ax,arm in zip(axes,ARM):
        rows=[comparisons[arm,"reliability_n1","cnn_n1",c] for c in (*CONDITIONS,"O_CATEGORY_MEAN")]
        x=np.arange(len(rows));ax.scatter(x,[r["difference_pp"] for r in rows],color="#34754A")
        ax.vlines(x,[r["lower_pp"] for r in rows],[r["upper_pp"] for r in rows],color="#34754A")
        ax.axhline(0,color="gray",linewidth=1)
        ax.set(xticks=x,xticklabels=[COND[c] if c!="O_CATEGORY_MEAN" else "Média\noclusões" for c in (*CONDITIONS,"O_CATEGORY_MEAN")],ylabel="Local N1 completo − CNN N1 (p.p.)",title=ARM[arm])
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Diferenças pareadas · IC bootstrap 95% por sujeito · sementes mantidas juntas")
    save(fig,"paired_gain_vs_augmented_cnn")

    # Curves expose the criterion that selected the checkpoints, without test curves.
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained")
    for ax,arm in zip(axes,ARM):
        for variant in ("cnn_n1","utility_n0","reliability_n1"):
            history=read_csv(suite/arm/variant/"seed_17/history.csv")
            selected=read_json(suite/arm/variant/"seed_17/training.json")["best_epoch"]
            ax.plot([int(r["epoch"]) for r in history],[float(r["validation_criterion"]) for r in history],label=NAMES[variant])
            ax.scatter(selected,float(history[selected-1]["validation_criterion"]),s=30)
        ax.set(title=ARM[arm],xlabel="Época",ylabel="Critério de validação (CE)");ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle("Semente 17 · N0 seleciona CE intacta; N1 seleciona média CE intacta/sintética")
    save(fig,"validation_learning_curves")

    # Predefined example: first subject in the common subset, not a chosen success/error.
    subject=read_json(suite/"common_subjects.json")[0]
    for arm in ARM:
        fig,axes=plt.subplots(2,5,figsize=(17,7),layout="constrained")
        with np.load(suite/"inputs"/arm/"training.npz",allow_pickle=False) as training:
            position=training["positions"][:,:2]
        for ri,variant in enumerate(("utility_n0","reliability_n1")):
            prediction=read_csv(output/arm/variant/"seed_17/predictions.csv")
            with np.load(output/arm/variant/"seed_17/local_weights.npz",allow_pickle=False) as weights:
                lookup={str(value):i for i,value in enumerate(weights["sample_ids"])}
                for ci,condition in enumerate(CONDITIONS):
                    row=next(r for r in prediction if r["subject"]==subject and r["condition"]==condition)
                    values=weights["weight"][lookup[row["sample_id"]],0]
                    ax=axes[ri,ci]
                    scatter=ax.scatter(position[:,0],position[:,1],c=values,vmin=0,vmax=1,cmap="viridis",s=24)
                    ax.set(title=f"{COND[condition]} · predita {row['predicted_subject']}",aspect="equal",xticks=[],yticks=[])
                    if ci==0:
                        ax.set_ylabel("N0 utilidade" if ri==0 else "N1 r × a")
        fig.colorbar(scatter,ax=axes.ravel().tolist(),shrink=.65,label="Peso para a comparação com o candidato verdadeiro")
        fig.suptitle(f"{ARM[arm]} · probe {subject} · semente 17 · posições nominais do grid, não máscara física")
        save(fig,f"nominal_weights_{arm}")

    def percentage(r):
        return f"{r['accuracy_mean']*100:.2f}% ± {r['accuracy_std']*100:.2f}"

    text=["# Identificação por seleção local: execução N0/N1", "",
          "Estudo de desenvolvimento executado em 16/11/2026. As oclusões reais já eram conhecidas antes deste desenho; os resultados não constituem validação externa independente.", "",
          "Foram treinados **60 modelos**: seis variantes × cinco sementes × dois braços de registro. Nenhuma oclusão real participou de gradientes, normalização, galeria ou seleção. Todos os 60 checkpoints foram congelados antes de qualquer previsão real desta bateria.", "",
          "## Resultados principais", "",
          "Acurácia média ± desvio padrão amostral entre sementes, em pontos percentuais. Neutra/boca/olhos: 58 faces; cabelo: 39; óculos: 57. A coluna final dá peso igual às quatro oclusões, enquanto O_ALL reúne 212 faces.", ""]
    for arm in ARM:
        text += [f"### {ARM[arm]}","","| Modelo | Neutra | Boca | Olhos | Cabelo | Óculos | O_ALL | Média categorias |","| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for variant in MAIN:
            vals=[percentage(metrics[arm,variant,"all_available",c]) for c in (*CONDITIONS,"O_ALL")]
            text.append(f"| {NAMES[variant]} | "+" | ".join(vals+[percentage(category[arm,variant,"all_available"])])+" |")
        text.append("")
    prediction_rows=read_csv(output/"predictions.csv")
    indexed_predictions={(r["arm"],r["variant"],r["seed"],r["sample_id"]):r for r in prediction_rows}
    text += ["## Leitura dos resultados desta execução","",
             "O ganho frente à CNN precisa ser interpretado junto aos controles locais. Melhorar a identificação não comprova, sozinho, que o gate aprendeu a rejeitar regiões ocluídas.",""]
    for arm in ARM:
        n0=[r for r in prediction_rows if r["arm"]==arm and r["variant"]=="utility_n0"]
        changed=sum(indexed_predictions[arm,"utility_n0_uniform",r["seed"],r["sample_id"]]["predicted_class"]!=r["predicted_class"] for r in n0)
        original=category[arm,"reliability_n1","all_available"]["accuracy_mean"]*100
        uniform=category[arm,"reliability_n1_uniform","all_available"]["accuracy_mean"]*100
        mean=metrics[arm,"mean_n1","all_available","O_ALL"]["accuracy_mean"]*100
        full=metrics[arm,"reliability_n1","all_available","O_ALL"]["accuracy_mean"]*100
        clipped=metrics[arm,"mean_n1_clipped","all_available","O_ALL"]["accuracy_mean"]*100
        text.append(f"- **{ARM[arm]}:** substituir os pesos N0 por uniformes mudou {changed}/{len(n0)} decisões. No N1 completo, a mesma intervenção reduziu a média das categorias de {original:.2f}% para {uniform:.2f}%. Nas 212 oclusões, o encoder uniforme N1 teve {mean:.2f}%, o N1 completo {full:.2f}% e o clipping fixo {clipped:.2f}%.")
    text += ["","Essas intervenções medem o papel dos pesos no encoder já treinado. A comparação com encoders treinados sem gate é outra pergunta e não deve ser omitida. Consulte a documentação em docs/rede_selecao_local_resultados.md para a interpretação da hipótese e suas limitações.",""]
    text += ["","## Hipóteses e controles pareados","",
             "Estimativa de diferença na média das quatro categorias, em p.p., com IC bootstrap pareado de 95%. Dez mil reamostragens por sujeito, semente 20261107; condições e cinco sementes permanecem juntas. São intervalos exploratórios, sem ajuste por múltiplas comparações.","",
             "| Braço | Comparação | Diferença [IC 95%] |","| --- | --- | ---: |"]
    for arm in ARM:
        for model,baseline in (("utility_n0","cnn_historical"),("reliability_n1","cnn_historical"),("reliability_n1","cnn_n1"),("reliability_n1","utility_n1"),("utility_n1","utility_n0"),("reliability_n1","classical_selected_k"),("reliability_n1","mean_n1_clipped")):
            row=comparisons[arm,model,baseline,"O_CATEGORY_MEAN"]
            text.append(f"| {ARM[arm]} | {NAMES[model]} − {NAMES[baseline]} | {row['difference_pp']:+.2f} [{row['lower_pp']:+.2f}; {row['upper_pp']:+.2f}] |")
    text += ["","A meta anterior ao teste era ganhar pelo menos 5 p.p. na média das oclusões e perder no máximo 2 p.p. nas neutras frente à CNN histórica, além de verificar a comparação com CNN N1:","",
             "| Braço | N1 completo: ganho oclusões | Diferença neutra | Meta histórica cumprida? |","| --- | ---: | ---: | --- |"]
    for arm in ARM:
        gain=100*(category[arm,"reliability_n1","all_available"]["accuracy_mean"]-category[arm,"cnn_historical","all_available"]["accuracy_mean"])
        neutral=100*(metrics[arm,"reliability_n1","all_available","N_N"]["accuracy_mean"]-metrics[arm,"cnn_historical","all_available","N_N"]["accuracy_mean"])
        text.append(f"| {ARM[arm]} | {gain:+.2f} p.p. | {neutral:+.2f} p.p. | {'Sim' if gain>=5 and neutral>=-2 else 'Não'} |")
    text += ["","## Mesmos 39 sujeitos com todas as oclusões","",
             "Mantêm-se as 58 identidades candidatas. O agregado tem 156 oclusões e há 39 controles neutros. Como cada categoria tem 39 faces, seu peso é igual.","",
             "| Braço | Modelo | Neutra | Oclusões reunidas |","| --- | --- | ---: | ---: |"]
    for arm in ARM:
        for variant in ("cnn_historical","cnn_n1","utility_n0","utility_n1","reliability_n1","classical_selected_k"):
            text.append(f"| {ARM[arm]} | {NAMES[variant]} | {percentage(metrics[arm,variant,'common_subjects','N_N'])} | {percentage(metrics[arm,variant,'common_subjects','O_ALL'])} |")
    text += ["","## Intervenções sobre os pesos","",
             "Estas intervenções usam os MESMOS pesos treinados do encoder e os MESMOS checkpoints, sem novo treinamento. Uniforme substitui os pesos por um; permutada inverte a ordem dos 106 pesos sem mudar os descritores. Uma diferença mede sensibilidade à intervenção, não prova segmentação física.","",
             "| Braço | Modelo | Original: média categorias | Pesos uniformes | Pesos permutados |","| --- | --- | ---: | ---: | ---: |"]
    for arm in ARM:
        for variant in ("utility_n0","reliability_n1"):
            text.append(f"| {ARM[arm]} | {NAMES[variant]} | {percentage(category[arm,variant,'all_available'])} | {percentage(category[arm,variant+'_uniform','all_available'])} | {percentage(category[arm,variant+'_permuted','all_available'])} |")
    text += ["","## Diagnóstico da confiabilidade em corrupções conhecidas","",
             "Semente representativa 17. O diagnóstico usa somente as neutras N_N_2 corrompidas artificialmente; o tipo de corrupção é o alvo, não uma anotação de oclusão física real.","",
             "| Braço | AUROC de corrupção | r nas posições intactas | r nas posições corrompidas |","| --- | ---: | ---: | ---: |"]
    for arm in ARM:
        diag=read_json(output/arm/"reliability_n1/seed_17/validation_gate_diagnostics.json")
        text.append(f"| {ARM[arm]} | {diag['synthetic_corruption_auroc_true_candidate']:.4f} | {diag['reliability_intact_mean']:.4f} | {diag['reliability_corrupted_mean']:.4f} |")
    text += ["","## Como interpretar a bateria","",
             "- N0 usa neutras intactas; a rede aprende utilidade, com confiabilidade fixada em um. N1 usa vistas intactas e contaminações derivadas exclusivamente das neutras de treino.",
             "- Comparar N1 completo à CNN N1 controla a política de corrupções e seleção. Comparar N1 completo à utilidade N1 investiga o acréscimo da supervisão de confiabilidade.",
             "- Local uniforme N1 e clipping usam o mesmo tipo de encoder. O controle min(d,ρ) reutiliza o checkpoint do encoder treinado com média uniforme, sem seleção própria por testes.",
             "- O clássico reportado aqui é matching INDEXADO de FPFH L1 normalizados. O k é escolhido por validação intacta/sintética, com desempate pelo menor k. Não é o melhor k observado no teste nem o protocolo clássico de 105 sujeitos.",
             "- O clássico é determinístico e suas previsões são repetidas para o pareamento das cinco sementes; DP zero não representa cinco treinamentos independentes.",
             "- F1 macro usa classes com suporte verdadeiro, calculado da matriz completa de 58 classes; F1 sobre todas as classes também está nos CSVs.",
             "- A referência histórica CNN usava batch 16 e seleção apenas neutra. Os treinamentos novos usam batch 8, inclusive a CNN N1, e N1 seleciona pela CE média de neutras intactas/sintéticas. A referência histórica não isola essas diferenças.",
             "- Os dois braços têm normalizações próprias, estimadas somente em N_N_0/1. Sem registro continua havendo crop por landmark e grid radial; com registro permanece a máscara CP-ICP herdada das 105 galerias.","",
             "## Configuração implementada","",
             "Local: MLP 36→64→32 com LayerNorm por token e L2; comparação indexada; entradas do gate de 68 dimensões. N0/utilidade: gate 68→32→1; N1 completo: 68→32→2, r×a. Agregação média de w*d+(1-w)*0,5, logits negativos divididos por 0,1. Uniforme: 4.640 parâmetros; utilidade: 6.881; completo: 6.914; CNN: 52.026.","",
             "Treino usa aquisições opostas no par positivo, N_N_0 contra N_N_1 e vice-versa; oito probes contra as 58 galerias por lote. Galeria de validação/teste: uma N_N_0 por candidato. Não existem parâmetros livres por identidade no matcher.","",
             "A loss N1 é a média de CE limpa e CE de uma vista amostrada pelo gerador; o gerador produz 50% vistas intactas, 35% disco e 15% posições independentes. Portanto, considerando as duas parcelas da loss, a exposição média a vistas intactas é de 75%. Frações alteradas 10/25/40%, mistura de outro sujeito do treino com η entre 0,6 e 1. A máscara não entra no forward. O N1 completo acrescenta 0,5 vezes a BCE de confiabilidade balanceada e supervisionada em genuínos e impostores.","",
             "Validação N1: 0,5 CE de N_N_2 intacta + 0,5 CE de nove corrupções fixas por face (disco, faixa e independente × três frações). N0 usa apenas CE intacta. Não houve busca posterior em ρ, temperatura ou coeficientes usando testes.","",
             "AdamW LR 0,001, weight decay 0,001, até 400 épocas, parada 60, scheduler paciência 15/fator 0,5, mínimo 1e-5. CPU: quatro processos de treinamento, quatro threads por processo; a mudança de paralelismo frente aos experimentos anteriores foi definida antes desta bateria.","",
             f"Todos os checkpoints foram congelados em `{frozen['frozen_at_utc']}` UTC, antes dos novos testes. `provenance.json` registra configuração, fontes, hashes e ambiente; `evaluation/provenance.json` registra o início da avaliação e as referências históricas.","",
             "## Gráficos e dados","",
             "- [Acurácia por condição](figures/accuracy_by_condition.png)",
             "- [Média das categorias e controles](figures/occlusion_category_mean.png)",
             "- [Diferenças frente à CNN com augmentation](figures/paired_gain_vs_augmented_cnn.png)",
             "- [Curvas de validação e seleção](figures/validation_learning_curves.png)","",
             "- [Pesos no grid nominal: com registro](figures/nominal_weights_registered.png)",
             "- [Pesos no grid nominal: sem registro](figures/nominal_weights_unregistered.png)","",
             "`evaluation/summary_metrics.csv`, `metrics_by_seed.csv`, `category_mean_summary.csv` e `predictions.csv` trazem as métricas e previsões. `model_comparison_bootstrap.csv` traz as diferenças por sujeito; `registration_paired_by_seed.csv` traz o efeito do registro com controles neutros pareados. Relatórios por classe e matrizes estão nas pastas de modelo/semente.","",
             "Os arquivos `local_weights.npz` contêm d,r,a,w para os candidatos verdadeiro, previsto e melhor impostor. A semente 17 também exporta pesos para todos os candidatos. `gate_diagnostics.csv` registra massa, n_eff, entropia e médias; nenhum desses números é área facial visível ou um k escolhido.","",
             "`inputs/<braço>/training.npz` contém somente N_N_0/1 e N_N_2; `test.npz` é separado e só é lido após o congelamento global. `validation_corruptions.csv` rastreia os doadores e máscaras. Cada modelo N1 salva `augmentation_trace.npz` para rastrear todas as transformações de treino.","",
             "As conclusões se limitam às identidades conhecidas e ao acervo de desenvolvimento. O modelo não reconstrói partes ausentes, não rejeita desconhecidos e não demonstra robustez universal a poses, intensidades de oclusão ou novas bases."]
    (suite/"REPORT.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root",required=True)
    args=parser.parse_args()
    generate_report(output_path(args.output_root))
