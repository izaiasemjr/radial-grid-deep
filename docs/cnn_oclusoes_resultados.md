# CNN treinada com neutras: resultados sob oclusão

Avaliação executada em **16/11/2026**, seguindo o
[protocolo planejado](protocolo_oclusoes_neutras.md). Foram reutilizados os dez
checkpoints selecionados nos experimentos neutros, cinco
[com registro](cnn_tres_canais.md) e cinco
[sem registro](cnn_tres_canais_sem_registro.md). **Nenhum modelo foi treinado,
selecionado ou ajustado com as oclusões.**

O resultado completo, com gráficos e tabelas por semente, está em
[REPORT.md](../data/results/BOSPHORUS/experiments/cnn3-neutral-trained-occlusions/REPORT.md).

Uma evolução posterior da arquitetura, com comparação local N0/N1 e controles,
foi [implementada e avaliada separadamente](rede_selecao_local_resultados.md).
Os números deste documento permanecem os da CNN original.

## Protocolo efetivamente executado

As classes continuam sendo as mesmas **58 identidades**. A CNN deve identificar
a pessoa quando recebe uma face com oclusão; não deve classificar o tipo de
oclusão. O treinamento original usou `N_N_0/1` e a seleção usou somente
`N_N_2`. O controle é `N_N_3`, já conhecido dos experimentos anteriores.

Por braço e semente, foram avaliadas **270 faces**:

- 58 neutras de controle;
- 58 `O_MOUTH_0`;
- 58 `O_EYE_0`;
- 39 `O_HAIR_0`;
- 57 `O_GLASSES_0`.

As fontes são os descritores `feature_extraction/sparse_15/descriptors` dos
experimentos `bosphorus-neutrals-occlusions` e
`bosphorus-neutrals-occlusions-no-registration`, ambos em `master-ufc`.
Nenhum arquivo de origem foi alterado e não houve nova extração de FPFH.

A representação permanece `3 × 106 × 11`, L1 por bloco de 11 bins. A média e
o desvio por canal são os **salvos no próprio checkpoint**, conferidos contra
as estatísticas das 116 faces neutras de treino. Nenhuma estatística foi
estimada com oclusões ou com lotes de teste.

As cinco sementes são `17, 29, 43, 71, 101` e todos os dez checkpoints foram
auditados e identificados por hash antes da inferência. Os resultados neutros
foram reproduzidos com as mesmas decisões dos experimentos históricos.

## Resultados principais

Acurácia top-1: média ± desvio padrão amostral entre sementes. Todas as sementes
usam as mesmas faces; o desvio não é um intervalo de generalização.

| Condição | Faces por semente | Com registro | Sem registro |
| --- | ---: | ---: | ---: |
| Neutra de controle | 58 | **94,48% ± 3,08 p.p.** | **75,17% ± 0,94 p.p.** |
| Boca | 58 | **17,93% ± 4,97 p.p.** | **21,72% ± 1,97 p.p.** |
| Olhos | 58 | **47,24% ± 1,97 p.p.** | **40,69% ± 5,26 p.p.** |
| Cabelo | 39 | **31,28% ± 3,80 p.p.** | **26,15% ± 4,21 p.p.** |
| Óculos | 57 | **67,02% ± 9,88 p.p.** | **65,26% ± 4,54 p.p.** |
| Todas as oclusões reunidas | 212 | **41,60% ± 3,68 p.p.** | **39,43% ± 2,72 p.p.** |

O agregado de 212 faces dá mais peso às categorias com mais amostras. Com peso
igual para cada uma das quatro categorias, a acurácia é **40,87% ± 3,48 p.p.**
com registro e **38,46% ± 2,80 p.p.** sem registro. O controle neutro não entra
nesses agregados de oclusão.

| Condição | F1 macro com registro | F1 macro sem registro |
| --- | ---: | ---: |
| Neutra | 0,9287 | 0,6931 |
| Boca | 0,1184 | 0,1520 |
| Olhos | 0,3849 | 0,3180 |
| Cabelo | 0,2812 | 0,2030 |
| Óculos | 0,5927 | 0,5725 |
| Oclusões reunidas | 0,4004 | 0,3707 |

F1 macro considera as classes com suporte verdadeiro na respectiva condição,
calculado a partir da matriz completa de 58 classes. Prever uma das classes
sem suporte continua contando como erro. O F1 sobre todas as 58 classes também
é exportado separadamente em `macro_f1_all_classes`. Top-5, entropia cruzada,
desvios de F1 e relatórios por identidade estão nos CSVs e JSONs.

![Métricas por condição](../data/results/BOSPHORUS/experiments/cnn3-neutral-trained-occlusions/figures/metrics_by_condition.png)

## Queda em relação ao controle neutro pareado

Para cabelo e óculos, o controle usa **somente os sujeitos presentes naquela
categoria**, em vez de comparar populações diferentes. Queda positiva indica
piora na face ocluída. A última coluna compara os dois sistemas nas mesmas faces.

| Condição | Queda com registro | Queda sem registro | Efeito do registro: com − sem |
| --- | ---: | ---: | ---: |
| Boca | 76,55 p.p. | 53,45 p.p. | −3,79 p.p. |
| Olhos | 47,24 p.p. | 34,48 p.p. | +6,55 p.p. |
| Cabelo | 63,08 p.p. | 49,74 p.p. | +5,13 p.p. |
| Óculos | 27,37 p.p. | 9,47 p.p. | +1,75 p.p. |

O ganho médio do registro nas 212 oclusões foi **2,17 pontos percentuais**, com
IC bootstrap pareado de 95% de **[−3,85; +8,54] p.p.**. Os intervalos de cada
categoria também incluem zero. Portanto, o ganho de 19,31 p.p. observado nas
neutras **não se reproduz com a mesma magnitude nas faces ocluídas**. As
estimativas atuais não permitem sustentar vantagem uniforme do registro nas
quatro condições. A média de boca favorece a versão sem registro, mas não
estabelece uma superioridade geral dessa versão.

Os intervalos usam **10.000 reamostragens por sujeito**, semente `20261107`,
mantendo juntas as condições, as cinco sementes e os dois braços. As sementes
são fixas; não foram reamostradas nem tratadas como novos sujeitos. Os
intervalos são condicionais ao acervo e não constituem testes de hipótese
ajustados para múltiplas comparações.

## Comparação dos mesmos 39 sujeitos

Na análise secundária, apenas os 39 sujeitos com todas as oclusões são
avaliados, mantendo as **58 classes de saída**. Há 39 controles neutros e 156
oclusões. Isso controla a composição entre categorias.

| Condição | Com registro | Sem registro |
| --- | ---: | ---: |
| Neutra | 94,36% ± 3,34 p.p. | 75,90% ± 2,92 p.p. |
| Boca | 16,41% ± 3,89 p.p. | 17,44% ± 2,15 p.p. |
| Olhos | 38,97% ± 2,81 p.p. | 40,00% ± 6,69 p.p. |
| Cabelo | 31,28% ± 3,80 p.p. | 26,15% ± 4,21 p.p. |
| Óculos | 66,15% ± 11,09 p.p. | 68,21% ± 6,69 p.p. |
| Oclusões reunidas | **38,21% ± 3,78 p.p.** | **37,95% ± 4,04 p.p.** |

O resultado de olhos muda ao restringir a população, reforçando a necessidade
de declarar quem foi avaliado. Não se deve atribuir toda diferença entre
categorias apenas ao tipo de oclusão quando elas têm sujeitos diferentes.

## Interpretação

A CNN treinada apenas com neutras apresenta **queda acentuada de desempenho
nas condições ocluídas**, sobretudo em boca. Ela conserva alguma capacidade
de identificar pessoas nessas condições, mas o resultado neutro elevado não
garante robustez às oclusões. Óculos teve a maior acurácia entre as categorias
ocluídas nas duas populações avaliadas.

Esse resultado não identifica sozinho a origem das falhas: uma oclusão pode
alterar o registro, a região amostrada pelo grid, a geometria local e o FPFH,
além da distribuição recebida pela CNN. A rede atual não recebe máscara de
visibilidade nem foi treinada para ignorar regiões ocluídas. A comparação
neutra/oclusão usa capturas reais distintas, não versões controladas da mesma
captura. Não se conclui daqui que as regiões de boca sejam universalmente as
mais discriminantes para reconhecimento facial.

A inferência continua fechada: todas as faces pertencem a pessoas conhecidas
do treino. O protocolo não mede identidades desconhecidas ou rejeição de
impostores. No braço com registro permanece a máscara global CP-ICP construída
com as neutras `N_N_0` dos 105 sujeitos. As oclusões agora são testes observados;
ajustes futuros motivados por esses resultados exigem avaliação independente
ou um novo desenho experimental explicitamente separado.

## Artefatos e reprodução

Pasta única da extensão, sem substituir os resultados neutros:

```text
data/results/BOSPHORUS/experiments/cnn3-neutral-trained-occlusions/
  REPORT.md, summary.json, run.json, config.json, provenance.json
  protocol_at_freeze.md, classes.json, common_subjects.json
  summary_metrics.csv, metrics_by_seed.csv, predictions.csv
  paired_summary.csv, paired_metrics_by_seed.csv
  bootstrap_intervals.csv
  category_mean_summary.csv, category_means_by_seed.csv
  validation.json
  figures/                     # PNG e SVG
  registered/, unregistered/
    dataset.npz                # 444 aquisições, com condições e papéis explícitos
    manifest.csv               # 116 treino, 58 validação, 270 teste
    inventory.csv              # todos os 680 descritores da origem
    coverage.csv, classes.json, normalization.npz, source-context.json
    seed_<n>/
      predictions.csv/.npz
      metrics.csv/.json
      <subconjunto>_<condição>_classification_report.csv
      <subconjunto>_<condição>_confusion.csv
```

`predictions.csv` tem **2.700 linhas de previsão**: 270 faces × 5 sementes × 2
braços. Isso não corresponde a 2.700 faces independentes. Cada matriz mantém
58 linhas verdadeiras e 58 colunas preditas, com a ordem em `classes.json`.

O executável novo é separado do treinador neutro; os códigos de treinamento
e os dez checkpoints existentes foram preservados. A configuração é
[`cnn_occlusion_evaluation.json`](../configs/deep_learning/cnn_occlusion_evaluation.json).

Comandos a partir de `radial-grid-deep`:

```bash
# Auditar fontes, partições, checkpoints e normalização sem calcular previsões:
.venv/bin/python src/deep_learning/evaluate_occlusions.py --dry-run

# Repetir a avaliação dos mesmos checkpoints, preservando a execução existente:
.venv/bin/python src/deep_learning/evaluate_occlusions.py \
  --output-root data/results/BOSPHORUS/experiments/cnn3-neutral-trained-occlusions-repeat

# Recriar somente gráficos e relatório com resultados persistidos:
.venv/bin/python src/deep_learning/occlusion_plots.py \
  --output-root data/results/BOSPHORUS/experiments/cnn3-neutral-trained-occlusions
```

Os **18 testes passaram**, incluindo métricas com classes sem suporte,
controle neutro pareado, análise dos sujeitos comuns, preservação da
normalização e bootstrap pareado reprodutível. A conferência independente das
previsões verificou as 120 linhas de métricas por semente/subconjunto/condição,
suas 120 matrizes de confusão, acurácias, F1, top-5 e entropia cruzada. Os
gráficos principais foram inspecionados visualmente. `run.json` registra
status `complete`, dez checkpoints reutilizados e todas as entradas inalteradas.
