# CNN de três canais: influência do registro

Experimento executado em **07/11/2026**, preservando a
[execução original com registro](cnn_tres_canais.md). Este experimento usa
somente faces neutras; a extensão com oclusões seguiu
[outro protocolo](protocolo_oclusoes_neutras.md) e foi executada em 16/11/2026,
com [resultados documentados separadamente](cnn_oclusoes_resultados.md).

## Pergunta e comparação

Qual é o desempenho da abordagem híbrida FPFH + CNN quando se remove o registro
das nuvens tanto do treinamento quanto da avaliação?

Foram treinados cinco novos modelos com descritores da origem sem registro.
A comparação é entre **dois sistemas treinados separadamente**: treino/teste
com registro versus treino/teste sem registro. Não é uma avaliação de um modelo
treinado com registro e depois aplicado a entradas sem registro.

| Controle | Regra mantida |
| --- | --- |
| Identidades | Mesmos 58 sujeitos com exatamente quatro neutras |
| Treino | Mesmas 116 faces `N_N_0`, `N_N_1` |
| Validação | Mesmas 58 faces `N_N_2` |
| Teste | Mesmas 58 faces `N_N_3` |
| Sementes | `17, 29, 43, 71, 101` |
| Representação | FPFH, L1 por bloco, tensor `3 × 106 × 11` |
| Rede | Mesma CNN com LeakyReLU, 52.026 parâmetros |
| Otimizador e regularização | Mesmos AdamW, learning rate, weight decay e dropout |
| Seleção | Menor entropia cruzada de validação, mesma tolerância e parada |

Cada braço calcula sua própria média e desvio padrão por canal **somente nas
respectivas 116 faces de treino**. Igualar a regra de normalização não significa
reutilizar os valores numéricos ajustados na origem com registro.

Todos os cinco checkpoints novos foram selecionados antes de calcular qualquer
previsão de teste. Não houve alteração de hiperparâmetros após observar o teste.
Não se juntou validação ao treino após a seleção. O braço com registro é a
execução histórica de 29/10/2026, não uma nova execução.

## Origem e verificação da ausência de registro

Origem dos descritores, usada somente para leitura:

```text
../master-ufc/data/results/BOSPHORUS/experiments/
  bosphorus-neutrals-occlusions-no-registration/
    feature_extraction/sparse_15/descriptors/
```

O contexto de origem registra `registration.mode: none`. O relatório da etapa
de registro registra **680 ações `bypassed`, nenhuma falha**: as nuvens
pré-processadas são copiadas e a transformação salva é a identidade. Para as
**232 faces selecionadas pela CNN**, também se verificou diretamente que os
bytes das nuvens em `preprocessing/clouds` e `registration/registrations`
coincidem e que todas as matrizes são identidade `4 × 4`.
As nuvens pré-processadas dessas 232 faces também são idênticas em bytes entre
as duas origens, antes de aplicar ou desviar do registro.

Os contextos de origem mantêm os mesmos parâmetros de remoção de outliers
(`5/10`), voxel (`2`), recorte (`80`, landmark `13`), keypoints
(`sparse_15_11_11_6`), normais (`10`) e FPFH (`25`). O braço sem registro omite
a construção da máscara de referência e desvia da aplicação do alinhamento.
O nome da origem inclui oclusões, mas esta conversão selecionou apenas `N_N`.

O recorte orientado por landmark e o grid radial em torno do nariz continuam
presentes. Portanto, **sem registro significa sem o alinhamento da etapa de
registro**, e não ausência de toda referência geométrica ou avaliação com poses
artificialmente perturbadas.

O conversor validou **299 faces neutras de 105 pessoas**, com os mesmos IDs da
exportação registrada. A seleção produziu as mesmas 232 faces, classes e
partições do experimento original. Os descritores não são cópias da condição
registrada: nenhuma das 299 faces tem tensor L1 exatamente igual entre os
braços. A diferença absoluta média dos elementos desses tensores é `0,021056`
e a máxima é `0,776614`; esses números apenas descrevem a mudança da entrada.

Os descritores FPFH não foram recalculados e nenhum arquivo em `master-ufc` foi
alterado.

## Resultados

Diferença na última coluna: **sem registro menos com registro**, em pontos
percentuais. Cada linha compara a mesma semente e as mesmas 58 faces de teste.

| Semente | Época sem registro | Acertos com registro | Acertos sem registro | Acurácia com registro | Acurácia sem registro | Diferença |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 82 | 52/58 | 43/58 | 89,66% | 74,14% | −15,52 p.p. |
| 29 | 78 | 54/58 | 44/58 | 93,10% | 75,86% | −17,24 p.p. |
| 43 | 87 | 56/58 | 44/58 | 96,55% | 75,86% | −20,69 p.p. |
| 71 | 98 | 56/58 | 43/58 | 96,55% | 74,14% | −22,41 p.p. |
| 101 | 91 | 56/58 | 44/58 | 96,55% | 75,86% | −20,69 p.p. |

| Métrica de teste | Com registro | Sem registro |
| --- | ---: | ---: |
| Acurácia top-1 | 94,48% ± 3,08 p.p. | **75,17% ± 0,94 p.p.** |
| F1 macro | 0,9287 ± 0,0367 | **0,6931 ± 0,0146** |
| Acurácia top-5 | 99,31% ± 1,54 p.p. | 87,93% ± 1,22 p.p. |
| Entropia cruzada | 0,2003 ± 0,1076 | 1,5870 ± 0,1366 |

Os valores após `±` são desvios padrão amostrais entre sementes. A diferença
pareada de acurácia é **−19,31 ± 2,83 pontos percentuais**. O desvio da diferença
é calculado sobre as cinco diferenças pareadas, não pela subtração dos desvios
dos dois braços. A média de acertos caiu de 54,8 para 43,6 sobre as mesmas 58
faces: 11,2 acertos a menos por execução, em média.

A análise pareada preserva a informação sobre quais faces mudaram:

| Semente | Ambos acertam | Só com registro acerta | Só sem registro acerta | Ambos erram |
| --- | ---: | ---: | ---: | ---: |
| 17 | 39 | 13 | 4 | 2 |
| 29 | 41 | 13 | 3 | 1 |
| 43 | 43 | 13 | 1 | 1 |
| 71 | 42 | 14 | 1 | 1 |
| 101 | 43 | 13 | 1 | 1 |

![Comparação de acurácia e F1 por semente](../data/results/BOSPHORUS/experiments/cnn3-registration-comparison/registration_comparison.png)

## Interpretação e limites

Neste split, com esta arquitetura e regra de seleção, **incluir o registro
melhorou a classificação em todas as cinco sementes**. Isso fornece evidência
de que o registro influencia a abordagem híbrida nas condições avaliadas.

Sem registro, os checkpoints chegam a 100% de acurácia de treino em quatro
sementes e 98,28% na outra, enquanto a validação fica entre 62,07% e 70,69%.
Esse descompasso é compatível com sobreajuste e menor transferência entre
aquisições. A variação menor entre sementes no teste sem registro não significa
desempenho melhor: todas ficaram próximas de 75%.

Uma explicação geométrica possível é que, sem alinhamento, uma mesma posição
do grid passe a amostrar regiões diferentes entre aquisições. O grid herdado
é construído no plano XY em torno do nariz e associa posições a pontos da
nuvem. Essa é uma hipótese para a perda de correspondência espacial; este
experimento não separa os efeitos de registro, amostragem dos keypoints,
vizinhanças FPFH e aprendizagem da CNN. A invariância de um descritor local
não garante invariância de toda a representação ordenada.

As conclusões se limitam a **58 identidades conhecidas, uma aquisição neutra de
teste por pessoa e uma partição fixa**. As cinco sementes repetem as mesmas
faces; não são 290 observações independentes e seus desvios não são intervalos
de generalização. Os testes já observados não devem orientar ajustes que depois
sejam apresentados como nova avaliação independente sobre as mesmas faces.

No braço registrado permanece a máscara global CP-ICP construída com `N_N_0`
dos 105 sujeitos, incluindo os 47 fora desta CNN. A comparação avalia a pipeline
herdada com e sem registro; não avalia uma máscara reconstruída apenas com os
58 sujeitos, identidades desconhecidas ou robustez a oclusões. Os resultados
não demonstram que o registro seria indispensável a qualquer arquitetura: não
foi realizada busca específica de modelos para compensar sua ausência.

## Artefatos e reprodução

Todos os caminhos abaixo são relativos a `radial-grid-deep`:

[Relatório completo da execução sem registro](../data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3-no-registration/REPORT.md).

```text
configs/deep_learning/cnn_three_channel_no_registration.json
data/results/BOSPHORUS/experiments/
  bosphorus-neutrals-no-registration-sparse15-reused/feature_images/
    dataset.npz, manifest.csv, summary.json, source-context.json
    arrays/, previews/, labels.json, row_layout.json
  bosphorus-neutrals-four-cnn3-no-registration/
    REPORT.md, config.json, provenance.json, run.json, summary.json
    split_manifest.csv, excluded_subjects.csv, normalization.npz
    metrics_by_seed.csv, classes.json, feature-source-context.json
    seed_<n>/best.pt, history.csv, training.json, metrics.json
    seed_<n>/predictions.csv, predictions.npz, *_confusion.csv
    figures/
  cnn3-registration-comparison/
    summary.json, metrics_by_seed.csv, paired_test_predictions.csv
    registration_comparison.png, registration_comparison.svg
```

O relatório automático foi ajustado para usar a limitação registrada na
proveniência de cada execução, evitando atribuir CP-ICP à execução sem registro.
Essa alteração não modifica treino, seleção ou inferência. As configurações de
modelo, protocolo e treinamento são idênticas entre os braços; o script de
comparação verifica isso, além de classes, IDs, partições, sementes, versão do
modelo, ambiente e hashes dos datasets usados no treinamento.

Conversão, já realizada; para repetir, escolher uma nova pasta de saída:

```bash
.venv/bin/python src/feature_images/run_feature_images.py \
  --descriptor-root ../master-ufc/data/results/BOSPHORUS/experiments/bosphorus-neutrals-occlusions-no-registration/feature_extraction/sparse_15/descriptors \
  --output-root data/results/BOSPHORUS/experiments/bosphorus-neutrals-no-registration-sparse15-reused/feature_images
```

Verificar o protocolo e repetir o treino preservando os resultados existentes:

```bash
.venv/bin/python src/deep_learning/run_cnn.py \
  --config configs/deep_learning/cnn_three_channel_no_registration.json --dry-run

.venv/bin/python src/deep_learning/run_cnn.py \
  --config configs/deep_learning/cnn_three_channel_no_registration.json \
  --output-root data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3-no-registration-repeat
```

Recriar somente a comparação com as métricas e previsões persistidas:

```bash
.venv/bin/python scripts/compare_cnn_registration.py
```

Os **13 testes existentes passaram**. Os cinco treinamentos terminaram com
status `complete`; as métricas foram conferidas contra as previsões por face.
O gráfico comparativo foi inspecionado visualmente. Resultados e dados são
locais e ignorados pelo Git, conforme a política existente do projeto.
