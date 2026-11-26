# CNN de três canais para sujeitos com quatro neutras

Implementação e execução realizadas em 29/10/2026. Todo código, ambiente e
resultado estão em `radial-grid-deep`; `master-ufc` é uma origem de dados
preservada. A extração clássica não foi reexecutada neste experimento.

Extensões: [comparação executada sem registro](cnn_tres_canais_sem_registro.md)
e [avaliação executada de oclusões com treino neutro](cnn_oclusoes_resultados.md).

## Protocolo implementado

O carregador seleciona somente identidades com exatamente as quatro aquisições
neutras `N_N_0`, `N_N_1`, `N_N_2`, `N_N_3`. São **58 sujeitos e 232 faces**.
Os outros 47 sujeitos são registrados em `excluded_subjects.csv`.

| Partição | Aquisições por pessoa | Faces | Finalidade |
| --- | --- | ---: | --- |
| Treino | `N_N_0`, `N_N_1` | 116 | Gradientes e estatísticas de normalização |
| Validação | `N_N_2` | 58 | Scheduler, parada e seleção de checkpoint |
| Teste | `N_N_3` | 58 | Avaliação final dos modelos selecionados |

É **classificação multiclasse fechada**: as mesmas 58 identidades estão nas
três partições, mas suas aquisições são disjuntas. Isso mede classificação de
novas aquisições de pessoas conhecidas. Não mede generalização para pessoas
desconhecidas nem verificação de pares.

O programa valida metadados, IDs únicos, as quatro aquisições, correspondência
dos canais ao FPFH bruto, valores finitos e ausência de tensores exatamente
duplicados entre as faces selecionadas. As classes são remapeadas para `0..57`.
`split_manifest.csv` registra a associação por face, inclusive o índice no
dataset de origem e o hash do tensor. Os antigos papéis `gallery/probe` não
determinam estas partições.

## Entrada, normalização e arquitetura

Entrada original: `dataset.npz` produzido na etapa de atributos, contendo
`X_three_channel` em `float32`, forma `N × 3 × 106 × 11`. Cada canal corresponde
a um dos três histogramas FPFH, já normalizado L1 por keypoint e bloco.
Não há imagens RGB, interpolação, flips, rotações ou deslocamento dos bins.

Calculam-se média e desvio padrão por canal somente nas 116 faces de treino,
sobre amostras, keypoints e bins. A transformação `(X−média)/desvio` é aplicada
sem reajuste na validação, no teste e na inferência. Os três pares de parâmetros
são persistidos em `normalization.npz` e em cada checkpoint. Um teste confirma
que alterar os atributos do teste não altera a transformação do treino.

| Operação | Saída por face |
| --- | --- |
| Entrada padronizada | `3 × 106 × 11` |
| Conv2D `3→16`, kernel 3, padding 1 + GroupNorm(4) + LeakyReLU(0,1) | `16 × 106 × 11` |
| MaxPool `(2,1)` | `16 × 53 × 11` |
| Conv2D `16→32`, kernel 3, padding 1 + GroupNorm(4) + LeakyReLU(0,1) | `32 × 53 × 11` |
| MaxPool `(2,1)` | `32 × 26 × 11` |
| AdaptiveAvgPool `(7,3)` | `32 × 7 × 3` |
| Flatten + Linear `672→64` + LeakyReLU(0,1) + Dropout(0,25) | `64` |
| Linear `64→58` | `58 logits` |

A saída prevê uma identidade. A loss recebe os logits, sem softmax prévio,
conforme o contrato da [CrossEntropyLoss do PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
O softmax é usado na avaliação/inferência para obter probabilidades de classe.
GroupNorm não mantém médias móveis estimadas com outras partições. A agregação
`7 × 3` conserva alguma posição grosseira do grid; não resolve integralmente
a topologia dos anéis discutida na modelagem inicial.

O modelo tem **52.026 parâmetros treináveis**. Os descritores são fixos:
os gradientes atualizam apenas a CNN, sem alterar FPFH, nuvens ou registro.

## Treinamento e escolha dos modelos

Configuração em `configs/deep_learning/cnn_three_channel.json`:

- Cinco sementes fixas: `17, 29, 43, 71, 101`.
- AdamW, learning rate inicial `0,001`, weight decay `0,001`, batch size `16`.
- Até 400 épocas; parada após 60 épocas sem melhora relevante da validação.
- ReduceLROnPlateau na perda de validação, fator `0,5`, paciência `15`, mínimo `1e-5`.
- Checkpoint escolhido pela menor entropia cruzada de validação, com tolerância
  de melhora `1e-4`; nenhuma escolha usa a acurácia de teste.
- Algoritmos determinísticos; CPU com dois threads na execução realizada.

As curvas de treino também são calculadas em `eval()` para desativar dropout e
permitir comparação com a validação. Todos os cinco treinamentos e a seleção
dos checkpoints terminam **antes de calcular qualquer previsão de teste**.
Não se refaz o treino juntando validação e treino depois da seleção.

Durante o desenvolvimento, uma execução com ReLU apresentou colapso de
aprendizado em uma semente. Foi interrompida antes de avaliar o teste e a
ativação foi trocada por LeakyReLU. Essa execução está preservada com status
`development_interrupted_before_test` no diretório com sufixo
`-development-relu`; não integra as cinco execuções finais. Não houve ajuste
de arquitetura ou hiperparâmetros após observar os resultados finais de teste.

Configuração, hash do dataset, hashes dos scripts, arquitetura, parâmetros e
versões estão em `provenance.json`. Cada `best.pt` contém pesos, classes,
parâmetros de entrada, semente, época e protocolo. A repetibilidade está sujeita
às ressalvas entre versões e plataformas da [documentação do PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html).

## Avaliação escolhida

**Acurácia top-1** é a medida principal: faces classificadas corretamente sobre
58 faces de teste. Reportam-se os números absolutos e o percentual.
**F1 macro** complementa a avaliação dando o mesmo peso a todas as classes;
também são exportados precisão/recall/F1 por classe e suporte. A convenção para
divisão por zero é retornar zero. As definições seguem a avaliação multiclasse
descrita no [classification_report do scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html),
implementadas diretamente com NumPy, sem exigir scikit-learn no ambiente.

Como há exatamente uma face por classe em validação/teste, o recall macro e a
acurácia balanceada coincidem com a acurácia. Eles são exportados, mas não
representam evidências independentes. O F1 por classe tem resolução limitada
com esse suporte pequeno.

Também se reportam a entropia cruzada e a **acurácia top-5**, secundária: a
identidade correta entre os cinco maiores logits. O `5` é o número de classes
consideradas, não o `k` de correspondências locais do estudo clássico.
Não se usam CMC baseada em galerias, FAR/FRR, EER ou ROC de verificação: esses
objetos exigiriam outro protocolo de avaliação e outros scores.

São apresentados média e **desvio padrão amostral entre sementes**, usando as
mesmas 58 faces. Isso descreve sensibilidade à inicialização e à ordem dos
batches. Não são 290 testes independentes, um ensemble ou um intervalo de
generalização da base. A semente representativa é a primeira da lista, `17`,
fixada previamente, sem escolher a melhor pelo teste. Seu intervalo Wilson de
95% é apresentado como aproximação binomial sobre 58 faces.

## Resultados da execução

| Semente | Época selecionada | Acertos / 58 | Acurácia | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| 17 | 176 | 52 | 89,66% | 0,8736 |
| 29 | 140 | 54 | 93,10% | 0,9080 |
| 43 | 155 | 56 | 96,55% | 0,9540 |
| 71 | 203 | 56 | 96,55% | 0,9540 |
| 101 | 186 | 56 | 96,55% | 0,9540 |

Acurácia média **94,48% ± 3,08 pontos percentuais**; F1 macro médio
**0,9287 ± 0,0367**. Essas medidas descrevem este split fixo e estas sementes.
Não comparar diretamente com taxas do experimento clássico com 105 sujeitos,
outras probes e outro protocolo.

Resultados completos em:

```text
data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3/
  REPORT.md                      # relatório com links dos gráficos
  config.json, provenance.json   # configuração e contexto da execução
  classes.json                  # 58 identidades → índices da saída
  split_manifest.csv            # todas as 232 faces e seus papéis
  excluded_subjects.csv         # os outros 47 sujeitos
  normalization.npz             # estatísticas ajustadas no treino
  metrics_by_seed.csv           # treino/validação/teste dos checkpoints
  summary.json, run.json         # agregados e status final
  seed_<n>/
    best.pt                     # checkpoint selecionado por validação
    history.csv, training.json  # curvas e seleção
    metrics.json                # métricas por partição
    predictions.csv/.npz        # identidades, probabilidades e erros
    test_classification_report.csv
    test_confusion.csv          # linhas verdadeiras; colunas preditas
  figures/
    learning_curves.png/.svg
    metrics_by_seed.png/.svg
    confusion_matrices.png/.svg
    per_subject_stability.png/.svg
    confidence_errors.png/.svg
```

A matriz representativa usa a semente 17; a segunda matriz é a média entre
sementes, com a mesma face por sujeito. A estabilidade por sujeito mostra
quantas sementes acertaram aquela face. O gráfico de confiança não implica
calibração das probabilidades softmax.

## Executar e usar

A partir de `radial-grid-deep`, o ambiente `.venv` já está preparado com
PyTorch `2.15.0+cpu`, NumPy `2.3.5` e Matplotlib `3.10.7`.
Para criar um ambiente equivalente em outra instalação com suporte a venv:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-deep-learning.txt
```

As opções oficiais de CPU/CUDA estão na [instalação do PyTorch](https://pytorch.org/get-started/locally/).
Neste ambiente, venv/ensurepip não estava disponível no Python do sistema; o
pip foi instalado apenas no ambiente local, com o bootstrap oficial preservado
em `data/setup/`. Nenhum pacote do Python do sistema foi alterado.

```bash
# Validar os dados e a partição, sem treinar ou gravar resultados:
.venv/bin/python src/deep_learning/run_cnn.py --dry-run

# Repetir com outro diretório para preservar a execução existente:
.venv/bin/python src/deep_learning/run_cnn.py \
  --output-root data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3-repeat

# Recriar as figuras sem treinar nem recalcular previsões:
.venv/bin/python src/deep_learning/plots.py \
  --output-root data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3

# Classificar uma matriz bruta 106×33 já extraída:
.venv/bin/python src/deep_learning/predict.py \
  --checkpoint data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3/seed_17/best.pt \
  --features data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15-reused/feature_images/arrays/bs047/bs047_N_N_3.npy

.venv/bin/python -m unittest discover -s tests -v
```

A inferência é fechada: sempre escolhe uma das classes treinadas. Não há
rejeição de identidades desconhecidas. O script de classificação é independente
da pipeline clássica: recebe os atributos já extraídos e não os recalcula.

## Limites da conclusão

Há somente uma aquisição de teste por identidade e uma partição fixa. Uma
extensão posterior poderá alternar os papéis das aquisições com regras
predefinidas e sem usar teste para escolher modelos. Isso não foi executado aqui.

O registro CP-ICP herdado usa a máscara global por `target_special`, construída
com as galerias `N_N_0` dos 105 sujeitos, incluindo 47 excluídos da CNN. Esse
artefato foi mantido para isolar a etapa de classificação. A redação anterior
da modelagem sobre um alvo individual foi corrigida após revisar o caminho
efetivamente utilizado no C++. Os resultados não avaliam reconstrução da
máscara com apenas os 58 sujeitos nem generalização a identidades novas.
