# Implementação e estudo da seleção local N0/N1

Implementação e avaliação executadas em **16/11/2026**, seguindo o
[plano de seleção local](plano_rede_selecao_local_oclusoes.md). Os **60 modelos**
foram treinados e seus checkpoints congelados antes da avaliação conjunta.
Os experimentos anteriores e os dados de `master-ufc` foram preservados.

Em 18/11/2026, os mesmos modelos congelados foram avaliados em uma
[nova galeria com os outros 47 sujeitos](resultados_nova_galeria_47.md),
sem treinamento adicional. Os números deste documento continuam referentes
à população original de 58 pessoas.

Para entender como as corrupções e a supervisão foram usadas, consulte a
[explicação passo a passo do protocolo](protocolo_aprendizado_oclusao_passo_a_passo.md).

O [relatório completo](../data/results/BOSPHORUS/experiments/local-matcher-neutrals-v1/REPORT.md)
contém tabelas, gráficos, controles e intervalos pareados. Os CSVs ficam em
`data/results/BOSPHORUS/experiments/local-matcher-neutrals-v1/evaluation/`.

## Resultados principais

Acurácia média nas mesmas cinco sementes. O agregado de oclusões tem 212 faces
por braço e semente; não inclui o controle neutro. Os valores após `±` são
desvios padrão amostrais em pontos percentuais.

| Modelo | Neutra com registro | Oclusões com registro | Neutra sem registro | Oclusões sem registro |
| --- | ---: | ---: | ---: | ---: |
| CNN histórica | 94,48% ± 3,08 | 41,60% ± 3,68 | 75,17% ± 0,94 | 39,43% ± 2,72 |
| CNN com corrupções | 95,17% ± 2,56 | 48,58% ± 5,41 | 81,03% ± 2,73 | 46,04% ± 4,01 |
| **Local N0: utilidade** | **99,66% ± 0,77** | **85,57% ± 1,90** | **95,52% ± 0,94** | **85,09% ± 2,55** |
| **Local N1: confiabilidade × utilidade** | **100,00% ± 0,00** | **86,79% ± 1,11** | **94,83% ± 1,72** | **86,51% ± 1,51** |
| Local uniforme N1 | 99,66% ± 0,77 | 87,45% ± 1,44 | 94,48% ± 0,77 | 85,28% ± 2,97 |
| Encoder N1 + clipping `min(d,0,5)` | 99,66% ± 0,77 | 88,68% ± 0,67 | 93,79% ± 0,94 | 86,32% ± 0,88 |

No modelo N1 completo, os resultados por categoria foram:

| Condição | Faces | Com registro | Sem registro |
| --- | ---: | ---: | ---: |
| Boca | 58 | 76,55% ± 2,89 | 77,24% ± 2,83 |
| Olhos | 58 | 95,17% ± 2,56 | 91,38% ± 2,44 |
| Cabelo | 39 | 74,87% ± 3,34 | 82,56% ± 3,34 |
| Óculos | 57 | 96,84% ± 2,60 | 93,68% ± 1,57 |

A média com peso igual por categoria é **85,86% ± 1,24 p.p.** com registro e
**86,22% ± 1,63 p.p.** sem registro. Ela difere do agregado de 212 faces por
não dar peso maior às categorias com mais amostras.

![Comparação por condição](../data/results/BOSPHORUS/experiments/local-matcher-neutrals-v1/figures/accuracy_by_condition.png)

## O que foi confirmado e o que permanece em aberto

**A comparação local melhorou substancialmente a identificação neste acervo.**
O N1 completo superou a CNN com as mesmas corrupções por **38,06 p.p.** na média
das quatro categorias com registro, IC bootstrap pareado de 95%
**[32,23; 43,99] p.p.** Sem registro, a diferença foi **41,66 p.p.**,
IC **[34,40; 49,08] p.p.** Isso mostra que acrescentar corrupções à CNN não
explica sozinho o ganho do método local.

**O ganho de N0 não demonstra seleção adaptativa.** Para candidatos verdadeiros,
a massa média dos pesos ficou praticamente em 106, indicando pouca rejeição.
Substituir os pesos N0 por uniformes ou permutá-los não mudou nenhuma das
2.700 decisões, considerando os dois braços e as cinco sementes. O ganho N0
é compatível com a representação e o matching locais, sem evidência de que
seu gate tenha sido necessário na inferência.

**O N1 completo aprendeu pesos que afetam a decisão.** Substituí-los por
uniformes, mantendo o MESMO encoder, reduziu a média das categorias de
85,86% para 75,99% com registro e de 86,22% para 80,87% sem registro. Permutá-los
reduziu essas médias para 81,43% e 83,41%, respectivamente. Na validação
artificial, a confiabilidade teve AUROC de corrupção de 0,7597 com registro e
0,7274 sem registro. Isso não equivale a segmentar corretamente oclusões físicas.

**A maior complexidade não demonstrou superioridade geral sobre os controles.**
O acréscimo da confiabilidade ao N1 de utilidade elevou a média das categorias
em apenas 0,68 p.p. com registro, IC **[−0,90; 2,34]**, e 0,79 p.p. sem registro,
IC **[−1,02; 2,57]**. O encoder uniforme N1 já foi forte. O clipping fixo teve
88,68% nas oclusões com registro, frente a 86,79% do modelo completo; na média
das categorias, completo menos clipping foi **−1,60 p.p.**, IC
**[−2,97; −0,34]**. Esses controles impedem atribuir todo o avanço ao gate.

Assim, esta rodada sustenta a hipótese de **representação e comparação locais
robustas**, e mostra seleção operacional no N1. Ainda não estabelece que a
confiabilidade aprendida seja a melhor forma de rejeitar atributos: os
comparadores mais simples permanecem referências importantes. Os intervalos
são exploratórios e condicionais aos sujeitos deste acervo, sem correção de
múltiplas comparações. Nenhum modelo foi retreinado após observar esses resultados.

## Implementação

O módulo [`local_matcher.py`](../src/deep_learning/local_matcher.py) implementa:

- entrada de 106 FPFH de 33 valores, normalizados L1 por bloco;
- padronização por canal calculada exclusivamente nas 116 neutras de treino;
- posição nominal `(x/66,y/66,r/66)` a partir do layout herdado;
- encoder compartilhado `36→64→32`, LayerNorm por token, LeakyReLU e L2;
- distância local `(1−cos)/2` entre posições indexadas;
- gate sobre diferença absoluta, produto, posição e distância, com 68 entradas;
- pesos de utilidade `a`, ou confiabilidade e utilidade `r×a`;
- custo médio `w*d+(1−w)*0,5`, com logits negativos divididos por `0,1`;
- uma galeria neutra `N_N_0` por classe na validação e na inferência.

Não há top-k aprendido ou máscara binária obrigatória. `n_eff` é somente um
diagnóstico de concentração. A camada de confiabilidade não é um detector
calibrado de oclusão física, e a saída permanece entre 58 identidades conhecidas.

| Variante treinada | Regime | Parâmetros | Pergunta |
| --- | --- | ---: | --- |
| `cnn_n1` | Neutras + corrupções | 52.026 | A CNN melhora só por mudar o treino? |
| `mean_n0` | Neutras intactas | 4.640 | O encoder local sem seleção transfere? |
| `mean_n1` | Neutras + corrupções | 4.640 | Quanto muda o encoder uniforme com augmentation? |
| `utility_n0` | Neutras intactas | 6.881 | Hipótese N0: aprender utilidade sem corrupções |
| `utility_n1` | Neutras + corrupções | 6.881 | Ablação N1 sem confiabilidade supervisionada |
| `reliability_n1` | Neutras + corrupções | 6.914 | Hipótese N1 completa: confiabilidade × utilidade |

São dois braços de origem, com e sem registro, e cinco sementes por variante:
`17,29,43,71,101`, totalizando **60 modelos**. Os templates são atributos de
faces de treino, não embeddings livres por identidade.

## Corrupções e seleção

[`neutral_corruptions.py`](../src/deep_learning/neutral_corruptions.py) mistura
FPFH de outra pessoa do **treino**, na mesma posição nominal. A transformação
preserva os blocos L1, usa força entre `0,6` e `1` e altera aproximadamente
10%, 25% ou 40% das posições. O gerador sorteia 50% de vistas intactas,
35% em disco e 15% em posições independentes. A máscara conhecida não entra
no forward da rede; serve à supervisão auxiliar e ao rastreamento.

A loss N1 combina igualmente uma vista intacta e uma vista sorteada. Portanto,
a exposição média total é 75% de vistas intactas, considerando as duas parcelas.
O modelo completo acrescenta `0,5 × BCE` de confiabilidade, balanceada entre
tokens intactos e alterados e aplicada a genuínos e impostores. N0 fixa `r=1`
e não recebe corrupções ou loss auxiliar.

Cada episódio compara `N_N_0` a `N_N_1`, ou vice-versa; o par positivo usa
aquisições diferentes. O doador nunca tem a identidade da probe. A ordem dos
lotes e o RNG de augmentation são independentes da arquitetura, de forma que
as variantes N1 de uma mesma semente recebam a mesma sequência de exemplos
até a época em que cada treinamento termina.

N0 seleciona a menor CE de `N_N_2` intacta. N1 seleciona a média entre CE intacta
e CE das nove versões sintéticas fixas de cada `N_N_2`: disco, faixa e posições
independentes, cruzadas com as três frações. Doadores continuam restritos ao
treino; o banco de validação é persistido antes da primeira época.

AdamW, LR `0,001`, weight decay `0,001`, batch de oito probes, até 400 épocas,
parada após 60 sem melhora relevante, tolerância `1e-4`, scheduler com paciência
15, fator `0,5` e mínimo `1e-5`. A CNN N1 usa a mesma política e batch dos
matchers; difere da CNN histórica, que tinha batch 16 e seleção apenas intacta.

Não foi planejada uma busca de hiperparâmetros posterior às novas previsões
reais. O orçamento computacional foi fixado em quatro processos com quatro
threads de CPU por processo. As sementes são reproduções de treino nas mesmas
faces, não novas observações independentes.

## Separação dos arquivos e auditoria

[`local_data.py`](../src/deep_learning/local_data.py) reutiliza os datasets
auditados da avaliação anterior de oclusões, verificando hashes, IDs, população
e normalização de treino. Gera por braço:

- `training.npz`: somente `N_N_0/1` e `N_N_2`, posições e normalização;
- `validation_corruptions.npz/.csv`: banco fixo e rastreio dos doadores/máscaras;
- `test.npz`: neutra `N_N_3` e as 212 faces ocluídas, em arquivo separado;
- manifestos do split e da galeria.

O processo de treinamento não carrega `test.npz`. O controlador espera todos
os 60 treinamentos e salva os hashes de todos os checkpoints selecionados em
`frozen_checkpoints.json` antes de iniciar a avaliação real.

Cada checkpoint contém pesos, classes, média/desvio, posições, galeria neutra,
IDs da galeria, variante, semente, época e hashes dos arquivos usados na seleção.
Os modelos N1 salvam os doadores, intensidades e máscaras de todas as operações
de treino em `augmentation_trace.npz`.

## Avaliador e controles adicionais

[`evaluate_local_matcher.py`](../src/deep_learning/evaluate_local_matcher.py)
avalia os checkpoints congelados em 58 neutras, 58 bocas, 58 olhos, 39 cabelos
e 57 óculos por braço e semente. Mantém 58 classes, além de repetir a análise
nos 39 sujeitos comuns às quatro oclusões.

Os controles adicionais definidos antes da avaliação são:

1. CNN histórica, com suas probabilidades anteriores, identificada separadamente.
2. Matching indexado L1 dos FPFH normalizados, com todos os 106 descritores.
3. Mesmo matching com k escolhido apenas pela acurácia média de validação
   intacta/sintética, em `{2,5,10,20,30,40,50,106}`, com desempate pelo menor k.
4. Encoder de `mean_n1` com contribuição `min(d,0,5)`, reutilizando o checkpoint
   treinado com média uniforme, sem uma seleção própria no teste.
5. Substituição dos pesos aprendidos por uniformes e inversão da ordem dos pesos
   de `utility_n0` e `reliability_n1`, sem retreinar seus encoders.

O clássico normalizado é um comparador nesta população de 58 sujeitos, não uma
reexecução do protocolo bruto de 105 sujeitos. Seus resultados determinísticos
são repetidos nos índices de semente para permitir pareamento; isso não cria
cinco treinamentos do método clássico.

São exportados acurácia, acertos, top-5, F1 com suporte verdadeiro e sobre todas
as classes, perda, matrizes de confusão e previsões por face. As diferenças
entre modelos usam bootstrap por sujeito, preservando juntas condições,
sementes e modelos: 10.000 reamostragens, semente `20261107`, percentis de 95%.
Não há ajuste de testes de hipótese para múltiplas comparações.

Os pesos `d,r,a,w` são salvos para candidatos verdadeiro, previsto e melhor
impostor. A semente 17 também salva pesos de todos os candidatos. Há diagnósticos
de massa, `n_eff`, entropia e confiabilidade frente às máscaras sintéticas de
validação. Não existem máscaras físicas reais por keypoint neste experimento.

## Reproduzir e classificar uma nova matriz

Configuração:
[`local_matcher_suite.json`](../configs/deep_learning/local_matcher_suite.json).
Comandos a partir de `radial-grid-deep`:

```bash
# Auditar dados e preparar temporariamente o banco de validação, sem treinar:
.venv/bin/python src/deep_learning/train_local_matcher.py --dry-run

# Repetir em outra pasta para preservar os resultados existentes:
.venv/bin/python src/deep_learning/train_local_matcher.py \
  --output-root data/results/BOSPHORUS/experiments/local-matcher-neutrals-v1-repeat

# Retomar uma execução interrompida, mantendo a configuração congelada:
.venv/bin/python src/deep_learning/train_local_matcher.py --resume

# Recriar relatório e gráficos sem treinar nem recalcular previsões:
.venv/bin/python src/deep_learning/local_report.py \
  --output-root data/results/BOSPHORUS/experiments/local-matcher-neutrals-v1

# Inferência usando FPFH bruto 106×33 da mesma origem de processamento:
.venv/bin/python src/deep_learning/predict_local_matcher.py \
  --checkpoint data/results/BOSPHORUS/experiments/local-matcher-neutrals-v1/registered/reliability_n1/seed_17/best.pt \
  --features data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15-reused/feature_images/arrays/bs047/bs047_N_N_3.npy
```

O `--resume` preserva os modelos já concluídos e não reescreve o congelamento
ou as métricas de uma bateria já completa. Uma tentativa individual
interrompida é arquivada e reiniciada com a mesma semente; o otimizador não é
retomado no meio da época. A avaliação pode ser iniciada separadamente pelo
executável do avaliador quando o manifesto global de checkpoints já existir.

Os testes em [`test_local_matcher.py`](../tests/test_local_matcher.py) cobrem
rejeição total, aprendizado local em aquisições sintéticas distintas, fluxo de
gradientes, candidatos em blocos, doadores, preservação L1, banco reprodutível
e persistência das métricas e matrizes. A suíte completa tem **26 testes**,
que passaram, incluindo a retomada de uma bateria já concluída.

Além dos testes, a auditoria independente conferiu **37.800 previsões**, **1.680
linhas de métricas e matrizes de confusão** e **40 rastros de augmentation**.
Verificou acurácia, F1, top-5, perda, médias/desvios, checkpoints, normalização
somente de treino, aquisições positivas distintas e a igualdade das sequências
de corrupções entre arquiteturas. O resultado está em `validation.json`.

```bash
.venv/bin/python scripts/validate_local_matcher_results.py
```

As fontes de treinamento exatamente usadas estão preservadas em
`source_snapshot/`, com os hashes da proveniência. Após a execução, o
controlador recebeu apenas uma manutenção de retomada e geração automática
de snapshots para futuras baterias; as funções de treino, loss e seleção
permaneceram idênticas. Isso está registrado em `controller_maintenance.json`.

## Limites da conclusão

As oclusões reais já foram observadas e motivaram o plano. A bateria é um
estudo de desenvolvimento, mesmo que essas amostras não entrem no gradiente.
Nenhum resultado desta rodada deve ser descrito como validação externa
independente. Comparações das duas hipóteses devem considerar a CNN com
augmentation, o encoder uniforme e o clássico, em vez de atribuir qualquer
ganho frente à CNN antiga apenas aos pesos de seleção.

Permanecem as limitações de poucos exemplos por pessoa, correspondência
indexada, regiões FPFH sobrepostas, máscara global CP-ICP herdada e ausência de
rejeição de desconhecidos. Corromper FPFH por mistura de neutras não reproduz
inteiramente mudanças geométricas, de registro e de keypoints sob oclusão real.
