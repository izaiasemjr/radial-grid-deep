# Resultados: rede congelada com uma nova galeria de 47 sujeitos

Executado em **18/11/2026**, conforme o
[protocolo da nova galeria](protocolo_nova_galeria_47.md). Foram reutilizados
**50 checkpoints locais** treinados nos 58 sujeitos anteriores. Não houve
novo treinamento, atualização de pesos ou ajuste da normalização.

O [relatório completo](../data/results/BOSPHORUS/experiments/local-matcher-unseen47-v1/REPORT.md)
traz condições, modelos, incertezas, gráficos e análise dos sujeitos comuns.

## População realmente disponível

As 47 identidades são o complemento exato das 58 identidades de treinamento.
Cada uma foi matriculada com **uma `N_N_0`**, compondo uma nova galeria de
47 candidatos. A galeria antiga de 58 pessoas não participa da decisão.

Não há uma neutra e exatamente quatro oclusões para cada sujeito:

| Uso/condição | Aquisições | Sujeitos |
| --- | ---: | ---: |
| Neutra `N_N_0` de matrícula | 47 | 47 |
| Boca | 47 | 47 |
| Olhos | 47 | 47 |
| Óculos | 47 | 47 |
| Cabelo | 28 | 27 |
| Outras neutras, não utilizadas | 20 | 18 |

Vinte sujeitos não têm cabelo, 26 têm uma aquisição em cada categoria e
`bs003` tem duas aquisições de cabelo, `O_HAIR_0/1`. Todas foram preservadas.
Assim, foram usadas **216 aquisições por braço: 47 matrículas e 169 probes**.
As outras 20 neutras aparecem no inventário, mas não são usadas para seleção,
normalização ou teste. Não foi calculada acurácia de matrícula contra si mesma.

Os dados vêm dos descritores `sparse_15` dos experimentos
`bosphorus-neutrals-occlusions` e
`bosphorus-neutrals-occlusions-no-registration` de `master-ufc`, mantidos
somente para leitura. Registro, FPFH e nuvens não foram recalculados.

## Resultados principais

Acurácia nas **169 probes ocluídas**, média ± desvio padrão amostral entre
`17,29,43,71,101`. Os valores após `±` são pontos percentuais. Repetir sementes
não cria novas faces de teste.

| Modelo congelado | Com registro | Sem registro |
| --- | ---: | ---: |
| **Local N0 — utilidade** | **84,50% ± 3,28** | **73,02% ± 2,57** |
| **Local N1 completo — confiabilidade × utilidade** | **85,21% ± 1,18** | **73,37% ± 1,87** |
| Local N1 — utilidade | 86,15% ± 2,28 | 72,07% ± 1,28 |
| Local uniforme N0 | 84,38% ± 2,89 | 72,54% ± 2,46 |
| Local uniforme N1 | 85,44% ± 2,28 | 73,02% ± 2,46 |
| Encoder N1 + clipping | 86,98% ± 1,18 | 75,27% ± 2,56 |
| FPFH L1 com k congelado | 78,11% | 60,36% |
| FPFH L1 com todos os descritores | 78,11% | 53,85% |

O clássico é determinístico, sem variação de inicialização; os índices de
semente são repetidos apenas para o pareamento. Seu k foi selecionado somente
na validação dos 58 sujeitos e preservado: **106 com registro e 50 sem registro**.
O clipping mantém `ρ=0,5` e reutiliza os pesos de `mean_n1`.

No N1 completo:

| Condição | Probes | Com registro | Sem registro |
| --- | ---: | ---: | ---: |
| Boca | 47 | 85,53% ± 3,81 | 65,11% ± 3,23 |
| Olhos | 47 | 92,77% ± 2,43 | 75,74% ± 3,56 |
| Cabelo | 28 | 70,00% ± 4,07 | 77,86% ± 5,87 |
| Óculos | 47 | 86,38% ± 3,87 | 76,60% ± 2,61 |

A média com peso igual entre as quatro categorias foi **83,67% ± 1,01 p.p.**
com registro e **73,83% ± 2,22 p.p.** sem registro. Ela difere do agregado de
169 faces, que dá mais peso às condições com mais aquisições.

![Acurácia por condição](../data/results/BOSPHORUS/experiments/local-matcher-unseen47-v1/figures/unseen_accuracy_by_condition.png)

## Interpretação da transferência

**Os modelos puderam reconhecer identidades ausentes do aprendizado dos pesos,
após matrícula por uma neutra.** A troca de galeria não exigiu aprender uma
camada de saída com os 47 novos rótulos. Os escores foram calculados pelos
encoders e comparadores locais existentes, com normalização original.

O ganho do N1 completo frente ao N0 foi pequeno neste conjunto: **+0,71 p.p.**
nas 169 probes com registro, IC bootstrap pareado de 95%
**[−1,21; +2,67] p.p.**, e **+0,36 p.p.** sem registro,
IC **[−2,41; +3,16] p.p.**. Essa rodada não estabelece superioridade geral do
N1 sobre N0. Os comparadores uniformes e o clipping permaneceram fortes.

Para o N1 completo, com registro menos sem registro foi **+11,83 p.p.** no
agregado, IC **[+3,01; +20,89] p.p.** Isso não significa vantagem em toda
categoria: cabelo teve média maior sem registro, e sua comparação é mais
incerta. Os intervalos usam 10.000 reamostragens dos 47 sujeitos, preservando
juntas suas aquisições, cinco sementes, modelos e braços. São intervalos
exploratórios, sem correção de múltiplas comparações.

## Cobertura e mais de uma aquisição por pessoa

O subconjunto com todas as quatro categorias contém **27 sujeitos e 109
probes**. Ele mantém as duas aquisições de cabelo de `bs003` e os mesmos
47 candidatos na galeria. No N1 completo, a acurácia reunida foi
**80,73% ± 0,65 p.p.** com registro e **76,70% ± 1,79 p.p.** sem registro.

Além da acurácia por aquisição, são exportadas acurácia balanceada e média
das categorias balanceada por sujeito. Isso permite observar o resultado
sem dar peso duplo a `bs003` dentro da categoria cabelo. O bootstrap reamostra
o sujeito como um bloco, carregando suas duas aquisições conjuntamente.

F1 macro é calculado sobre as identidades com suporte verdadeiro, a partir
da matriz completa **47 × 47**. Classes sem probes naquela condição continuam
candidatas e predições incorretas contam como erros. O F1 sobre todas as 47
classes também é exportado separadamente.

## O que permanece limitado

- No braço registrado, as 47 galerias já contribuíram para a máscara global
  CP-ICP herdada dos 105 sujeitos. As identidades são novas para os pesos da
  rede, mas não para toda a preparação dos dados. Essa avaliação não deve ser
  descrita como pipeline inteira independente das identidades de matrícula.
- O braço sem registro não usa a referência global de alinhamento, mas mantém
  crop, landmarks e grid herdados. Nenhum dos dois braços é uma base externa.
- As probes pertencem ao acervo dos estudos clássicos já conhecidos. As novas
  previsões são uma avaliação de transferência dos modelos congelados, não
  garantem desempenho em qualquer pessoa, sensor ou intensidade de oclusão.
- Os 47 estão cadastrados. Não se avaliou rejeição de uma identidade sem
  matrícula, nem foi escolhido um limiar para isso.
- A galeria antiga tinha 58 pessoas e outra composição de probes. Uma
  diferença entre taxas antigas e novas não pode ser atribuída somente ao
  fato de o sujeito ter sido visto ou não durante o treinamento.

## Artefatos, comandos e inferência individual

Configuração: [`unseen_gallery47.json`](../configs/deep_learning/unseen_gallery47.json).
Executável: [`evaluate_unseen_gallery.py`](../src/deep_learning/evaluate_unseen_gallery.py).
O experimento está em:

```text
data/results/BOSPHORUS/experiments/local-matcher-unseen47-v1/
```

Os arquivos principais são `REPORT.md`, `summary_metrics.csv`,
`metrics_by_seed.csv`, `category_mean_summary.csv`, `predictions.csv` e
`bootstrap_intervals.csv`. Os manifestos e a galeria reutilizável ficam em
`inputs/registered/` e `inputs/unregistered/`. Relatórios por classe, matrizes,
embeddings das matrículas e pesos locais ficam nas pastas de modelo e semente.

Comandos a partir de `radial-grid-deep`:

```bash
# Auditar a população, os checkpoints e a normalização, sem prever:
.venv/bin/python src/deep_learning/evaluate_unseen_gallery.py --dry-run

# Repetir sem substituir resultados:
.venv/bin/python src/deep_learning/evaluate_unseen_gallery.py \
  --output-root data/results/BOSPHORUS/experiments/local-matcher-unseen47-v1-repeat

# Recriar somente gráficos e relatório:
.venv/bin/python src/deep_learning/unseen_gallery_report.py \
  --output-root data/results/BOSPHORUS/experiments/local-matcher-unseen47-v1
```

[`predict_local_matcher.py`](../src/deep_learning/predict_local_matcher.py)
agora aceita `--gallery` com o `gallery.npz` exportado. Sem esse argumento,
mantém a galeria do checkpoint. Exemplo com uma matriz bruta de probe fornecida
pelo usuário, de forma `106 × 33`, da mesma origem de processamento:

```bash
.venv/bin/python src/deep_learning/predict_local_matcher.py \
  --checkpoint data/results/BOSPHORUS/experiments/local-matcher-neutrals-v1/registered/reliability_n1/seed_17/best.pt \
  --gallery data/results/BOSPHORUS/experiments/local-matcher-unseen47-v1/inputs/registered/gallery.npz \
  --features caminho/para/probe_fpfh.npy
```

A galeria e o checkpoint precisam pertencer ao mesmo braço de registro.
O arquivo antigo não é alterado; a relação entre posição de saída e identidade
vem da nova galeria, sem substituir os pesos ou a normalização do modelo.

## Verificação

Os **30 testes automatizados passaram**, incluindo troca da quantidade e dos
nomes de classes por uma galeria externa, preservação do checkpoint, ausência
de sobreposição de identidades e retenção das duas aquisições de cabelo.

A auditoria independente conferiu **13.520 previsões**, **800 linhas de
métricas e matrizes de confusão**, matrícula/probes disjuntas, cobertura,
F1, acurácia balanceada, top-5 e perda. A inferência individual com galeria
externa reproduziu as decisões persistidas para N0/N1 nos dois braços.
O resultado está em `validation.json`.

`model_immutability.json` registra a igualdade de parâmetros e buffers em
memória antes/depois. Todos os hashes de origem e dos 50 checkpoints
permaneceram iguais. Os gráficos principais foram inspecionados visualmente.
