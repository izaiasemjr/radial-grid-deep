# Protocolo: modelos congelados e matrícula dos outros 47 sujeitos

Definido em **18/11/2026**, antes de calcular as previsões desta avaliação.
É uma extensão dos [modelos locais N0/N1](rede_selecao_local_resultados.md),
sem novo treinamento, ajuste de pesos, normalização, temperatura ou limiares.

Avaliação concluída em 18/11/2026. Consulte os
[resultados e comandos](resultados_nova_galeria_47.md). A versão deste protocolo
anterior à inferência está preservada como `protocol_before_inference.md`.

## Pergunta

Os encoders e comparadores treinados em 58 identidades identificam outras
pessoas, ausentes do aprendizado dos pesos, após uma matrícula neutra?

Cada novo sujeito entra na galeria por `N_N_0`. As probes são suas aquisições
reais com oclusão. A identidade alvo passa a ser uma das **47 pessoas da nova
galeria**, sem incluir os 58 sujeitos originais entre os candidatos.
Essa é identificação fechada de pessoas novas para o treino e cadastradas
na matrícula. Não é rejeição de pessoas ausentes da galeria.

## Inventário verificado

Os dois diretórios `sparse_15/descriptors` são entradas somente de leitura:

```text
master-ufc/data/results/BOSPHORUS/experiments/
  bosphorus-neutrals-occlusions/feature_extraction/sparse_15/descriptors/
  bosphorus-neutrals-occlusions-no-registration/feature_extraction/sparse_15/descriptors/
```

A população é o complemento exato das 58 classes registradas na bateria
`local-matcher-neutrals-v1`. O inventário dos 47 sujeitos, igual nos dois braços,
é:

| Condição | Aquisições | Sujeitos | Uso |
| --- | ---: | ---: | --- |
| `N_N_0` | 47 | 47 | Galeria de matrícula |
| Outras neutras | 20 | 18 | Não usadas nesta avaliação |
| `O_MOUTH` | 47 | 47 | Probes |
| `O_EYE` | 47 | 47 | Probes |
| `O_GLASSES` | 47 | 47 | Probes |
| `O_HAIR` | 28 | 27 | Probes, incluindo duas aquisições de `bs003` |
| Total | 236 | 47 | 47 matrículas, 169 probes e 20 neutras não usadas |

Portanto, **não são cinco aquisições selecionadas para todos os sujeitos**:
20 não possuem cabelo, 26 têm as quatro categorias uma vez e `bs003` tem as
quatro categorias com duas aquisições de cabelo, `O_HAIR_0` e `O_HAIR_1`.
As ausências não são falhas de inferência e não serão preenchidas.

O subconjunto comum às quatro categorias contém **27 sujeitos**, com 109
probes: 27 de boca, 27 de olhos, 27 de óculos e 28 de cabelo. Manter as duas
aquisições evita descartar dados silenciosamente. Elas não são novos sujeitos.

## Modelos e matrícula

Reutilizar as cinco sementes `17,29,43,71,101` de cada comparador local:

- `mean_n0` e `mean_n1`: encoders com agregação uniforme;
- `utility_n0`: hipótese N0;
- `utility_n1`: controle N1 sem confiabilidade supervisionada;
- `reliability_n1`: hipótese N1 completa.

São **50 checkpoints existentes**, considerando dois braços. Acrescentar o
controle de clipping `min(d,ρ)` sobre o encoder `mean_n1`, mantendo o `ρ=0,5`
da configuração original. O clássico indexado de FPFH L1 será avaliado com
todos os 106 descritores e com o k já escolhido na validação dos 58 sujeitos:
106 com registro e 50 sem registro. Não selecionar um novo k nos 47 sujeitos.

As CNNs de classificação em 58 saídas não entram como classificadores das
47 novas identidades. Não acrescentar ou treinar uma nova camada para elas.

Para cada checkpoint:

1. Conferir o hash contra o manifesto de modelos originalmente congelados.
2. Verificar que suas 58 classes de treino são disjuntas das 47 matriculadas.
3. Preservar exatamente média, desvio, posições e parâmetros do checkpoint.
4. Usar `eval()`, `requires_grad_(False)` e inferência sem gradientes.
5. Calcular os 47 embeddings de matrícula e compará-los com as probes.
6. Associar as 47 posições de saída aos novos IDs, sem alterar o checkpoint.
7. Conferir que pesos e buffers, além dos arquivos originais, continuam iguais.

A normalização L1 continua independente por face. A padronização posterior
usa exclusivamente os valores aprendidos nas neutras de treino dos 58 sujeitos;
nenhuma estatística é ajustada nas 47 matrículas ou probes. A extração FPFH,
o registro e as nuvens não são recalculados.

## Métricas e pareamento

Reportar por condição, braço e semente: acertos/total, top-1, top-5, entropia
cruzada, F1 macro nas classes com suporte e F1 sobre todas as 47 classes.
As matrizes terão **47 × 47** posições. Prever uma identidade sem suporte
naquela categoria continua sendo um erro.

O suporte de cabelo é de 28 faces e 27 identidades. Por isso, acurácia por
face e recall macro sobre classes presentes podem diferir. Reportar também
acurácia balanceada, sem presumir igualdade dessas medidas.

Agregados:

- `O_ALL`: acurácia reunindo as 169 probes, com peso por aquisição;
- `O_CATEGORY_MEAN`: média com peso igual das quatro acurácias por categoria;
- média das quatro acurácias balanceadas: peso igual por sujeito dentro de
  cada categoria e depois peso igual entre categorias;
- análise secundária dos mesmos 27 sujeitos, mantendo as 47 classes candidatas
  e as duas aquisições de cabelo de `bs003`.

Usar média e desvio padrão amostral das cinco sementes, sem tratar as mesmas
169 probes como 845 faces independentes. O clássico é determinístico; suas
previsões serão repetidas nos índices de semente apenas para pareamento.

Para intervalos de acurácia e diferenças, usar bootstrap pareado de **10.000
reamostragens dos 47 sujeitos**, semente `20261118`, percentis de 95%. Cada
sujeito carrega juntas todas as suas aquisições, condições, modelos, braços
e sementes. Uma reamostragem de `bs003` carrega as duas probes de cabelo.
Manter a disponibilidade e os denominadores de aquisições por categoria;
não usar a estrutura antiga que supunha uma face por sujeito/condição.

Comparações principais: N1 completo contra N0, utilidade N1, encoder uniforme
N1, clipping e matching clássico; N0 contra encoder uniforme N0; efeito do
registro no mesmo modelo e nos mesmos IDs. Não ajustar arquitetura, escolher
semente ou selecionar o melhor modelo por resultados destes 47 sujeitos.

## Limites da generalização

Os 47 sujeitos são novos para o aprendizado dos **pesos da rede**. No braço
registrado, suas galerias `N_N_0` já contribuíram para a máscara global CP-ICP
herdada dos 105 sujeitos. A matrícula é neutra e não há inclusão das probes na
normalização, mas o pré-processamento não é inteiramente independente dessas
identidades. Declarar essa condição explicitamente.

O braço sem registro evita a referência global de alinhamento e mantém crop,
landmarks e grid herdados. Nenhum braço constitui, por si só, validação em uma
base externa. Estas identidades e oclusões também pertencem ao acervo dos
experimentos clássicos já conhecidos.

Não comparar diretamente uma taxa aqui com a da galeria antiga de 58 pessoas
como se a única mudança fosse generalização: mudaram a população, a cobertura,
a dificuldade das aquisições e a quantidade de candidatos. Comparar os modelos
entre si nos mesmos 47 sujeitos responde à pergunta desta rodada.

## Artefatos e execução

Nova pasta, preservando a bateria treinada:

```text
data/results/BOSPHORUS/experiments/local-matcher-unseen47-v1/
  config.json, provenance.json, run.json, protocol_before_inference.md
  classes.json, training_subjects.json, common_subjects.json
  metrics_by_seed.csv, summary_metrics.csv, predictions.csv
  category_means_by_seed.csv, category_mean_summary.csv
  bootstrap_intervals.csv, model_immutability.json, summary.json, REPORT.md
  inputs/<braço>/
    dataset.npz, gallery.npz, manifest.csv
    gallery_manifest.csv, probe_manifest.csv, unused_neutrals.csv
    coverage.csv, source-context.json
  <braço>/<modelo>/seed_<n>/
    enrolled_embeddings.npz, local_weights.npz
    predictions.csv/.npz, metrics.csv
    *_classification_report.csv, *_confusion.csv
```

Dois comandos, a partir de `radial-grid-deep`:

```bash
.venv/bin/python src/deep_learning/evaluate_unseen_gallery.py --dry-run
.venv/bin/python src/deep_learning/evaluate_unseen_gallery.py
```

Os manifestos, a configuração, as regras e os hashes serão salvos antes da
primeira previsão. Inferência individual poderá usar o checkpoint antigo com
`--gallery inputs/<braço>/gallery.npz`, preservando sua galeria original no arquivo.
