# Radial Grid + redes neurais: faces neutras

Cada face é representada por uma **matriz FPFH de 106 linhas × 33 colunas**.
As linhas mantêm a ordem do `sparse_15_11_11_6` do estudo clássico. A implementação
inclui extração e preparação dos atributos, CNN de três canais, treinamento,
inferência e avaliação de classificação fechada dos sujeitos com quatro neutras.

## CNN de três canais: treinamento executado

Protocolo: **58 sujeitos**, `N_N_0/1` para treino (116 faces), `N_N_2` para
validação (58) e `N_N_3` para teste (58). A rede recebe `3 × 106 × 11` e produz
58 logits de identidade. Foram executadas cinco sementes; cada checkpoint foi
selecionado pela perda de validação antes de avaliar os testes.

- [Strings e protocolo de busca bibliográfica](docs/busca_literatura/README.md)
- [Implementação e protocolo de avaliação](docs/cnn_tres_canais.md)
- [Relatório de resultados](data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3/REPORT.md)
- [Gráficos PNG e SVG](data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3/figures/)
- [Configuração reproduzível](configs/deep_learning/cnn_three_channel.json)
- [Comparação executada com/sem registro](docs/cnn_tres_canais_sem_registro.md):
  acurácia média de 94,48% com registro e 75,17% sem registro, nas mesmas faces.
- [Protocolo: treino neutro e teste sob oclusão](docs/protocolo_oclusoes_neutras.md).
- [Resultados da avaliação de oclusões](docs/cnn_oclusoes_resultados.md):
  212 faces ocluídas, acurácia média de 41,60% com registro e 39,43% sem registro,
  usando os dez checkpoints treinados apenas com neutras.
- [Plano de rede com seleção local aprendida](docs/plano_rede_selecao_local_oclusoes.md):
  comparação probe–galeria com pesos por descritor e treino a partir de neutras.
- [Implementação e resultados N0/N1](docs/rede_selecao_local_resultados.md):
  60 modelos executados; N0 e N1 completo obtiveram 85,57% e 86,79% nas oclusões
  com registro. Os controles locais simples também tiveram desempenho forte.
- [Nova galeria de 47 sujeitos com modelos congelados](docs/resultados_nova_galeria_47.md):
  169 probes ocluídas; N1 obteve 85,21% com registro e 73,37% sem registro,
  sem treinamento ou ajuste da normalização nas novas identidades.

O ambiente local `.venv` já está preparado. Para verificar o protocolo:

```bash
.venv/bin/python src/deep_learning/run_cnn.py --dry-run
```

Para repetir o treinamento, preservando a execução existente:

```bash
.venv/bin/python src/deep_learning/run_cnn.py \
  --output-root data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3-repeat
```

Para recriar apenas os gráficos com as previsões salvas:

```bash
.venv/bin/python src/deep_learning/plots.py \
  --output-root data/results/BOSPHORUS/experiments/bosphorus-neutrals-four-cnn3
```

A avaliação principal usa acurácia e F1 macro, com matriz de confusão,
curvas de aprendizado e resultados por semente. Este protocolo não usa a
galeria/probe clássica nem o parâmetro k de correspondências FPFH.

Todo código, compilação e resultado deste projeto fica em `radial-grid-deep`.
As nuvens e landmarks de `../master-ufc/data/bases/` são entradas somente de
leitura. As etapas clássicas foram copiadas para cá, com a origem registrada em
[`docs/classical-source.json`](docs/classical-source.json).

## Resultado já gerado

Foram convertidos os descritores do experimento clássico original
`bosphorus-neutrals-occlusions`, selecionando **somente `N_N`**:

- **299 faces neutras, 105 pessoas**;
- 105 amostras `N_N_0` de galeria e 194 outras neutras de probe;
- cada face: `106 × 33`, sem redimensionamento;
- tensor completo: `(299, 1, 106, 33)`, `float32`;
- alternativa em três canais: `(299, 3, 106, 11)`.

Os arquivos estão em:

```text
data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15-reused/feature_images/
  dataset.npz                  # tensores, identidades e papéis galeria/probe
  arrays/<pessoa>/<face>.npy    # matriz original 106 × 33, float32
  previews/<pessoa>/<face>.png  # imagem em tons de cinza, largura 33, altura 106
  manifest.csv                 # índice, rótulo, origem, SHA-256, caminhos
  labels.json                  # identidade → rótulo inteiro
  row_layout.json              # linha → anel, ângulo e posição nominal do grid
  source-context.json          # cópia do contexto do experimento de origem
  summary.json                 # contagens, formas, escala e proveniência
```

O sufixo `reused` identifica a conversão dos FPFH já existentes, sem recalcular
registro ou descritores. Essa opção preserva os atributos do estudo original.
Os resultados e os dados biométricos são locais e ignorados pelo Git.

Uma figura com eixos e os três canais está em
`data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15-reused/feature_image_example.png`.
Para recriá-la, com Matplotlib instalado:

```bash
python3 scripts/visualize_features.py \
  --dataset data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15-reused/feature_images/dataset.npz \
  --sample-id bs000_N_N_0 \
  --output data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15-reused/feature_image_example.png
```

## Ler para uma rede

Execute os exemplos a partir desta pasta. Dependências Python:

```bash
python3 -m pip install -r requirements.txt
```

```python
import numpy as np

path = "data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15-reused/feature_images/dataset.npz"
with np.load(path, allow_pickle=False) as dataset:
    X = dataset["X"]                       # N × 1 × 106 × 33, normalizado
    X_raw = dataset["X_raw"]               # N × 1 × 106 × 33, FPFH original
    X_three_channel = dataset["X_three_channel"]  # N × 3 × 106 × 11
    y = dataset["y"]                       # identidade, int64
    sample_ids = dataset["sample_ids"]
    roles = dataset["roles"]               # gallery ou probe; NÃO treino/teste

# Para uma API com canais por último:
X_channels_last = X.transpose(0, 2, 3, 1)    # N × 106 × 33 × 1
# Se PyTorch já estiver instalado: torch.from_numpy(X)
```

`X` aplica normalização L1 independente em cada um dos três blocos de 11 bins
de cada keypoint. Ela não estima parâmetros sobre outras faces. `X_three_channel`
reorganiza esses mesmos valores, sem interpolar. `X_raw` e os `.npy` preservam
os valores originais em `float32`. Os PNG usam escala fixa `[0, 100] → [0, 255]`
e servem para inspeção; use os tensores no treinamento.

## Converter novamente os descritores existentes

```bash
python3 src/feature_images/run_feature_images.py \
  --descriptor-root ../master-ufc/data/results/BOSPHORUS/experiments/bosphorus-neutrals-occlusions/feature_extraction/sparse_15/descriptors \
  --output-root data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15-reused/feature_images \
  --dry-run
```

Remova `--dry-run` para gerar. Como o resultado já existe, acrescente
`--overwrite` para substituí-lo. O conversor valida todos os descritores antes
de publicar a nova exportação, exige exatamente 106 FPFH válidos por face e
rejeita NaN, infinito, valores negativos, histogramas vazios e IDs duplicados.
PCD ASCII e binário sem compressão são suportados. A ordem geométrica depende
do extrator de origem; um arquivo só de histogramas não comprova essa ordem.

## Extrair novamente desde as nuvens

A configuração local usa apenas neutras, um grid radial e FPFH. Parâmetros
clássicos preservados: outliers `5/10`, voxel `2`, crop `80`, landmark `13`,
raio de normais `10`, raio FPFH `25`. Não executa matching ou classificação.

Com CMake, compilador C++, PCL e ferramentas `pcl_*` instalados:

```bash
bash scripts/build_classical.sh
python3 src/pipeline/run.py --experiment bosphorus_neutrals_sparse15 --dry-run
python3 src/pipeline/run.py --experiment bosphorus_neutrals_sparse15
```

A execução completa segue `preprocessing → reference_mask → registration →
landmarks → crop → keypoints → feature_extraction → feature_images`. Ela escreve
em `data/results/BOSPHORUS/experiments/bosphorus-neutrals-sparse15/`, separado da
conversão dos descritores antigos. Altere os caminhos de entrada em
[`configs/datasets/bosphorus.yaml`](configs/datasets/bosphorus.yaml) se necessário.
Para uma etapa isolada use `--stage keypoints`, `--stage feature_extraction` ou
`--stage feature_images`, com as entradas anteriores já presentes.

O `--dry-run` da pipeline verifica a configuração; o do conversor também lê e
valida todos os FPFH. `--limit` é apenas para verificação parcial das etapas
clássicas; a população exportada sempre corresponde aos descritores presentes.
Use diretórios de experimento novos para populações diferentes.

## Verificação e modelagem

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Os quatro executáveis nativos foram compilados. Keypoints e FPFH foram
reextraídos de três faces recortadas para verificar a integração local; a cadeia
completa de pré-processamento/registro não foi reexecutada para as 299 faces.
Consulte a proposta, as alternativas de rede e o protocolo experimental em
[`docs/modelagem_hibrida.md`](docs/modelagem_hibrida.md).
