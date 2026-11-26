# Modelagem híbrida: Radial Grid + FPFH + rede neural

## Objetivo e escopo implementado

Preservar a extração clássica e substituir a regra de classificação por um
modelo aprendido. A primeira etapa implementou seleção de neutras, extração
FPFH e imagens de atributos. Em 29/10/2026 foi adicionada a CNN de três canais
com classificação fechada dos 58 sujeitos que possuem quatro neutras. Consulte
[a implementação e seu protocolo](cnn_tres_canais.md) para execução e avaliação.

Após os [resultados com oclusões](cnn_oclusoes_resultados.md), foi elaborado um
[plano de seleção local aprendida](plano_rede_selecao_local_oclusoes.md) para
comparar descritores probe–galeria e reduzir evidências pouco confiáveis sem
fixar um `k`. A primeira versão N0/N1 foi
[implementada e avaliada](rede_selecao_local_resultados.md) em 16/11/2026,
preservando os resultados da CNN original como referência.

Fluxo: nuvem 3D → pré-processamento → registro → recorte → Radial Grid → FPFH
→ matriz/tensor → **CNN e classificador**. O FPFH é fixo; os gradientes
da rede não retropropagam pela extração clássica.

## Representação pedida: 106 × 33

Para uma face `s`, seja `F_s[i,j]` o bin `j` do FPFH do keypoint `i`.
`F_s ∈ R^(106×33)` contém 3.498 atributos; a entrada de uma CNN pode ser
`1 × 106 × 33`. A dimensão do lote fica à frente: `N × 1 × 106 × 33`.
A coluna não é uma coordenada facial: ela é uma posição do histograma.
O eixo das linhas identifica posições fixas da grade.

A implementação do PCL fornece `FPFHSignature33`, com três histogramas
concatenados. A organização em três blocos de 11 bins motiva também a entrada
em três canais. Consulte a [documentação oficial de FPFH do PCL](https://pointclouds.org/documentation/classpcl_1_1_f_p_f_h_estimation.html)
e o [tutorial mantido pelo projeto](https://github.com/PointCloudLibrary/pcl/blob/master/doc/tutorials/content/fpfh_estimation.rst).

Ordem conferida em `master-ufc/src/keypoints/radial_grid/src/functions.cpp`:

| Linhas, índice a partir de zero | Região | Raio nominal | Passo angular | Pontos |
| --- | --- | --- | --- | --- |
| 0 | Ponta do nariz | 0 | — | 1 |
| 1–6 | Anel 1 | 11 | 60° | 6 |
| 7–15 | Anel 2 | 22 | 40° | 9 |
| 16–33 | Anel 3 | 33 | 20° | 18 |
| 34–57 | Anel 4 | 44 | 15° | 24 |
| 58–81 | Anel 5 | 55 | 15° | 24 |
| 82–105 | Anel 6 | 66 | 15° | 24 |

São `1 + 6 + 9 + 18 + 24 + 24 + 24 = 106` posições. `sparse_15` não significa
passo de 15° em todos os anéis. Os raios usam a unidade das nuvens de entrada.
O grid procura o vizinho mais próximo da posição nominal no plano XY da face.
Por isso, posição nominal e coordenada 3D amostrada não são iguais, e posições
diferentes podem selecionar o mesmo ponto da superfície. Preserve as 106 linhas;
deduplicá-las quebraria a correspondência do protocolo.

`row_layout.json` descreve a grade nominal relativa ao nariz, sem alegar conter
as coordenadas 3D individuais. A linha correspondente continua comparável entre
faces desde que registro, referência, grid e ordem do extrator sejam consistentes.
Não ordenar os descritores por intensidade, distância ou valor FPFH.

## Armazenamento, escala e qualidade

O resultado principal é NumPy `float32`, preservando os FPFH originais lidos do
PCD. Não transformar os atributos em RGB, não redimensionar para 224 × 224 e
não usar o PNG de 8 bits como entrada científica: essas operações alteram a
informação sem uma justificativa geométrica.

Além do tensor bruto, foi gerado `X`: cada bloco de 11 bins é dividido pela
sua própria soma. Essa normalização dispensa ajuste com outras amostras e
mantém a forma `106 × 33`. Comparar futuramente bruto versus normalizado como
ablação; a normalização pode remover pequenas diferenças de massa dos blocos.
Se testar padronização por média/desvio, ajustar apenas no treino e reutilizar
os parâmetros em validação/teste. Não normalizar min/max por imagem para treinar.

Os PNG são tons de cinza, altura 106, largura 33, com escala fixa de 0 a 100;
valores maiores são saturados apenas na visualização e contabilizados no resumo.
Os tensores nunca são limitados a esse intervalo. No conjunto convertido, o
intervalo observado foi `[0, 98,920639]`, sem saturação dos previews.

FPFH inválido interrompe a exportação com diagnóstico. Não substituir NaN por
zero silenciosamente: isso introduziria um padrão artificial. Uma futura
extensão a oclusões poderá modelar uma máscara explícita por keypoint; ela
precisará definir como treinar a rede para ignorar posições inválidas.

## Limitação de tratar os atributos como fotografia

Uma CNN 2D pequena é um baseline válido para testar a hipótese proposta, mas a
vizinhança da matriz não corresponde integralmente à vizinhança da face. O fim
de um anel fica ao lado do início do próximo na matriz; a circularidade do anel
não aparece como adjacência entre primeira e última linha. Nas colunas, as
transições 10→11 e 21→22 atravessam histogramas de grandezas distintas.

Portanto, desempenho com uma CNN precisa ser medido. A forma de imagem facilita
a interface com a rede, mas não garante que filtros de imagem sejam a melhor
indução para os atributos. As alternativas abaixo são propostas experimentais,
sem evidência de superioridade neste conjunto.

## Experimentos sugeridos, em ordem

| Modelo | Entrada por face | Pergunta que ajuda a responder |
| --- | --- | --- |
| Método clássico já existente | 106 × 33 | Qual é a referência com os mesmos descritores? |
| MLP pequena | Vetor de 3.498 atributos | Aprender interações globais já ajuda? |
| CNN 2D pequena | 1 × 106 × 33 | A vizinhança tabular é útil? |
| CNN com três canais | 3 × 106 × 11 | Separar os histogramas melhora a representação? |
| Encoder por keypoint + posição | 106 vetores de 33 + coordenadas nominais | Aprender atributos locais com posição explícita ajuda? |
| Rede em grafo radial | 106 nós, 33 atributos por nó | Respeitar a topologia dos anéis melhora a generalização? |

Para a MLP, começar com `3498 → 64 → classes`, ReLU e dropout, contabilizando
aproximadamente 231 mil parâmetros para 105 classes. Mesmo essa rede tem muito
mais parâmetros que faces, portanto tratar como comparação exploratória.
Para a CNN, testar dois blocos convolucionais pequenos (16 e 32 canais), redução
de dimensionalidade e cabeça compacta, com regularização e seleção só pela
validação. Documentar a arquitetura exata quando o treinamento for implementado.

A entrada `X_three_channel` já foi gerada: `X_three_channel[c,i,b] = X[0,i,11c+b]`
por face. Essa organização evita colocar os limites entre histogramas ao longo
do eixo dos bins; ainda mantém o problema das transições entre anéis nas linhas.
Não são canais de cor e não há motivo para impor pré-processamento de ImageNet.

Minha hipótese preferida para a evolução é um encoder compacto compartilhado
por keypoint, recebendo FPFH e posição nominal normalizada, seguido de agregação
e embedding facial. A ideia de processar conjuntos com funções compartilhadas e
agregação simétrica é fundamentada em [PointNet](https://arxiv.org/abs/1612.00593).
Usar FPFH e posições da grade aqui é uma adaptação proposta, não o modelo
original nem um resultado demonstrado no artigo.

Um passo posterior seria um grafo fixo da grade: ligar vizinhos angulares de
cada anel, fechar a circularidade e conectar anéis próximos pela geometria
nominal. Uma rede desse tipo trataria as 33 dimensões como atributos dos nós.
Redes que aprendem relações locais em nuvens são estudadas, por exemplo, no
[DGCNN/EdgeConv](https://arxiv.org/abs/1801.07829). O grafo radial fixo proposto
aqui é uma escolha diferente do grafo dinâmico daquele trabalho. Começaria pelo
encoder simples antes de aumentar essa complexidade.

## Protocolo: a principal restrição agora é a quantidade de neutras

Contagem dos descritores locais convertidos em 22/10/2026:

| Neutras por pessoa | Pessoas | Faces |
| --- | --- | --- |
| 1 | 29 | 29 |
| 2 | 16 | 32 |
| 3 | 2 | 6 |
| 4 | 58 | 232 |
| Total | 105 | 299 |

As 29 pessoas com uma face não têm probe neutra independente. Os 105 rótulos
existem nos tensores, mas isso não permite avaliar as 105 classes com exemplos
independentes de treino/validação/teste usando somente essas neutras.

Para uma experiência inicial de **classificação fechada**, uma opção explícita
é restringir-se às 58 pessoas com quatro neutras: duas faces por pessoa para
treinar, uma para validar e uma para testar, com IDs de aquisição conferidos e
listas persistidas. Esse protocolo muda a população do estudo clássico; a
comparação com o método clássico deve ser refeita com a mesma população e os
mesmos papéis. Uma única face de teste por pessoa produz estimativas instáveis;
reportar números absolutos, variação entre sementes e partições documentadas.

Para **reconhecimento por embeddings**, aprender em identidades de treino e
validar/testar em identidades separadas. Na avaliação, formar galeria e probes
de cada identidade de teste; selecionar pessoas com pelo menos duas neutras
para essa finalidade. As pessoas de uma única face podem participar do treino
dependendo da loss, mas não fornecem pares positivos de aquisições distintas.
Não declarar melhora por criar muitos pares de poucas faces: os pares não são
observações independentes. A mesma face não pode aparecer em partições
diferentes por meio de pares, crops, imagens derivadas ou augmentations.

`roles=gallery/probe` mantém o protocolo clássico: `N_N_0` é galeria e as outras
neutras são probes. Esses papéis **não são um split de treinamento da rede**.
Na implementação da CNN, o split é explícito: treino `N_N_0/1`, validação
`N_N_2`, teste `N_N_3`, somente para os 58 sujeitos com as quatro aquisições.

## Registro, comparação justa e reprodutibilidade

A conversão existente reutiliza os descritores do experimento clássico original,
com hash de cada PCD e cópia do contexto. A máscara clássica usa as faces de
galeria `N_N_0` dos 105 sujeitos. Revisão do código em 29/10/2026: o runner passa
essa máscara em `-target_special`; o C++ utiliza a máscara como alvo comum. O
parâmetro `-target N_N_0` só selecionaria um alvo individual se `target_special`
fosse `null`. A redação anterior deste documento confundia esses dois caminhos.
A CNN reutiliza os descritores sem reconstruir essa máscara com os 58 sujeitos.
As faces `N_N_0` dos sujeitos selecionados pertencem ao treino; a máscara também
contém galerias de 47 classes excluídas da classificação.

Para avaliar generalização a identidades novas, construir a referência somente
com identidades de treino e manter o alinhamento à referência comum.
Definir a partição antes das operações aprendidas ou estimadas pela população,
incluindo máscara, seleção de atributos, hiperparâmetros e normalização ajustada.
O conjunto já convertido é adequado para explorar representação e comparar sob
o protocolo clássico; não é, por si só, uma avaliação independente de embeddings.

Para isolar a troca do classificador, fixar descritores e referência. A auditoria
local do estudo anterior já registrou variações ao reconstruir máscara/registro;
reexecutar toda a extração pode alterar o problema além da rede. Conservar
configuração, contexto, hashes, IDs dos splits, sementes, versões e modelo final.

Classificação fechada: reportar acurácia e média por identidade. Identificação
por embedding: rank-1 e CMC sobre a mesma galeria/probes. Verificação facial, se
implementada depois, requer protocolo próprio de pares e limiar definido na
validação. Não escolher arquitetura, época ou limiar pelo resultado de teste.
