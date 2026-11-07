# Strings — Scopus

Data de elaboração: 07/11/2026. Consulte o [protocolo](README.md).

Cole cada expressão em **Advanced document search**. `TITLE-ABS-KEY` delimita título, resumo e palavras-chave. As expressões usam parênteses explícitos para preservar o agrupamento. As aspas são frases flexíveis na Scopus; não foram usadas chaves de frase exata.

Faça primeiro a rodada sem limite temporal. Para atualização, use o filtro de anos **2021–2026**, registrando a data real de execução e os filtros. Não aplicar filtro de acesso aberto. Estas consultas foram elaboradas com a documentação oficial, mas não executadas em uma sessão institucional.

## SCOPUS-01 — Panorama e revisões

Mapear taxonomias, bases e protocolos antes de restringir a redes híbridas.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY((survey OR review OR "state of the art"))
```

## SCOPUS-02 — Redes neurais para reconhecimento facial 3D

Busca de alta cobertura para métodos aprendidos; inclui os comparadores sobre dados geométricos brutos.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN))
```

## SCOPUS-03 — Híbridos clássicos + redes

Núcleo da revisão. Não exigir a palavra hybrid: muitos trabalhos descrevem apenas a representação.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY((hybrid OR handcrafted OR "hand-crafted" OR "hand crafted" OR "engineered features" OR "geometric descriptor" OR "geometric descriptors" OR "local descriptor" OR "local descriptors" OR "feature fusion" OR "descriptor image" OR "descriptor images" OR "feature tensor"))
```

## SCOPUS-04 — Descritores específicos + redes

Encontrar FPFH e descritores próximos. Fazer também uma rodada substituindo o último bloco por (FPFH OR "fast point feature histogram" OR "fast point feature histograms").

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY((FPFH OR "fast point feature histogram" OR "fast point feature histograms" OR PFH OR SHOT OR "surface normal" OR "surface normals" OR "local binary pattern" OR "local binary patterns" OR 3DLBP OR "local covariance"))
```

## SCOPUS-05 — Descritores como imagens ou tensores

Prioridade para a entrada 106×33 e a separação dos três histogramas em canais.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY(("descriptor image" OR "descriptor images" OR "feature image" OR "feature images" OR "feature map" OR "feature maps" OR "feature tensor" OR "histogram image" OR "histogram images" OR "geometric image" OR "geometry image"))
```

## SCOPUS-06 — Oclusão com redes

Cobrir robustez aprendida sem exigir descritor clássico nem hybrid.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY((occlusion OR occlusions OR occluded OR "partial face" OR "partial faces" OR "partial matching" OR "missing data" OR "missing points" OR "incomplete point cloud"))
```

## SCOPUS-07 — Híbridos sob oclusão

Consulta específica; complementar 03 e 06, sem substituir nenhuma delas.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY((hybrid OR handcrafted OR "hand-crafted" OR "hand crafted" OR "engineered features" OR "geometric descriptor" OR "geometric descriptors" OR "local descriptor" OR "local descriptors" OR "feature fusion" OR "descriptor image" OR "descriptor images" OR "feature tensor")) AND TITLE-ABS-KEY((occlusion OR occlusions OR occluded OR "partial face" OR "partial faces" OR "partial matching" OR "missing data" OR "missing points" OR "incomplete point cloud"))
```

## SCOPUS-08 — Seleção, atenção e correspondências

Localizar alternativas aprendidas à média das k menores distâncias. Inspecionar também oclusão nos resultados.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY((attention OR "feature weighting" OR "region selection" OR "local matching" OR "learned matching" OR "correspondence learning" OR "visibility mask" OR "occlusion aware" OR "occlusion-aware" OR "top-k" OR pooling))
```

## SCOPUS-09 — Aprendizado com poucos dados

Investigar a restrição de poucas aquisições por sujeito e o custo de pré-treinamento externo.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY(("small sample" OR "small dataset" OR "limited data" OR "few shot" OR "few-shot" OR "one shot" OR "one-shot" OR "single sample" OR "single-sample" OR "transfer learning" OR "self supervised" OR "self-supervised" OR "data augmentation"))
```

## SCOPUS-10 — Embeddings e aprendizado de distância

Separar classificação fechada de identificação por galeria/probe e generalização a novas identidades.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY(("metric learning" OR siamese OR triplet OR contrastive OR embedding OR embeddings OR ArcFace OR "angular margin" OR "nearest neighbor" OR "nearest neighbour"))
```

## SCOPUS-11 — Topologia, conjuntos e grafos

Comparar a CNN tabular com codificação por ponto, posição, anéis e vizinhanças geométricas.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY(("graph neural network" OR "graph convolutional network" OR "graph convolution" OR PointNet OR PointNet++ OR DGCNN OR EdgeConv OR "point transformer" OR "set transformer" OR "positional encoding" OR "radial grid" OR "radial sampling" OR "concentric rings" OR "radial curves"))
```

## SCOPUS-12 — Bases e protocolos comparáveis

A base substitui o bloco geométrico para recuperar resumos que não repetem 3D. FRGC e BU-3DFE exigem triagem da modalidade e tarefa.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((Bosphorus OR "FRGC" OR "BU-3DFE" OR "3D-TEC" OR "Lock3DFace" OR "UMB-DB" OR UMBDB)) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN))
```

## SCOPUS-13 — Eficiência e custo total

Conferir custo incluindo registro, normais, FPFH, treinamento e inferência, além do tamanho da galeria.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY((3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY((lightweight OR efficient OR efficiency OR compact OR latency OR "computational cost" OR "real time" OR "real-time"))
```

## SCOPUS-14 — Transferência de método fora do domínio facial

Expansão metodológica para descritores fixos + redes em outras tarefas 3D. Manter em grupo separado, sem tratar como evidência direta de reconhecimento facial.

```text
TITLE-ABS-KEY(("point cloud" OR "point clouds" OR "3D shape" OR "3D shapes")) AND TITLE-ABS-KEY((FPFH OR "fast point feature histogram" OR "fast point feature histograms" OR SHOT)) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN))
```

## SCOPUS-15 — Híbridos em reconhecimento facial 2D ou multimodal

Expansão deliberada sem exigir 3D. Classificar modalidade e verificar o que pode ser transferido para FPFH; não comparar percentuais diretamente.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification")) AND TITLE-ABS-KEY(("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)) AND TITLE-ABS-KEY((handcrafted OR "hand-crafted" OR "feature fusion" OR "descriptor image" OR "descriptor images"))
```

## SCOPUS-16 — Variante por proximidade

Rodada suplementar à 03; não substitui a busca ampla. O operador é próprio desta plataforma.

```text
TITLE-ABS-KEY(("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (handcrafted OR "hand-crafted" OR (geometric W/3 descriptor*) OR (local W/3 descriptor*)))
```

## Fontes da sintaxe

[Elsevier: busca avançada](https://service.elsevier.com/app/answers/detail/a_id/11365/supporthub/scopus/) e [complexidade e proximidade](https://service.elsevier.com/app/answers/detail/a_id/15137/supporthub/scopus/).
