# Strings — Web of Science Core Collection

Data de elaboração: 07/11/2026. Consulte o [protocolo](README.md).

Selecione **Web of Science Core Collection** e o construtor de consultas avançadas/Query Builder. `TS=` pesquisa Topic (título, resumo, palavras-chave do autor e Keywords Plus); isso pode produzir resultados diferentes da Scopus. Registre os índices disponíveis na sua assinatura, incluindo cobertura de conferências quando houver.

Faça primeiro a rodada sem limite temporal. Na atualização, use o filtro de anos **2021–2026**, registrando a data real e o estado de Exact Search. Estas consultas foram elaboradas com a documentação oficial, mas não executadas em uma sessão institucional. Não transportar `TS=` para outras coleções sem conferir seus campos.

## WEB_OF_SCIENCE-01 — Panorama e revisões

Mapear taxonomias, bases e protocolos antes de restringir a redes híbridas.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=(survey OR review OR "state of the art")
```

## WEB_OF_SCIENCE-02 — Redes neurais para reconhecimento facial 3D

Busca de alta cobertura para métodos aprendidos; inclui os comparadores sobre dados geométricos brutos.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)
```

## WEB_OF_SCIENCE-03 — Híbridos clássicos + redes

Núcleo da revisão. Não exigir a palavra hybrid: muitos trabalhos descrevem apenas a representação.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=(hybrid OR handcrafted OR "hand-crafted" OR "hand crafted" OR "engineered features" OR "geometric descriptor" OR "geometric descriptors" OR "local descriptor" OR "local descriptors" OR "feature fusion" OR "descriptor image" OR "descriptor images" OR "feature tensor")
```

## WEB_OF_SCIENCE-04 — Descritores específicos + redes

Encontrar FPFH e descritores próximos. Fazer também uma rodada substituindo o último bloco por (FPFH OR "fast point feature histogram" OR "fast point feature histograms").

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=(FPFH OR "fast point feature histogram" OR "fast point feature histograms" OR PFH OR SHOT OR "surface normal" OR "surface normals" OR "local binary pattern" OR "local binary patterns" OR 3DLBP OR "local covariance")
```

## WEB_OF_SCIENCE-05 — Descritores como imagens ou tensores

Prioridade para a entrada 106×33 e a separação dos três histogramas em canais.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=("descriptor image" OR "descriptor images" OR "feature image" OR "feature images" OR "feature map" OR "feature maps" OR "feature tensor" OR "histogram image" OR "histogram images" OR "geometric image" OR "geometry image")
```

## WEB_OF_SCIENCE-06 — Oclusão com redes

Cobrir robustez aprendida sem exigir descritor clássico nem hybrid.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=(occlusion OR occlusions OR occluded OR "partial face" OR "partial faces" OR "partial matching" OR "missing data" OR "missing points" OR "incomplete point cloud")
```

## WEB_OF_SCIENCE-07 — Híbridos sob oclusão

Consulta específica; complementar 03 e 06, sem substituir nenhuma delas.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=(hybrid OR handcrafted OR "hand-crafted" OR "hand crafted" OR "engineered features" OR "geometric descriptor" OR "geometric descriptors" OR "local descriptor" OR "local descriptors" OR "feature fusion" OR "descriptor image" OR "descriptor images" OR "feature tensor") AND TS=(occlusion OR occlusions OR occluded OR "partial face" OR "partial faces" OR "partial matching" OR "missing data" OR "missing points" OR "incomplete point cloud")
```

## WEB_OF_SCIENCE-08 — Seleção, atenção e correspondências

Localizar alternativas aprendidas à média das k menores distâncias. Inspecionar também oclusão nos resultados.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=(attention OR "feature weighting" OR "region selection" OR "local matching" OR "learned matching" OR "correspondence learning" OR "visibility mask" OR "occlusion aware" OR "occlusion-aware" OR "top-k" OR pooling)
```

## WEB_OF_SCIENCE-09 — Aprendizado com poucos dados

Investigar a restrição de poucas aquisições por sujeito e o custo de pré-treinamento externo.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=("small sample" OR "small dataset" OR "limited data" OR "few shot" OR "few-shot" OR "one shot" OR "one-shot" OR "single sample" OR "single-sample" OR "transfer learning" OR "self supervised" OR "self-supervised" OR "data augmentation")
```

## WEB_OF_SCIENCE-10 — Embeddings e aprendizado de distância

Separar classificação fechada de identificação por galeria/probe e generalização a novas identidades.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=("metric learning" OR siamese OR triplet OR contrastive OR embedding OR embeddings OR ArcFace OR "angular margin" OR "nearest neighbor" OR "nearest neighbour")
```

## WEB_OF_SCIENCE-11 — Topologia, conjuntos e grafos

Comparar a CNN tabular com codificação por ponto, posição, anéis e vizinhanças geométricas.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=("graph neural network" OR "graph convolutional network" OR "graph convolution" OR PointNet OR PointNet++ OR DGCNN OR EdgeConv OR "point transformer" OR "set transformer" OR "positional encoding" OR "radial grid" OR "radial sampling" OR "concentric rings" OR "radial curves")
```

## WEB_OF_SCIENCE-12 — Bases e protocolos comparáveis

A base substitui o bloco geométrico para recuperar resumos que não repetem 3D. FRGC e BU-3DFE exigem triagem da modalidade e tarefa.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(Bosphorus OR "FRGC" OR "BU-3DFE" OR "3D-TEC" OR "Lock3DFace" OR "UMB-DB" OR UMBDB) AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)
```

## WEB_OF_SCIENCE-13 — Eficiência e custo total

Conferir custo incluindo registro, normais, FPFH, treinamento e inferência, além do tamanho da galeria.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=(3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=(lightweight OR efficient OR efficiency OR compact OR latency OR "computational cost" OR "real time" OR "real-time")
```

## WEB_OF_SCIENCE-14 — Transferência de método fora do domínio facial

Expansão metodológica para descritores fixos + redes em outras tarefas 3D. Manter em grupo separado, sem tratar como evidência direta de reconhecimento facial.

```text
TS=("point cloud" OR "point clouds" OR "3D shape" OR "3D shapes") AND TS=(FPFH OR "fast point feature histogram" OR "fast point feature histograms" OR SHOT) AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)
```

## WEB_OF_SCIENCE-15 — Híbridos em reconhecimento facial 2D ou multimodal

Expansão deliberada sem exigir 3D. Classificar modalidade e verificar o que pode ser transferido para FPFH; não comparar percentuais diretamente.

```text
TS=("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND TS=("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND TS=(handcrafted OR "hand-crafted" OR "feature fusion" OR "descriptor image" OR "descriptor images")
```

## WEB_OF_SCIENCE-16 — Variante por proximidade

Rodada suplementar à 03; não substitui a busca ampla. O operador é próprio desta plataforma.

```text
TS=(("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (handcrafted OR "hand-crafted" OR (geometric NEAR/3 descriptor*) OR (local NEAR/3 descriptor*)))
```

## Fontes da sintaxe

[Clarivate: campos de busca](https://webofscience.zendesk.com/hc/en-us/articles/26916347018257-Web-of-Science-Core-Collection-Advanced-Search-Field-Tags), [operadores](https://webofscience.zendesk.com/hc/en-us/articles/20016122409105-Search-Operators) e [construtor avançado](https://webofscience.zendesk.com/hc/en-us/articles/20130361503249-Advanced-Search-Query-Builder).
