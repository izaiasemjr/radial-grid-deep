# Strings — Portal de Periódicos CAPES

Data de elaboração: 07/11/2026. Consulte o [protocolo](README.md) antes da execução.

Use a busca por assunto/acervo e sua busca avançada, quando disponível. As consultas abaixo usam somente AND, OR, parênteses e aspas, sem campos exclusivos de outras bases. Se houver escolha de campo, priorize título/resumo/assunto; registre o campo efetivamente oferecido. Em interfaces que pesquisam texto completo, haverá mais ruído.

O Portal é um ponto de descoberta e acesso a várias coleções. Ao abrir Scopus ou Web of Science por ele, use os arquivos específicos dessas bases e registre a plataforma de execução. Evite contar novamente o mesmo artigo como evidência independente.

A página inicial e o PDF do guia CAPES bloquearam a leitura automatizada (403). O índice público do guia de 2025 confirma orientação sobre operadores booleanos, mas estas strings não foram executadas na interface autenticada. Se uma expressão longa falhar, divida os OR em buscas menores e una as exportações; não remova sinônimos silenciosamente.

## CAPES-01 — Panorama e revisões

Mapear taxonomias, bases e protocolos antes de restringir a redes híbridas.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND (survey OR review OR "state of the art")
```

## CAPES-02 — Redes neurais para reconhecimento facial 3D

Busca de alta cobertura para métodos aprendidos; inclui os comparadores sobre dados geométricos brutos.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)
```

## CAPES-03 — Híbridos clássicos + redes

Núcleo da revisão. Não exigir a palavra hybrid: muitos trabalhos descrevem apenas a representação.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (hybrid OR handcrafted OR "hand-crafted" OR "hand crafted" OR "engineered features" OR "geometric descriptor" OR "geometric descriptors" OR "local descriptor" OR "local descriptors" OR "feature fusion" OR "descriptor image" OR "descriptor images" OR "feature tensor")
```

## CAPES-04 — Descritores específicos + redes

Encontrar FPFH e descritores próximos. Fazer também uma rodada substituindo o último bloco por (FPFH OR "fast point feature histogram" OR "fast point feature histograms").

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (FPFH OR "fast point feature histogram" OR "fast point feature histograms" OR PFH OR SHOT OR "surface normal" OR "surface normals" OR "local binary pattern" OR "local binary patterns" OR 3DLBP OR "local covariance")
```

## CAPES-05 — Descritores como imagens ou tensores

Prioridade para a entrada 106×33 e a separação dos três histogramas em canais.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND ("descriptor image" OR "descriptor images" OR "feature image" OR "feature images" OR "feature map" OR "feature maps" OR "feature tensor" OR "histogram image" OR "histogram images" OR "geometric image" OR "geometry image")
```

## CAPES-06 — Oclusão com redes

Cobrir robustez aprendida sem exigir descritor clássico nem hybrid.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (occlusion OR occlusions OR occluded OR "partial face" OR "partial faces" OR "partial matching" OR "missing data" OR "missing points" OR "incomplete point cloud")
```

## CAPES-07 — Híbridos sob oclusão

Consulta específica; complementar 03 e 06, sem substituir nenhuma delas.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (hybrid OR handcrafted OR "hand-crafted" OR "hand crafted" OR "engineered features" OR "geometric descriptor" OR "geometric descriptors" OR "local descriptor" OR "local descriptors" OR "feature fusion" OR "descriptor image" OR "descriptor images" OR "feature tensor") AND (occlusion OR occlusions OR occluded OR "partial face" OR "partial faces" OR "partial matching" OR "missing data" OR "missing points" OR "incomplete point cloud")
```

## CAPES-08 — Seleção, atenção e correspondências

Localizar alternativas aprendidas à média das k menores distâncias. Inspecionar também oclusão nos resultados.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (attention OR "feature weighting" OR "region selection" OR "local matching" OR "learned matching" OR "correspondence learning" OR "visibility mask" OR "occlusion aware" OR "occlusion-aware" OR "top-k" OR pooling)
```

## CAPES-09 — Aprendizado com poucos dados

Investigar a restrição de poucas aquisições por sujeito e o custo de pré-treinamento externo.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND ("small sample" OR "small dataset" OR "limited data" OR "few shot" OR "few-shot" OR "one shot" OR "one-shot" OR "single sample" OR "single-sample" OR "transfer learning" OR "self supervised" OR "self-supervised" OR "data augmentation")
```

## CAPES-10 — Embeddings e aprendizado de distância

Separar classificação fechada de identificação por galeria/probe e generalização a novas identidades.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND ("metric learning" OR siamese OR triplet OR contrastive OR embedding OR embeddings OR ArcFace OR "angular margin" OR "nearest neighbor" OR "nearest neighbour")
```

## CAPES-11 — Topologia, conjuntos e grafos

Comparar a CNN tabular com codificação por ponto, posição, anéis e vizinhanças geométricas.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND ("graph neural network" OR "graph convolutional network" OR "graph convolution" OR PointNet OR PointNet++ OR DGCNN OR EdgeConv OR "point transformer" OR "set transformer" OR "positional encoding" OR "radial grid" OR "radial sampling" OR "concentric rings" OR "radial curves")
```

## CAPES-12 — Bases e protocolos comparáveis

A base substitui o bloco geométrico para recuperar resumos que não repetem 3D. FRGC e BU-3DFE exigem triagem da modalidade e tarefa.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (Bosphorus OR "FRGC" OR "BU-3DFE" OR "3D-TEC" OR "Lock3DFace" OR "UMB-DB" OR UMBDB) AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)
```

## CAPES-13 — Eficiência e custo total

Conferir custo incluindo registro, normais, FPFH, treinamento e inferência, além do tamanho da galeria.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND (3D OR "3-D" OR "three dimensional" OR "three-dimensional" OR "point cloud" OR "point clouds" OR "depth image" OR "depth images" OR "range image" OR "range images" OR "facial surface" OR "facial surfaces") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (lightweight OR efficient OR efficiency OR compact OR latency OR "computational cost" OR "real time" OR "real-time")
```

## CAPES-14 — Transferência de método fora do domínio facial

Expansão metodológica para descritores fixos + redes em outras tarefas 3D. Manter em grupo separado, sem tratar como evidência direta de reconhecimento facial.

```text
("point cloud" OR "point clouds" OR "3D shape" OR "3D shapes") AND (FPFH OR "fast point feature histogram" OR "fast point feature histograms" OR SHOT) AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN)
```

## CAPES-15 — Híbridos em reconhecimento facial 2D ou multimodal

Expansão deliberada sem exigir 3D. Classificar modalidade e verificar o que pode ser transferido para FPFH; não comparar percentuais diretamente.

```text
("face recognition" OR "facial recognition" OR "face identification" OR "face verification") AND ("deep learning" OR "neural network" OR "neural networks" OR CNN OR "convolutional neural network" OR transformer OR PointNet OR DGCNN) AND (handcrafted OR "hand-crafted" OR "feature fusion" OR "descriptor image" OR "descriptor images")
```

## Fontes da sintaxe

[Portal CAPES](https://www.periodicos.capes.gov.br/) e [guia rápido CAPES 2025](https://www.periodicos.capes.gov.br/images/documents/Guia%20r%C3%A1pido%20do%20Portal%20de%20Peri%C3%B3dicos_2025.pdf). Limitações de acesso descritas acima.
