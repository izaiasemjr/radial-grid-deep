# Strings — Acervos digitais da UFC

Data de elaboração: 07/11/2026. Consulte o [protocolo](README.md).

[Acervos Digitais da UFC](https://biblioteca.ufc.br/pt/acervos-digitais/) é uma página de acesso a serviços, não uma base com uma sintaxe única. Para teses, dissertações e produção local, comece pelo [Repositório Institucional](https://repositorio.ufc.br/). Para ampliar a literatura cinzenta brasileira, acesse também a [BDTD](https://bdtd.ibict.br/), indicada pela biblioteca. Bases comerciais acessadas pela UFC devem receber a sintaxe do fornecedor.

## Consultas portáveis para o Repositório Institucional

Execute cada linha separadamente no campo geral, inicialmente em todo o repositório, sem limitar ao programa de Teleinformática. As linhas sem aspas são combinações de palavras, não comandos de campo. Não pressupõem suporte a truncamento ou proximidade. Registre como a interface interpretou os termos; se não houver busca por frase, remova as aspas e registre a alteração.

### UFC-01 — Reconhecimento facial 3D, abrangente

```text
reconhecimento facial 3D
```

### UFC-02 — Variante tridimensional

```text
reconhecimento facial tridimensional
```

### UFC-03 — Variante em inglês

```text
3D face recognition
```

### UFC-04 — Oclusões em português

```text
reconhecimento facial oclusão
```

### UFC-05 — Oclusões em inglês

```text
face recognition occlusion
```

### UFC-06 — Rede neural em português

```text
reconhecimento facial redes neurais
```

### UFC-07 — Aprendizado profundo

```text
reconhecimento facial aprendizado profundo
```

### UFC-08 — Híbridos em português

```text
reconhecimento facial híbrido
```

### UFC-09 — Híbridos em inglês

```text
face recognition hybrid
```

### UFC-10 — Descritor exato

```text
FPFH
```

### UFC-11 — Nome extenso do descritor

```text
"fast point feature histograms"
```

### UFC-12 — Representação em histogramas

```text
reconhecimento facial histogramas
```

### UFC-13 — Amostragem radial

```text
reconhecimento facial radial
```

### UFC-14 — Conjunto de dados

```text
Bosphorus
```

### UFC-15 — Topologia da nuvem

```text
reconhecimento facial nuvem pontos
```

### UFC-16 — Convoluções sobre descritores

```text
face recognition descriptor images
```

### UFC-17 — Poucos exemplos

```text
reconhecimento facial poucas amostras
```

### UFC-18 — Grafo

```text
reconhecimento facial grafos
```

## Combinações booleanas condicionais

Use as expressões abaixo somente se a ajuda da interface ativa confirmar AND/OR e parênteses. Não foi possível verificar essa capacidade no repositório durante esta preparação. Se houver apenas construtor por campos, reproduza os grupos em linhas; se não houver OR, execute as variantes simples acima e una os registros.

### UFC-19 — Núcleo híbrido em português

```text
("reconhecimento facial" OR "reconhecimento de faces") AND (3D OR tridimensional OR "nuvem de pontos") AND ("redes neurais" OR "aprendizado profundo" OR "aprendizagem profunda") AND (híbrido OR híbrida OR descritores OR histogramas OR FPFH)
```

### UFC-20 — Núcleo híbrido em inglês

```text
("face recognition" OR "facial recognition") AND (3D OR "point cloud" OR "depth image") AND ("deep learning" OR "neural network" OR CNN) AND (hybrid OR handcrafted OR "hand-crafted" OR FPFH OR "descriptor images")
```

### UFC-21 — Oclusões em português e inglês

```text
("reconhecimento facial" OR "face recognition") AND (oclusão OR oclusões OR occlusion OR occluded) AND (3D OR tridimensional OR "point cloud")
```

## Controle de cobertura local

Busque pelo título abaixo e confira se recupera [a dissertação de 2020](https://repositorio.ufc.br/handle/riufc/58127), cujo registro foi localizado na preparação. Ela serve como controle de recuperação e fonte de vocabulário, não como novidade da revisão:

```text
"Um estudo sobre reconhecimento facial 3D tolerante a oclusão e baseado em histogramas de atributos"
```

## Busca complementar na web

Se a busca interna estiver indisponível, estas consultas em buscador web ajudam a localizar registros. `site:` pertence ao buscador, não à busca do repositório. A cobertura web é incompleta; registre a plataforma separadamente.

```text
site:repositorio.ufc.br "reconhecimento facial" "redes neurais"
```

```text
site:repositorio.ufc.br "reconhecimento facial" "oclusão"
```

```text
site:repositorio.ufc.br "FPFH"
```

## BDTD e outros serviços dos acervos

Reutilize as consultas curtas UFC-01 a UFC-18 na BDTD, conferindo os campos e operadores da interface. Repositório UFC e BDTD devem ter entradas separadas no registro, pois não cobrem a mesma população. Livros ajudam na fundamentação; artigos de conferência, periódicos e teses são prioritários para verificar abordagens e protocolos recentes.

Fonte institucional: [página de acervos da biblioteca](https://biblioteca.ufc.br/pt/acervos-digitais/). A página apresentou instabilidade na leitura direta; a identificação dos serviços foi conferida no conteúdo indexado da própria UFC. Nenhuma lista de resultados de busca interna foi exportada nesta etapa.
