# Busca bibliográfica: Radial Grid + FPFH + redes neurais

Elaborado em **07/11/2026**, com base no artigo, na modelagem e na implementação local. Este material prepara a busca profunda; não constitui uma revisão concluída nem uma afirmação sobre qual é o estado da arte em novembro de 2026. As strings não foram executadas nas sessões institucionais das bases. A consulta pública feita nesta preparação verificou documentação, vocabulário e alguns trabalhos de partida; não produziu contagens bibliométricas.

## Arquivos e ordem de uso

| Arquivo | Uso |
| --- | --- |
| [capes.md](capes.md) | 15 consultas booleanas para descoberta no Portal CAPES |
| [ufc.md](ufc.md) | 18 consultas curtas, 3 booleanas condicionais, controle local e alternativas web |
| [web_of_science.md](web_of_science.md) | 16 consultas com `TS=` para Core Collection |
| [scopus.md](scopus.md) | 16 consultas com `TITLE-ABS-KEY` |
| [registro_buscas.csv](registro_buscas.csv) | Planilha vazia para documentar cada execução e exportação |

Comece por 01, 02, 03, 05 e 06 em Scopus e Web of Science; prossiga com 04 e 07–13. Use 14–15 para transferência metodológica e 16 como variante por proximidade. Repita as famílias relevantes no Portal CAPES. Na UFC, execute primeiro as consultas abrangentes e as de FPFH/Bosphorus, depois as específicas. IDs iguais de 01 a 15 representam a mesma intenção nas três plataformas, mas os campos de busca não são idênticos.

## Contexto que orientou as consultas

O artigo [Occlusion-tolerant 3D face recognition using dynamically filtered local geometric descriptors](../../../master-ufc/face-recognition-oclusion.pdf) trabalha com geometria de nuvens faciais: pré-processamento, alinhamento UPS, seleção radial/SIFT/ISS, FPFH de 33 dimensões e filtragem de correspondências. O protocolo principal contém 680 scans Bosphorus de 105 sujeitos: 105 neutras de galeria e 575 probes, sendo 194 neutras e 381 com oclusão.

A decisão principal é uma identificação por menor dissimilaridade: calcula-se L1 entre descritores locais, retêm-se as k menores distâncias de cada par probe–galeria e agrega-se a evidência. Na grade radial as correspondências são indexadas; SIFT/ISS exigem correspondências entre descritores. Portanto, a busca não se limita a KNN sobre um vetor facial concatenado. O k de correspondências também não é o número de vizinhos de um classificador KNN.

A [modelagem híbrida](../modelagem_hibrida.md) preserva o extrator clássico e aprende sobre 106 FPFH ordenados pela grade: `106 × 33`, reorganizados em `3 × 106 × 11`. A [CNN implementada](../cnn_tres_canais.md) recebe descritores fixos, sem gradientes no FPFH. O [modelo](../../src/deep_learning/model.py) é uma CNN compacta e o [protocolo](../../src/deep_learning/protocol.py) seleciona 58 pessoas com quatro neutras: duas aquisições de treino, uma de validação e uma de teste. Os [testes de atributos](../../tests/test_feature_images.py) verificam forma, preservação de valores e ordem; os [testes de aprendizado](../../tests/test_deep_learning.py) incluem separação de aquisições e normalização ajustada só no treino.

Isso sustenta quatro perguntas científicas diferentes:

1. Aprender um classificador sobre FPFH melhora a identificação sob o mesmo protocolo e orçamento de dados?
2. Aprender seleção, atenção ou agregação local melhora a tolerância à oclusão em relação ao filtro clássico das k menores distâncias?
3. Descritores geométricos fixos ajudam quando há pouco treinamento, mudanças de resolução ou mudança de base?
4. Uma rede que respeita posições/anéis/vizinhanças generaliza melhor do que uma CNN aplicada à matriz de histogramas?

O experimento atual com neutras não responde à segunda pergunta. Sua classificação fechada de 58 identidades também não pode ser comparada diretamente ao rank-1 do artigo sobre 105 identidades e probes ocluídas.

## O que contará como abordagem híbrida

| Categoria de leitura | Estrutura | Relação com o projeto |
| --- | --- | --- |
| H1 — descritor fixo → rede | FPFH/3DLBP/curvatura/histogramas → MLP/CNN/encoder | Mais próxima da implementação atual |
| H2 — fusão de representações | Atributos clássicos + atributos aprendidos em paralelo | Testa complementaridade; exige ablação das duas partes |
| H3 — agregação ou matching aprendido | Descritores locais → pesos/atenção/grafo/métrica | Mais próxima da contribuição sobre oclusão e seleção dinâmica |
| H4 — representação aprendida → decisão clássica | Rede → embedding → NN/SVM | Comparador relevante; a parte clássica está na decisão |
| H5 — híbrido em outro sentido | RGB + profundidade; CNN + Transformer; reconstrução + reconhecimento | Registrar explicitamente o significado; não assumir que usa descritores manuais |

Não exigir `hybrid` em todas as buscas. `handcrafted`, `hand-crafted`, `descriptor images`, `feature tensor`, `geometric descriptors` e nomes dos descritores recuperam trabalhos que não se apresentam como híbridos. Também não exigir oclusão em todas as consultas: trabalhos próximos podem focar resolução, expressão ou transferência.

A concatenação de histogramas em uma matriz não garante uma vizinhança apropriada à convolução. Investigue como cada artigo organiza canais, posições, bins e regiões, e se compara essa organização com MLP, conjuntos ou grafos. Não limite a busca às dimensões 106×33, à expressão Radial Grid ou ao dataset Bosphorus.

## Execução reproduzível

1. **Cobertura histórica:** rode sem restrição inicial de ano. Não exclua conferências: métodos relevantes de visão e aprendizado podem aparecer primeiro nesses veículos. Inclua teses/dissertações para contexto e referências. Não filtre apenas acesso aberto, idioma inglês ou uma área de indexação.
2. **Atualização:** execute uma rodada adicional de 2021 até a data real da busca. Para uma execução em 07/11/2026, use anos 2021–2026 e registre essa data; 2026 é um ano parcial. Recupere também trabalhos antigos essenciais por referências. Registre preprints e versões publicadas como versões do mesmo estudo.
3. **Calibração:** tente localizar os trabalhos de partida abaixo por título/DOI e depois pelas consultas temáticas. Se não aparecerem, verifique cobertura da coleção, metadados, filtros e vocabulário. Uma busca por título bem-sucedida não valida sozinha a busca temática.
4. **Exportação:** salve RIS/BibTeX e, quando possível, CSV com resumo, palavras-chave, DOI e referências. Preencha uma linha de `registro_buscas.csv` por consulta/rodada, com a expressão realmente executada, campos, filtros, total e arquivo exportado. Esses valores estão vazios porque a execução será feita nas bases.
5. **Deduplicação:** una os resultados por DOI normalizado e depois título/autor/ano. Preserve todas as origens e IDs das consultas; inspeccione manualmente títulos próximos e versões. Não some resultados brutos de CAPES, Scopus, WoS e repositórios como estudos distintos.
6. **Rastreamento de citações:** faça busca retrospectiva e prospectiva dos estudos mais próximos. Repita com artigos recentes e revisões até as rodadas deixarem de acrescentar famílias de método relevantes; documente a regra de parada. Guarde a origem de cada inclusão por citação.

Aspas, stemming e cobertura variam entre fornecedores. As consultas evitam truncamento nas famílias comuns; apenas a variante por proximidade usa `descriptor*`. Se uma interface limitar o tamanho, divida blocos de sinônimos em consultas menores e faça a união dos resultados. Não conecte as 15 famílias com AND: elas são rotas complementares, não critérios obrigatórios simultâneos.

## Triagem e extração para decidir se a pesquisa compensa

Priorize reconhecimento de identidade sobre geometria 3D real/de profundidade e híbridos H1–H3. Separe métodos 2D, RGB-D, reconstrução monocular, detecção facial, landmarks, expressão facial e anti-spoofing: podem fornecer ideias, mas medem tarefas ou modalidades distintas. Evite `NOT` agressivo na busca inicial; um artigo de identidade pode mencionar essas tarefas no resumo.

Para cada estudo selecionado, registre:

| Dimensão | Evidência a extrair |
| --- | --- |
| Tarefa e modalidade | Identificação/verificação/classificação fechada; nuvem, malha, profundidade, RGB ou combinação |
| Hibridização | Parte fixa e parte aprendida; H1–H5; possibilidade de retropropagar pelo descritor |
| Representação | Descritor, quantidade de pontos, organização em tensor/grafo/conjunto e informação de posição |
| Dados | Bases, sujeitos, aquisições, população de treino externo e sobreposição de identidades |
| Protocolo | Separação por aquisição ou identidade; galeria/probe; número de amostras de matrícula |
| Oclusões | Reais/sintéticas; tipos e severidade; presença de scans ocluídos no treino e no teste |
| Comparação | Mesmo split, referência de registro, pré-processamento, quantidade de treino e orçamento de ajuste |
| Ablações | Clássico sozinho, rede sozinha, híbrido; descritor/posição/atenção/máscara; bruto versus normalizado |
| Métricas | Rank-1/CMC para identificação; TAR em FAR declarado ou EER para verificação; acurácia/F1 para classificação |
| Custo | Registro + normais + descritores + rede + matching, hardware, memória, parâmetros, tamanho da galeria e treino |
| Incerteza | Sementes, splits, números absolutos, dispersão; unidade de reamostragem e ausência de vazamento |
| Reprodutibilidade | Código, pesos, dados acessíveis, protocolo completo e possibilidade de reproduzir a ablação |

Classifique os resultados como **ganho demonstrado sob comparação controlada**, **ganho sugerido com fatores de confusão** ou **evidência insuficiente**. Falta de ablação não prova que o descritor é inútil; deixa sua contribuição sem isolamento.

A decisão de continuar deve considerar ganho útil em pelo menos um eixo — robustez à oclusão, eficiência, necessidade de dados ou generalização — sob condições comparáveis. Um percentual maior em outra população não basta. Para o projeto, os comparadores mais informativos seriam o matching clássico, uma MLP sobre os mesmos FPFH, a CNN atual e uma agregação local aprendida, avaliados com protocolo comum. Nenhum desses resultados futuros está pressuposto aqui.

## Trabalhos de partida e controles de vocabulário

Estes itens ajudam a iniciar a busca; não são uma seleção exaustiva nem um ranking de desempenho.

- **Cardia Neto et al. (2023), Learning Streamed Attention Network from Descriptor Images for Cross-resolution 3D Face Recognition**, DOI `10.1145/3527158`. O [registro institucional dos autores](https://flore.unifi.it/handle/2158/1263263) descreve descritores de superfície derivados de 3DLBP em quatro canais, CNN e atenção. É um antecedente próximo para descritor fixo → imagem → rede; seu foco em resolução exige conferir a transferência para oclusão e FPFH. Procurar por 03 e 05 e acompanhar suas citações. O resumo foi consultado; o texto integral não foi analisado nesta preparação.
- **Jing, Lu e Gao (2023), 3D face recognition: A comprehensive survey in 2022**, DOI `10.1007/s41095-022-0317-1`. A [página da editora](https://link.springer.com/article/10.1007/s41095-022-0317-1) fornece panorama de métodos clássicos e aprendidos e referências para ampliar o vocabulário; seu recorte temporal não substitui a atualização de 2023–2026. Usar como controle da família 01.
- **Machado Júnior (2020), Um estudo sobre reconhecimento facial 3D tolerante a oclusão e baseado em histogramas de atributos**. O [registro da UFC](https://repositorio.ufc.br/handle/riufc/58127) foi localizado e serve como controle local. Não contar a dissertação e o artigo automaticamente como evidências experimentais independentes.

A bibliografia do PDF local também fornece candidatos para rastreamento — especialmente redes sob oclusão e fusão de atributos — cujos metadados e protocolos devem ser verificados nas bases antes da inclusão. A proximidade de termos no título não demonstra equivalência com a abordagem proposta.
