# Protocolo: treino neutro e identificação sob oclusão

Proposta registrada em **07/11/2026** e avaliação executada em **16/11/2026**,
reutilizando os dez modelos neutros existentes, sem novo treinamento.
Consulte os [resultados e comandos de reprodução](cnn_oclusoes_resultados.md).
O texto abaixo especifica o protocolo; sua cópia anterior à inferência está
preservada como `protocol_at_freeze.md` junto aos resultados.
O inventário e a validação estrutural dos descritores foram realizados nas duas
origens indicadas abaixo. O ponto de partida é a
[CNN de três canais com quatro neutras](cnn_tres_canais.md).

## Pergunta e significado da classificação

A pergunta é: **a CNN treinada exclusivamente com aquisições neutras consegue
identificar as mesmas pessoas quando uma nova aquisição apresenta oclusão de
boca, olhos, cabelo ou óculos? Quanto a inclusão do registro na pipeline muda
esse comportamento?**

A variável prevista continua sendo a **identidade**, entre 58 pessoas conhecidas.
`O_MOUTH`, `O_EYE`, `O_HAIR` e `O_GLASSES` são condições de aquisição usadas para
separar os testes; não são quatro novas classes da CNN. Uma face de `bs047`,
por exemplo, deve continuar sendo classificada como `bs047` quando houver
oclusão. O modelo sempre retorna uma das 58 identidades, inclusive ao receber
uma pessoa de fora dessa lista. Rejeição de desconhecidos e verificação de
pares exigem outros protocolos.

A aprendizagem usa a estrutura FPFH das neutras. A hipótese é que atributos das
regiões ainda observáveis conservem informação de identidade suficiente. Isso
não garante robustez: a oclusão pode alterar os próprios descritores, a
vizinhança usada para calculá-los, o registro e a localização dos keypoints.
A CNN atual não recebe uma máscara de oclusão nem sabe explicitamente quais
regiões devem ser ignoradas. O teste mede essa transferência entre condições,
sem prometer que ela ocorrerá.

## Dados existentes e população elegível

As duas origens são preservadas como entradas de leitura:

```text
master-ufc/data/results/BOSPHORUS/experiments/
  bosphorus-neutrals-occlusions/
    feature_extraction/sparse_15/descriptors/
  bosphorus-neutrals-occlusions-no-registration/
    feature_extraction/sparse_15/descriptors/
```

Cada origem tem **680 descritores de 105 sujeitos**, com os mesmos IDs de
amostra nas duas condições. A população principal é fixada pelos **mesmos 58
sujeitos que possuem exatamente `N_N_0`, `N_N_1`, `N_N_2` e `N_N_3`**. Não se
exclui uma identidade por não ter determinada categoria de oclusão.

| Condição | Faces nos 105 sujeitos | Faces nos 58 sujeitos | Sujeitos com a condição entre os 58 |
| --- | ---: | ---: | ---: |
| Todas as neutras | 299 | 232 | 58 |
| `O_MOUTH_0` | 105 | 58 | 58 |
| `O_EYE_0` | 105 | 58 | 58 |
| `O_HAIR` (aquisição disponível) | 67 | 39 | 39 |
| `O_GLASSES_0` | 104 | 57 | 57 |
| Total | 680 | 444 | 58 |

Assim, o teste de oclusões principal tem **212 faces**. Somado ao controle
neutro reservado, são **270 faces de teste**, sem alterar as 58 saídas da CNN.
Em cada categoria de oclusão há uma aquisição por sujeito disponível.

Conferência de execução em 16/11/2026: nos 105 sujeitos, cabelo tem 66 arquivos
`O_HAIR_0` e um `bs003_O_HAIR_1`. `bs003` não pertence às 58 classes elegíveis;
as 39 aquisições de cabelo selecionadas são todas `O_HAIR_0`. Essa correção da
descrição do inventário não altera as partições ou a população planejadas.

Entre os 58 sujeitos, não existe `O_GLASSES_0` para `bs076`. Não existe
`O_HAIR_0` para:

```text
bs047 bs050 bs056 bs061 bs064 bs065 bs066 bs067 bs076 bs078
bs079 bs081 bs085 bs087 bs091 bs092 bs094 bs097 bs098
```

Há **39 sujeitos com todas as quatro categorias**; esse subconjunto permite
uma análise secundária equilibrada entre categorias, mantendo o classificador
original de 58 saídas. A análise principal aproveita todas as faces disponíveis
em cada categoria e declara seus denominadores.

O inventário leu os **1.360 arquivos PCD** das duas origens com o leitor existente
`src/feature_images/run_feature_images.py::read_fpfh`. Todos passaram nas
verificações de formato FPFH, forma `106 × 33`, valores finitos e não negativos e
massa positiva em cada bloco de 11 bins. Isso confirma validade estrutural;
não comprova correspondência anatômica correta nem ausência de artefatos.

## Partições fixas

| Partição | Aquisição por sujeito | Faces | Uso permitido |
| --- | --- | ---: | --- |
| Treino | `N_N_0`, `N_N_1` | 116 | Pesos e estatísticas por canal |
| Validação neutra | `N_N_2` | 58 | Scheduler, parada e seleção do checkpoint |
| Teste neutro de controle | `N_N_3` | 58 | Referência para a condição sem oclusão |
| Teste de boca | `O_MOUTH_0` | 58 | Avaliação final por condição |
| Teste de olhos | `O_EYE_0` | 58 | Avaliação final por condição |
| Teste de cabelo | `O_HAIR_0` | 39 | Avaliação final por condição |
| Teste de óculos | `O_GLASSES_0` | 57 | Avaliação final por condição |

As aquisições são disjuntas; as identidades se repetem por se tratar de
classificação fechada. O sufixo `_0` de uma oclusão não significa que a face seja
uma aquisição neutra de treino: a chave de uma amostra inclui identidade,
condição completa e número. Os antigos papéis `gallery/probe` não definem as
partições desta CNN.

**Nenhuma oclusão participa de gradientes, normalização ajustada, scheduler,
parada, seleção de época, escolha de arquitetura ou escolha de semente.** A
validação continua neutra porque a pergunta científica é a transferência de um
modelo desenvolvido apenas com neutras para condições ocluídas.

## Entrada, treinamento e comparação de registro

Manter a representação do experimento de referência: três histogramas FPFH de
11 bins por keypoint, normalização L1 independente em cada bloco e tensor
`3 × 106 × 11`. Calcular média e desvio padrão por canal somente nas 116 faces de
treino e congelá-los para validação e todos os testes. Não reajustar estatísticas
com um lote ocluído e não alterar a ordem dos keypoints ou bins.

A comparação principal tem dois braços:

| Braço | Fonte dos descritores de treino, validação e testes |
| --- | --- |
| Com registro | `bosphorus-neutrals-occlusions` |
| Sem registro | `bosphorus-neutrals-occlusions-no-registration` |

Cada braço treina seu próprio modelo e estima sua própria normalização, usando
as **mesmas aquisições de treino**. Comparar dois sistemas consistentes: treinar
e testar com registro versus treinar e testar sem registro. Treinar em uma
origem e testar na outra investigaria transferência entre pipelines e deve ser
um experimento adicional identificado separadamente.

Preservar arquitetura LeakyReLU, AdamW, batch size, limites de épocas,
regularização, scheduler, parada e tolerância definidos no experimento neutro.
Usar as mesmas sementes **`17, 29, 43, 71, 101`** em ambos os braços. Para cada
semente, escolher o checkpoint pela perda de validação neutra. Congelar todos os
checkpoints antes de calcular resultados de teste. Não juntar validação e treino
após a escolha e não escolher a melhor semente usando qualquer teste.

É possível avaliar os checkpoints neutros já existentes se classes, entrada,
normalização, arquitetura e origem forem compatíveis. Isso evita um novo treino
idêntico, mas os resultados precisam ser explicitamente identificados como
**extensão dos modelos existentes a novos testes de oclusão**. Registrar o hash
e a origem de cada checkpoint. Não há necessidade de treinar novamente só para
adicionar outras condições ao conjunto de teste.

A diferença entre os braços mede o efeito da inclusão do registro **na pipeline
herdada**, incluindo suas consequências nos descritores. Antes da avaliação,
comparar os contextos de execução e registrar diferenças adicionais de
pré-processamento, recorte, keypoints e extração. Se houver diferenças além do
registro, a interpretação não pode atribuir todo o efeito exclusivamente a ele.
No braço registrado, permanece a ressalva da máscara global CP-ICP construída
com as galerias `N_N_0` dos 105 sujeitos. Ela deve ser declarada como artefato
herdado; não é reconstruída silenciosamente para as 58 classes.

## Integridade, cobertura e pareamento

Antes de inferência, gerar um manifesto com identidade, ID completo da amostra,
condição, partição, classe, origem, caminho do descritor e hash. Validar unicidade
de IDs, mesma lista de classes nos checkpoints, correspondência dos três canais
ao FPFH e ausência de duplicação exata de tensores entre aquisições distintas
nas partições. Uma duplicação é investigada e registrada; não é removida
silenciosamente.

Os critérios estruturais usados no inventário devem ser reaplicados na exportação.
Não preencher NaN com zero, descartar keypoints ou converter uma falha de leitura
em predição. Uma falha inesperada bloqueia a publicação do resultado até ser
explicada; o manifesto deve manter a amostra e sua causa. Caso se adote análise
com amostras válidas, publicar cobertura e falhas por categoria e origem e usar
a interseção dos IDs válidos para a comparação pareada, declarando a mudança.

No inventário atual não houve falhas estruturais nem IDs ausentes entre os
braços. Isso não elimina a necessidade de conferir que os manifestos finais
contêm exatamente as mesmas amostras por condição. Ausência original de
`O_HAIR` ou `O_GLASSES` é disponibilidade do acervo, distinta de falha de extração.

## Métricas e perguntas que cada comparação responde

A medida principal é **acurácia top-1 por categoria**, sempre com acertos,
denominador e percentual. Reportar separadamente o teste neutro e as quatro
oclusões. Como medidas secundárias, usar top-5, entropia cruzada, matriz de
confusão `58 × 58` e relatório por identidade com suporte.

Em `O_HAIR` e `O_GLASSES`, algumas classes da saída têm suporte verdadeiro zero.
Para F1 macro, declarar expressamente o conjunto de classes usado na média:
reportar **F1 macro sobre as identidades com suporte positivo na categoria**,
calculado a partir da matriz completa de 58 classes. As previsões para uma das
58 classes continuam válidas como saídas e contam como erros quando incorretas.
Se também for exportado F1 macro sobre todas as 58 classes com zero para classes
sem suporte, rotulá-lo separadamente; ele não deve ser comparado sem ressalvas
entre categorias com coberturas diferentes. Com uma face por identidade
presente, recall macro sobre classes com suporte e acurácia coincidem.

Para cada semente e categoria `c`, definir `S_c` como os sujeitos com uma face
naquela categoria. Comparar a oclusão ao controle neutro **dos mesmos sujeitos**:

```text
queda_c = 100 × [acurácia(N_N_3 restrito a S_c) − acurácia(O_c)]
```

A unidade é ponto percentual; queda positiva significa piora sob oclusão.
Não subtrair automaticamente a taxa neutra de 58 sujeitos da taxa de cabelo de
39 sujeitos, pois isso mistura mudança de condição e de composição da população.
A aquisição neutra e a ocluída são aquisições reais distintas, não versões
artificiais da mesma captura; a diferença observada não isola apenas a área
ocluída de todas as demais variações de aquisição.

Para o efeito do registro, comparar por categoria, na mesma semente e IDs:

```text
efeito_registro_c = 100 × [acurácia(com registro, O_c) − acurácia(sem registro, O_c)]
```

Reportar também quantas faces mudam de erro para acerto e de acerto para erro.
Não basta comparar duas médias sem observar que as previsões são pareadas.

A média das quatro acurácias de oclusão dá peso igual às categorias. A acurácia
sobre todas as 212 faces dá mais peso às categorias com mais amostras; ambas
podem ser exportadas, com nomes e denominadores explícitos. A análise secundária
nos 39 sujeitos comuns às quatro categorias usa 156 faces e controla a
composição entre condições. O teste neutro permanece separado dos agregados de
oclusão, para não diluir a pergunta sobre robustez.

Reportar média e desvio padrão amostral entre sementes, sem tratar as repetições
como novas faces independentes. Para quantificar a variabilidade entre sujeitos
ou intervalos de diferenças, usar bootstrap pareado por sujeito, preservando
juntas suas condições, sementes e dois braços; fixar previamente 10.000
reamostragens e semente do bootstrap `20261107`. O intervalo é condicional a esse
acervo e a esse protocolo, não prova generalização populacional. Se houver testes
de hipótese, definir antes as comparações principais e o controle de múltiplas
comparações; não escolher categorias depois de ver os resultados.

## O que pode e o que não pode ser concluído

Um bom resultado indicará reconhecimento de **pessoas conhecidas sob uma condição
não usada no treinamento**. Não indicará reconhecimento de pessoas novas,
resistência a qualquer intensidade de oclusão ou capacidade de rejeitar
identidades desconhecidas. A disponibilidade menor de cabelo e óculos limita as
comparações diretas entre condições.

As faces `N_N_3` já foram avaliadas no experimento neutro. Esse controle é uma
referência histórica conhecida, e não um novo teste neutro independente. A
presente proposta foi formulada depois de observar resultados neutros. Seu
caráter deve ser relatado com transparência. Antes de consultar as métricas de
oclusão, congelar configuração, checkpoint, manifestos, exclusões e métricas.
Se resultados clássicos dessas mesmas oclusões já tiverem orientado escolhas,
registrar essa informação também; novos resultados não são automaticamente
uma validação externa independente.

Se um resultado de oclusão motivar alterações de arquitetura ou treinamento,
as mesmas oclusões passam a participar do desenvolvimento. Um estudo posterior
precisará reservar novas aquisições de avaliação ou definir uma separação externa
adequada. Máscaras artificiais, aumento com oclusões, validação com oclusões ou
modelos treinados também com oclusões são extensões possíveis, mas respondem a
perguntas diferentes e devem ser identificadas como novos experimentos.

Incluir os **105 sujeitos** exigiria outro desenho: 29 deles têm somente uma
neutra, 16 têm duas e dois têm três; não é possível dar a todos o mesmo esquema
individual de duas faces de treino, uma de validação e uma de teste neutro. Não
se deve duplicar aquisições para preencher partições. Um estudo com 105 classes
pode estudar outra estratégia de aprendizagem e seleção, mas precisa de regras
próprias e não deve ser misturado com a comparação principal de 58 classes.

## Implementação e artefatos da execução

O exportador e o carregador originais continuam dedicados às neutras. A extensão
foi implementada separadamente em `src/deep_learning/evaluate_occlusions.py`,
com auditoria em `occlusion_protocol.py`, análise pareada em
`occlusion_analysis.py` e relatório em `occlusion_plots.py`. Ela realiza:

1. Exportação de neutras e oclusões com condição explícita, mantendo `106 × 33` e a
   representação de três canais sem reinterpretar `_0` como partição de treino.
2. Construção das classes a partir da população neutra elegível; atribuição de todas as
   oclusões dessas classes a testes nomeados por categoria.
3. Reutilização dos checkpoints com treinamento e seleção inteiramente neutros,
   com avaliação nas cinco condições, sem atualizar pesos ou normalização.
4. Exportação de manifestos pareados, hashes, métricas por categoria e semente,
   previsões por face, matrizes de confusão, cobertura e comparações pareadas.
5. Produção de relatório com a tabela de cinco condições nos dois braços, a queda
   em relação ao controle neutro pareado, a análise dos 39 sujeitos comuns e as
   ressalvas de disponibilidade e de reutilização dos modelos e controles.

Foi usado o diretório novo `data/results/BOSPHORUS/experiments/cnn3-neutral-trained-occlusions/`,
preservando resultados neutros e dados de `master-ufc`. A execução inclui as
10.000 reamostragens por sujeito planejadas. Treino e validação aparecem nos
manifestos para auditoria; somente as 270 aquisições de teste por braço foram
submetidas à inferência.
