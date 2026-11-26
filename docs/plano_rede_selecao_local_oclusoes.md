# Plano: seleção local aprendida para identificação sob oclusão

Elaborado em **16/11/2026**, a partir do
[relatório de oclusões](../data/results/BOSPHORUS/experiments/cnn3-neutral-trained-occlusions/REPORT.md),
da [modelagem híbrida](modelagem_hibrida.md) e do matching em `master-ufc`.
O desenho abaixo registra a proposta original. A primeira implementação foi
executada em **16/11/2026**, com 60 treinamentos e
[resultados documentados separadamente](rede_selecao_local_resultados.md).
A cópia anterior ao treinamento está preservada como `protocol_before_training.md`
na pasta da bateria. As extensões de correspondência flexível e corrupção
diretamente nas nuvens continuam propostas; não foram executadas nessa versão.

## 1. Proposta central

Substituir a agregação global da CNN por uma **rede compacta de comparação
local entre probe e galeria**, que aprenda:

1. uma representação para cada FPFH de 33 dimensões;
2. quanto confiar no descritor naquela comparação;
3. quanto aquela evidência local deve participar da identificação.

As decisões locais devem ocorrer **antes de misturar toda a face**. A rede
compara a probe com cada identidade candidata e combina as evidências com
pesos contínuos aprendidos. Não há um `k` fixo de descritores selecionados.

A primeira versão deve manter as correspondências indexadas do Radial Grid.
Uma segunda versão poderá aprender correspondências locais flexíveis. Separar
essas etapas permite distinguir **selecionar correspondências confiáveis** de
**descobrir quais descritores correspondem entre si**.

A principal hipótese é que representações locais e uma agregação que tolere
evidências contaminadas transfiram melhor para oclusões que um vetor global.
Isso precisa ser demonstrado: trocar CNN por atenção, por si só, não garante
que os pesos aprendidos identifiquem oclusões reais.

## 2. O que os resultados atuais permitem afirmar

Com registro, a acurácia caiu de **94,48% nas neutras** para **41,60% nas 212
oclusões reunidas**. Por condição, foi 17,93% em boca, 47,24% em olhos, 31,28%
em cabelo e 67,02% em óculos. São médias das mesmas cinco sementes, não novos
testes independentes. O subconjunto comum de 39 sujeitos teve 38,21% nas
oclusões com registro e 37,95% sem registro.

A CNN atual aplica convoluções, pooling e uma cabeça global. Ela não conserva
uma comparação explícita entre cada descritor da probe e sua referência
neutra. Seu dropout atua no vetor de 64 dimensões, **depois** da agregação;
isso é diferente de aprender a ignorar regiões de entrada degradadas.

O resultado evidencia dificuldade de transferência entre condições, mas não
isola a causa. Oclusões podem alterar o registro, o keypoint escolhido e as
vizinhanças usadas no FPFH. Uma rede que descarta atributos pode ajudar apenas
quando permanece evidência de identidade suficiente nas regiões observadas.

## 3. Relação exata com o método clássico

Os arquivos locais consultados foram:

- [`matching_batch.cpp`](../../master-ufc/src/matching/matching_batch.cpp),
  funções `fixed_scores` e `dynamic_scores`, ordenação e agregação dos escores;
- [README do matching](../../master-ufc/src/matching/README.md);
- [configuração original](../../master-ufc/configs/experiments/bosphorus_neutrals_occlusions.yaml);
- [auto-k por desvio padrão](../../master-ufc/docs/bosphorus_neutrals_occlusions_auto_k.md)
  e [auto-k incremental](../../master-ufc/docs/bosphorus_neutrals_occlusions_auto_k_increment.md).

Há duas operações distintas no código:

| Operação | Significado |
| --- | --- |
| Correspondência `fixed` | Compara o descritor `i` da probe ao descritor `i` da galeria |
| Correspondência `dynamic` | Cada descritor do conjunto menor busca o vizinho L1 no maior; não impõe correspondência um a um |
| Seleção dos menores escores | Ordena as distâncias das correspondências e retém um prefixo de tamanho `k` |
| Auto-k | Escolhe o prefixo por uma regra de dispersão ou incremento, ainda dependente de parâmetros |

Na configuração de origem dos FPFH desta CNN, `sparse_15` usa correspondência
**fixa**, enquanto SIFT e ISS usam **dinâmica**. A ideia de rejeitar distâncias
locais discrepantes está presente na filtragem dos menores escores em ambos
os casos. Este plano preserva essa ideia sem confundir os dois mecanismos.

Uma distância alta pode indicar oclusão, mas também outra identidade,
desalinhamento ou variação legítima. Uma distância baixa pode ser uma
coincidência entre pessoas diferentes. Portanto, o seletor precisa aprender
com **pares genuínos e impostores**, e não apenas conservar diferenças pequenas.

## 4. Duas definições de treinar somente com neutras

| Regime | Entradas no treinamento | O que pode ser afirmado |
| --- | --- | --- |
| **N0: neutras intactas** | Somente `N_N_0/1`, sem mascarar ou substituir regiões | Transferência sem exposição a corrupções artificiais ou oclusões reais |
| **N1: neutras com corrupções artificiais** | As mesmas neutras, mais versões parcialmente degradadas geradas somente a partir do treino | Nenhuma aquisição real ocluída foi usada; o modelo foi exposto a degradações simuladas |

**N1 é o regime recomendado para a hipótese de robustez**, acompanhado da
ablação N0. Não apresentar N1 como treino exclusivamente com entradas intactas.
Sem exemplos degradados ou outra supervisão, o modelo pode aprender quais
regiões discriminam as neutras sem aprender quais deixam de ser confiáveis sob
oclusão. Mesmo em N1, a transferência para oclusões físicas permanece uma hipótese.

Nenhum `O_MOUTH`, `O_EYE`, `O_HAIR` ou `O_GLASSES` real entra em gradientes,
normalização, galeria, escolha de época ou escolha de hiperparâmetros.

## 5. Arquitetura inicial recomendada

### 5.1 Entrada por keypoint e posição explícita

Manter os mesmos FPFH, a mesma ordem de 106 linhas, a normalização L1 por
bloco de 11 bins e a padronização por canal ajustada somente no treino.
Reorganizar `3 × 106 × 11` em **106 vetores de 33 atributos**, preservando a
correspondência entre canais e bins. Não redimensionar como fotografia.

Para cada linha, acrescentar a posição nominal
`p_i = (x_i/66, y_i/66, raio_i/66)`, obtida de `row_layout.json`.
São coordenadas do grid relativo ao nariz, **não coordenadas 3D medidas na face**.
Não nomear automaticamente uma região como boca ou olho somente pelo sinal de
`y`: conferir a orientação geométrica antes de produzir mapas anatômicos.

### 5.2 Encoder compartilhado, sem mistura global inicial

Para probe e galeria, usar a mesma MLP por keypoint:

```text
[FPFH padronizado: 33; posição nominal: 3]
  → Linear 36→64 → LayerNorm(64) → LeakyReLU(0,1)
  → Linear 64→32 → LayerNorm(32)
  → normalização L2 com epsilon
```

Saída: `Z ∈ R^(106×32)` por face. Cada posição passa pela mesma função.
LayerNorm atua nos atributos de cada token; não estima estatísticas usando
outras faces ou o conjunto de teste. A normalização deve tratar explicitamente
vetores quase nulos e manter valores finitos.

Inicialmente não usar convolução sobre várias posições, Transformer global ou
pooling facial antes da seleção: uma região degradada não deve contaminar
imediatamente todas as representações locais. A limitação é que o encoder
inicial também não observa contexto anatômico amplo; isso será uma ablação,
não uma alegação de superioridade universal de processamento independente.

### 5.3 Comparação local condicionada à galeria

Para cada candidato `c`, comparar `z_i^q` com `z_i^{g_c}` na mesma posição.
A dissimilaridade local inicial é:

```text
d_i(c) = [1 − cos(z_i^q, z_i^{g_c})] / 2
```

Ela fica em `[0,1]`, com proteção numérica. Construir a entrada da rede de pesos:

```text
u_i(c) = [|z_i^q − z_i^{g_c}|; z_i^q ⊙ z_i^{g_c}; p_i; d_i(c)]
```

São `32 + 32 + 3 + 1 = 68` valores. Uma MLP compartilhada
`68→32→2`, com LeakyReLU e duas saídas sigmoid, produz:

- **`r_i(c)` — confiabilidade:** treinada com a informação das corrupções
  artificiais; não é automaticamente uma probabilidade calibrada de oclusão;
- **`a_i(c)` — utilidade para a decisão:** aprendida pela loss de identificação,
  podendo reduzir atributos pouco úteis até em faces neutras.

O peso efetivo é **`w_i(c) = r_i(c) × a_i(c)`**. Separar as duas saídas evita
exigir que toda região intacta seja igualmente discriminante. A supervisão de
confiabilidade não obriga a saída de utilidade a valer um.

O peso depende da probe e do candidato. Em produção não se fornece a identidade
verdadeira para calcular a máscara: os 58 candidatos são processados pela
mesma rede. Não haverá embedding livre de identidade nem uma máscara aprendida
separadamente para cada classe na primeira versão.

### 5.4 Agregação com custo de rejeição, sem escolher um k

Uma simples média `sum(w*d)/sum(w)` pode dar score excelente a um impostor
que coincida em um único descritor e rejeite todos os demais. Para a primeira
versão, usar uma contribuição explícita para a evidência rejeitada:

```text
D(q,g_c) = (1/106) × Σ_i [w_i(c) d_i(c) + (1 − w_i(c)) ρ]
logit_c = −D(q,g_c) / τ
identidade prevista = argmax_c logit_c
```

Começar com **`ρ = 0,5`** e **`τ = 0,1`**. São hipóteses iniciais de projeto,
não valores ótimos demonstrados. O custo `ρ` torna rejeitar uma região diferente
de obter uma correspondência perfeita nela. Se todos os pesos forem zero,
todos os candidatos recebem o mesmo custo `ρ`; a rede não obtém identificação
correta simplesmente apagando tudo.

Exemplo idealizado com pesos binários e `ρ=0,5`: um candidato com somente uma
distância zero e 105 rejeições recebe `D≈0,495`. Outro com 40 distâncias iguais
a `0,1` e 66 rejeições recebe `D≈0,349`. Evidência consistente em várias
posições pode superar uma coincidência isolada.

A regra não elimina todos os graus de liberdade: `ρ`, temperatura, capacidade
da rede e regularização ainda influenciam a solução. Ela **substitui a busca de
um número fixo de correspondências por pesos aprendidos e um custo explícito**.
Não impor uma loss que force sempre a mesma quantidade de pesos ativos, pois
isso apenas reintroduziria um `k` disfarçado.

Não se exige descarte binário no início. Pesos próximos de zero reduzem a
contribuição; um limiar para visualização não deve alterar a classificação.
Se descarte exato ou economia computacional forem objetivos posteriores,
avaliar uma variante esparsa separada e verificar novamente acurácia e custo.

### 5.5 Dimensões, custo e saída

| Bloco | Entrada | Saída |
| --- | --- | --- |
| Encoder por face | `B×106×36` | `B×106×32` |
| Banco de galeria inicial | 58 faces `N_N_0` | `58×106×32` |
| Comparação local | Probe e cada candidato | `B×58×106×68` conceitualmente |
| Rede de pesos | 68 atributos por par local | Duas saídas por posição |
| Agregação | Distâncias e pesos | `B×58` logits |

Essa configuração tem cerca de **7 mil parâmetros** antes de extensões, a
confirmar na implementação, contra 52.026 da CNN atual. Os templates da galeria
são atributos das faces de treino, não parâmetros livres. A avaliação ainda é
fechada, entre 58 pessoas conhecidas; uma função compartilhada de comparação
não demonstra, por si só, generalização a identidades novas.

As 106 posições não são 106 observações geométricas independentes: vizinhanças
FPFH se sobrepõem e o extrator pode associar posições diferentes ao mesmo
ponto da superfície. O exemplo numérico de agregação não demonstra que 40
tokens correspondam a 40 regiões independentes. Auditar essa redundância e
os mapas espaciais; não deduplicar silenciosamente nem interpretar massa de
pesos como área facial visível. Uma agregação por setores pode ser uma
extensão se a repetição de evidência dominar os diagnósticos.

O custo de matching cresce com o tamanho da galeria. Cachear embeddings somente
com pesos congelados na avaliação; no treino, recalculá-los após atualizações.
Processar candidatos em blocos se necessário, preservando escores e gradientes.

```mermaid
flowchart TD
    Q[Probe: 106 FPFH e posições] --> EQ[Encoder local compartilhado]
    G[Galeria neutra de cada candidato] --> EG[Mesmo encoder local]
    EQ --> C[Comparação na mesma posição: distância, diferença e produto]
    EG --> C
    C --> R[Confiabilidade r]
    C --> A[Utilidade a]
    R --> W[Peso local w = r vezes a]
    A --> W
    W --> S[Agregação com custo de rejeição]
    C --> S
    S --> L[58 escores de identidade]
    M[Corrupção artificial conhecida somente no treino] -. supervisiona r .-> R
```

## 6. Como gerar supervisão usando somente aquisições neutras

### 6.1 Não começar apenas zerando linhas

Zerar descritores cria uma pista artificial fácil, diferente de uma região
ocluída cujo FPFH continua finito e plausível. Na versão principal, criar
**contaminações válidas no espaço dos histogramas**, sem fornecer à rede a
máscara usada para gerá-las. Essa máscara serve apenas à loss auxiliar e às
auditorias. As faces reais de teste não recebem uma máscara artificial.

Gerador inicial, fixado antes do novo treinamento:

- 50% de vistas intactas;
- 35% de vistas com uma região compacta degradada no plano nominal do grid;
- 15% de vistas com posições degradadas independentemente.

Nas vistas degradadas, sortear aproximadamente 10%, 25% ou 40% das 106 posições
com igual probabilidade, sem favorecer boca, olhos ou uma classe de identidade.
Para a região compacta, sortear um centro e selecionar as posições nominais
mais próximas; não usar um intervalo contíguo de linhas, pois isso pode cruzar
anéis sem representar uma região facial contígua.

Substituir ou misturar blocos FPFH usando um doador de **outra identidade do
treino**, preferencialmente na mesma posição nominal. Seja `η∈[0,6;1]` a força
da contaminação:

```text
f'_i = (1 − η) f_i + η f_i_doador
```

Aplicar isso aos histogramas L1, mantendo positividade e soma unitária por
bloco; depois usar a padronização já congelada. Amostrar doadores somente de
`N_N_0/1`, nunca de validação, teste ou oclusões reais. Guardar IDs dos doadores,
posições, força e semente de cada transformação. A identidade alvo permanece
a da face original, desde que reste evidência; limitar inicialmente a fração
degradada reduz casos de supervisão intrinsecamente ambígua.

O alvo auxiliar é `v_i=1` nas posições intactas e `v_i=1−η` nas contaminadas.
Ele mede **a corrupção inserida pelo gerador**, não visibilidade física real.
O experimento deverá verificar se essa supervisão transfere para oclusões reais.
Uma mistura de descritores neutros pode ser plausível e indistinguível de
variação legítima olhando apenas um token. A máscara do gerador não é
necessariamente recuperável da entrada, e cópias exatas de doadores podem
criar atalhos contra templates idênticos. Conferir esses casos, privilegiar
misturas graduais e verificar transferência a famílias de perturbação não
usadas no treino, sem prometer um detector perfeito de regiões inválidas.
Uma variante de remoção de tokens será uma ablação adicional, não a única
transformação nem uma justificativa suficiente de robustez.

### 6.2 Episódios com aquisições diferentes

Treino continua restrito às 116 neutras `N_N_0/1`:

1. Sortear a direção do episódio: probes `N_N_1` contra uma galeria `N_N_0`
   das 58 classes, ou probes `N_N_0` contra galeria `N_N_1`.
2. Usar uma ou mais identidades de probe por lote e calcular seus escores
   contra **todos os 58 candidatos**, incluindo impostores.
3. Manter a galeria intacta; criar uma vista intacta e/ou degradada das probes.
4. O par positivo sempre usa aquisições diferentes da mesma pessoa.
5. Proibir uma probe de consultar uma cópia de si mesma como template positivo,
   inclusive quando ambas derivarem da mesma face por augmentation.

Assim a rede não aprende apenas o atalho de comparar uma face à sua cópia.
Muitos pares não tornam independentes as 116 aquisições de treino. Não usar
pares de validação ou teste para aumentar o número aparente de exemplos.

### 6.3 Loss inicial

```text
L = [CE(logits_intacta, identidade) + CE(logits_degradada, identidade)] / 2
    + λ_r L_confiabilidade
```

Iniciar com `λ_r=0,5`. `L_confiabilidade` é BCE com alvos suaves `v_i`, aplicada
a `r_i(c)` e balanceada entre posições intactas e contaminadas quando ambas
existirem. Aplicá-la a candidatos genuínos **e impostores**: discordância de
identidade não deve ser ensinada como se fosse oclusão. Nas vistas totalmente
intactas, usar apenas o grupo presente, sem divisão por zero.

`a_i(c)` recebe supervisão pela identificação, permitindo descartar posições
pouco úteis mesmo com `r_i(c)` alto. Essa decomposição não é identificável de
forma perfeita a partir da classificação; por isso serão necessários ablações
e testes de intervenção sobre os pesos, além de mapas visualmente plausíveis.

No regime N0, fixar `r=1`, remover `L_confiabilidade` e treinar a utilidade
somente pela identificação de neutras intactas. Comparar N0 e N1 explicitamente.
Perdas contrastivas e consistência entre vistas ficam para uma fase posterior;
não adicionar várias losses antes de medir o ganho da seleção local simples.

## 7. Galeria e inferência definidas antes do experimento

Na primeira versão, fixar **uma face `N_N_0` por identidade na galeria**, tanto
na validação quanto no teste. `N_N_1` continua participando do aprendizado.
Todos os candidatos recebem o mesmo número de templates. Não usar `N_N_2`,
`N_N_3` ou qualquer face ocluída para construir a galeria.

Na avaliação:

1. congelar encoder, rede de pesos, normalização e galeria;
2. calcular embeddings da probe;
3. calcular distâncias e pesos contra **todos** os candidatos;
4. agregar e escolher a menor dissimilaridade;
5. salvar escores e os 106 pesos de cada candidato.

Uma ablação poderá usar duas faces `N_N_0/1` por identidade, agregando por média
os dois escores completos. Não usar o mínimo de cada posição entre templates
sem identificar que isso muda o comparador e aumenta oportunidades de coincidência.
Não mudar o número de templates apenas para o modelo que obtiver o melhor teste.

Uma probe não será chamada de desconhecida por ter baixa massa de pesos: o
protocolo principal mantém decisão fechada. Registrar baixa evidência e margem
entre primeiro e segundo candidato como diagnósticos. Rejeição biométrica
exigiria outro protocolo e limiar definido em validação independente.

## 8. Treinamento e seleção sem usar oclusões reais

Preservar as mesmas partições por aquisição e as sementes `17,29,43,71,101`.
Para a versão inicial, partir de AdamW, LR `0,001`, weight decay `0,001`, até
400 épocas, parada em 60 épocas sem melhora, scheduler com paciência 15,
fator `0,5` e LR mínimo `1e-5`. São pontos de partida, não recomendações ótimas.
Usar inicialmente oito probes por lote contra as 58 galerias, contabilizando
o custo efetivo em comparações, além da quantidade de faces.

No regime N1, selecionar o checkpoint por uma validação **derivada somente de
`N_N_2`**, com duas parcelas:

```text
J_val = 0,5 CE(N_N_2 intacta)
        + 0,5 média CE(N_N_2 com corrupções artificiais fixas)
```

Criar um banco fixo de nove corrupções por face de validação: três formatos
geométricos predefinidos, por exemplo disco, faixa e posições independentes,
cruzados com as três frações. Gerar centros, orientações e doadores com semente
própria, distinta da geração de treino; congelar os parâmetros e hashes antes
da primeira época. Não estimar distribuições de atributos usando as validações.
As versões derivadas continuam pertencendo à validação, nunca ao treino.

Esse critério é diferente da validação apenas intacta do experimento anterior,
e precisa constar no relatório. Reexecutar os controles com o mesmo critério
quando a comparação pretende isolar a arquitetura. Para N0, selecionar apenas
pela CE das neutras intactas e declarar a diferença de regime.

Uma primeira execução pode fixar todos os números acima, sem busca. Se houver
ajuste posterior, limitar a uma grade pequena e declarada, como
`ρ∈{0,25;0,5;0,75}` e `λ_r∈{0,1;0,5;1}`, usando somente `J_val`. Não afirmar
que a seleção automática eliminou hiperparâmetros. A busca em `ρ` só se justifica
depois de verificar funcionamento e colapso dos pesos na validação.

Escolher uma configuração pela média do critério de validação entre sementes,
sem escolher a melhor semente pelo teste. Manter a primeira semente, 17, como
representativa. Não retreinar juntando treino e validação nessa comparação.

## 9. Comparações necessárias para atribuir o ganho ao mecanismo correto

Não comparar apenas a CNN antiga sem augmentation à rede nova com augmentation.
Isso não separaria a contribuição da arquitetura da contribuição do gerador.
Executar em etapas, com orçamento e regras documentados:

| ID | Comparador | Pergunta |
| --- | --- | --- |
| C0 | CNN histórica | Referência de resultados já conhecidos |
| C1 | CNN atual com as mesmas corrupções e seleção de N1 | Quanto melhora apenas ao mudar o treinamento? |
| C2 | Matching clássico com todos e com k selecionado só em validação | O seletor aprendido melhora a referência clássica sob os mesmos IDs? |
| C3 | Mesmo encoder local, média de todas as distâncias | O ganho vem de representar os descritores localmente? |
| C4 | Mesmo encoder e custo local `min(d_i,ρ)`, sem rede de pesos | Uma regra robusta simples já explica o ganho? |
| C5 | Encoder e utilidade aprendida em N0, `r=1` | A seleção de evidência neutra transfere sem degradação simulada? |
| C6 | Encoder em N1, sem confiabilidade aprendida, `r=1` | A supervisão de corrupção é realmente necessária? |
| **C7** | **Arquitetura completa N1: encoder + r + a + custo de rejeição** | **Os pesos aprendidos acrescentam robustez?** |

Na primeira rodada, priorizar C1, C3, C6 e C7; C0 é histórico. Completar os
demais controles antes de atribuir cientificamente a melhora à seleção
aprendida. Não executar automaticamente toda combinação de ideias adicionais.

Para C2, refazer galeria e probes com as mesmas 58 identidades. Não comparar
diretamente com o melhor resultado clássico em 105 pessoas. Preservar e nomear
as variantes de FPFH bruto versus normalizado: o matching clássico usa L1
bruta, enquanto a rede proposta recebe histogramas normalizados. O melhor `k`
observado nas oclusões já conhecidas é uma descrição retrospectiva, não uma
seleção válida para esse novo teste.

Comparar também pesos constantes por posição contra pesos dependentes da
entrada, e retirar a posição nominal. Isso investiga se o modelo aprendeu a
adaptar-se à amostra ou apenas a sempre privilegiar uma região do rosto.

## 10. Avaliação e interpretação após os testes já observados

### 10.1 Comparação local de desenvolvimento

Os resultados reais de oclusão **já foram vistos e motivaram esta arquitetura**.
Mesmo sem colocar essas faces no gradiente, reutilizá-las não cria um teste
novo e independente. A próxima rodada nos mesmos dados deve ser rotulada como
**estudo de desenvolvimento e comparação retrospectiva controlada**.

Congelar arquitetura, gerador, configuração, galeria, checkpoints, exclusões,
métricas e hashes antes de uma nova consulta às previsões reais. Escolher
modelos na validação neutra/sintética. Ao final, medir:

- neutra `N_N_3`, boca 58, olhos 58, cabelo 39, óculos 57;
- acurácia, acertos absolutos, F1 macro sobre classes com suporte, top-5 e perda;
- agregado de 212 oclusões e média com peso igual entre categorias;
- análise dos mesmos 39 sujeitos com todas as oclusões;
- queda em relação à neutra dos mesmos sujeitos por categoria;
- diferenças pareadas contra CNN com augmentation e matching clássico;
- média e DP entre sementes, sem tratá-las como novas faces;
- bootstrap pareado por sujeito, mantendo condições, modelos e sementes juntos.

As regras de F1 e disponibilidade permanecem as do
[protocolo de oclusões](protocolo_oclusoes_neutras.md). Não somar neutras ao
agregado de oclusões para melhorar a taxa global. Não escolher um modelo por
categoria usando os respectivos testes reais.

Como alvo prático de desenvolvimento, declarar antes da rodada: procurar
ganho de pelo menos **5 p.p. na média de acurácias das quatro oclusões**, com
perda neutra não superior a **2 p.p.** frente à referência escolhida, e verificar
se o ganho persiste frente à CNN com augmentation. Esses valores são metas de
engenharia propostas, não limiares estatísticos ou resultados prometidos.

### 10.2 Validação independente futura

Para uma alegação confirmatória, obter novas aquisições ou um acervo de teste
independente, definir o protocolo antes da inspeção e manter o modelo congelado.
Novas capturas das pessoas matriculadas preservam a tarefa de identidades
conhecidas. Avaliar pessoas desconhecidas exige uma separação de identidades,
galeria neutra de matrícula e protocolo próprio de representação/matching.

Separar agora por sorteio as oclusões já observadas em desenvolvimento/teste
não apaga o conhecimento prévio. Rotacionar as quatro neutras pode medir
sensibilidade à partição, mas não transforma as mesmas oclusões reais em
validação externa independente. Reconstruir a referência de registro apenas
com os sujeitos permitidos seria necessário para uma futura avaliação de
identidades novas; manter a ressalva da máscara herdada nos estudos atuais.

## 11. Como verificar se a rede realmente descarta evidência inadequada

Salvar `d_i`, `r_i`, `a_i` e `w_i` para candidato verdadeiro, previsto e melhor
impostor, e opcionalmente para todos os candidatos. Guardar mapas do grid e
identificar quais linhas foram alteradas pelo gerador. Investigar:

1. **Corrupções conhecidas na validação:** posições alteradas recebem menor
   confiabilidade? Medir AUROC/AP para corrupção artificial, erro do alvo suave
   e diferença entre massas intactas/degradadas, declarando o sentido dos escores.
2. **Adaptação por amostra:** a mesma posição muda de peso entre uma neutra
   intacta e sua versão corrompida? Pesos praticamente constantes sugerem um
   prior de posição, não seleção adaptativa.
3. **Intervenção controlada:** comparar desempenho ao substituir os pesos por
   uniformes, permutá-los entre posições e remover regiões de peso alto/baixo,
   mantendo a perturbação equivalente. Comparar com remoção aleatória.
4. **Coincidências de impostores:** verificar se pesos se concentram em poucos
   pares parecidos e se o custo de rejeição evita escores artificialmente bons.
5. **Colapso:** registrar massa `Σw_i`, distribuição de `r` e `a`, entropia dos
   pesos normalizados e `n_eff=(Σw_i)^2/(Σw_i²+epsilon)`.

`n_eff` descreve concentração e não é um `k` selecionado, nem mede por si só
quantas regiões anatômicas estão visíveis. Dois produtos `r×a` semelhantes
podem ter decomposições diferentes. Não apresentar um mapa de pesos como
segmentação física de oclusão sem rótulos independentes que permitam verificá-la.
No teste real atual não há máscara por keypoint, logo a correspondência entre
mapa e região ocluída será inicialmente uma análise qualitativa e de intervenção.

## 12. Extensões condicionadas aos diagnósticos

### 12.1 Se a correspondência indexada falhar

Aprender uma matriz de compatibilidade `106×106` entre probe e candidato,
com penalidade pela distância entre posições nominais. Começar restringindo
a correspondência a vizinhos do grid, com raio predefinido na validação.
Somente depois avaliar transporte parcial ou uma opção explícita de
**sem correspondência**.

Softmax sobre todos os pontos força algum parceiro mesmo para uma região
sem equivalente. Uma opção nula ou massa rejeitada evita essa obrigação.
Restrições de capacidade podem reduzir o caso de vários descritores
encontrarem o mesmo ponto fácil da galeria. Isso acrescenta outro problema
de otimização e hiperparâmetros; não faz parte da primeira versão.

Essa extensão é especialmente relevante para o braço sem registro, no qual
o mesmo índice pode deixar de representar a mesma região. Não afirmar que
correspondência flexível corrige qualquer desalinhamento. Usar ambos os
braços com os mesmos IDs, mas começar a implementação pelo registrado para
avaliar seleção local antes de adicionar busca de correspondências.

### 12.2 Se as corrupções no FPFH forem artificiais demais

Gerar degradações em **cópias das nuvens neutras de treino**, antes da extração,
e recalcular a cadeia necessária. Remoção de pontos simula ausência de
superfície; adição de geometria externa simula outro tipo de perturbação.
Nenhuma dessas operações deve ser chamada automaticamente de réplica fiel
de uma oclusão física.

O FPFH usa vizinhanças, com raio de atributos 25 na origem atual: uma alteração
geométrica pode afetar descritores fora do centro da região alterada. Registro
e keypoints também podem se mover. Uma máscara de linhas no tensor não
reproduz integralmente esse processo. Rotular efeitos usando vizinhanças e
trajetória dos keypoints, em vez de assumir que somente centros dentro da
região foram afetados. Preservar dados originais, máscara de registro e splits;
não executar essa reextração silenciosamente no estudo de descritores fixos.

## 13. Implementação e entregáveis propostos

Ordem sugerida para uma solicitação futura de implementação:

1. **Contrato dos dados e galeria:** reutilizar o dataset com condições explícitas,
   bloquear uso de aquisições de validação/teste na galeria e nas estatísticas.
2. **Encoder e comparador uniforme:** verificar dimensões, correspondência da
   posição, treinamento com aquisições distintas e ausência de cópias positivas.
3. **Gerador de corrupções:** garantir L1 e finitude, rastrear doadores e bloquear
   dependências do teste; criar banco fixo de validação.
4. **Pesos e loss auxiliar:** acrescentar as duas saídas e o custo de rejeição;
   monitorar colapso antes de olhar os testes reais.
5. **Controles e seleção:** executar as comparações prioritárias nas mesmas
   sementes e registrar o critério que escolheu o checkpoint/configuração.
6. **Avaliação congelada:** reutilizar conceitos do avaliador de oclusões, mas
   adaptar a inferência de um classificador global para um comparador com galeria.
7. **Relatório:** incluir acurácias, controles pareados, mapas e intervenções,
   custo por probe, custo por candidato, parâmetros e limitações de generalização.

Organização originalmente sugerida; a estrutura efetivamente implementada e
os comandos de execução estão no [documento de resultados](rede_selecao_local_resultados.md):

```text
src/deep_learning/local_matcher.py
src/deep_learning/neutral_corruptions.py
src/deep_learning/train_local_matcher.py
src/deep_learning/evaluate_local_matcher.py
configs/deep_learning/local_matcher_<regime>.json
data/results/BOSPHORUS/experiments/cnn3-local-matcher-<regime>-<registro>/
  config.json, provenance.json, run.json, split_manifest.csv
  gallery_manifest.csv, corruption_policy.json, validation_corruptions.npz
  seed_<n>/best.pt, gallery_embeddings.npz, history.csv
  predictions.csv, scores.npz, local_weights.npz, diagnostics/
```

Testes científicos necessários: pesos finitos; score igual ao custo `ρ` se
tudo for rejeitado; bloqueio de probe positiva idêntica à galeria; ausência
de ajuste com teste; equivalência entre candidatos processados juntos ou em
blocos; correspondência correta das linhas/posições; regras de classes sem
suporte; reprodução do gerador e do banco de validação; e mudança da decisão
quando os pesos são substituídos em casos sintéticos controlados.

## 14. Fundamentação consultada e limites da transferência

Consulta pública pontual em **16/11/2026**, a fontes primárias. Não é uma
revisão sistemática nem estabelece novidade ou estado da arte. Os componentes
e equações acima são uma **adaptação proposta para FPFH e Radial Grid**, não
uma reprodução dos métodos abaixo.

| Fonte | Contribuição para este plano | O que não se transfere automaticamente |
| --- | --- | --- |
| [Deep Sets — Zaheer et al., NeurIPS 2017](https://arxiv.org/abs/1703.06114) | Funções compartilhadas por elemento e agregação de conjuntos | A proposta inclui posição e comparação entre duas faces; não ignora a geometria |
| [Attention-based Deep Multiple Instance Learning — Ilse et al., ICML 2018](https://proceedings.mlr.press/v80/ilse18a.html) | Agregação aprendida de evidências locais | Os experimentos do artigo não demonstram confiabilidade de FPFH sob oclusão; o custo de rejeição proposto aqui é outro mecanismo |
| [DeepFace-EMD — Phan e Nguyen, CVPR 2022](https://arxiv.org/abs/2112.04016) | Comparação facial em nível local para lidar com mudanças e oclusões, em vez de depender apenas de embedding global | Usa features de imagens e transporte para reordenação; não comprova o resultado desta rede treinada com 116 neutras |
| [Random Erasing — Zhong et al.](https://arxiv.org/abs/1708.04896) | Motivação para treinar com perturbações parciais | Apagar pixels em imagens não equivale a simular FPFH, registro e geometria 3D |
| [Supervised Contrastive Learning — Khosla et al.](https://arxiv.org/abs/2004.11362) | Referência para uma possível extensão de representação com rótulos de identidade | Não é requisito da primeira versão nem garantia de melhora com duas aquisições por pessoa |

As fontes justificam investigar componentes locais e treinamento com
perturbações. A evidência de que esta seleção substitui satisfatoriamente a
filtragem por `k` dependerá dos controles, diagnósticos e avaliações descritos,
e não da presença do termo atenção na arquitetura.
