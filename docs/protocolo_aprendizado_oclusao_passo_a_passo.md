# Como a rede foi treinada para lidar com oclusões: passo a passo

Explicação registrada em **18/11/2026**, referente à implementação e à avaliação
N0/N1 executadas em 16/11/2026. Consulte também os
[resultados da rede local](rede_selecao_local_resultados.md) e o
[plano da arquitetura](plano_rede_selecao_local_oclusoes.md).

O protocolo ensinou duas coisas ao **N1 completo**: **identificar a pessoa
apesar dos atributos contaminados** e **estimar a confiabilidade das comparações
locais**. Durante o treino, ele recebeu neutras e corrupções artificiais dos
FPFH. Nenhuma aquisição real com oclusão participou do treinamento.

A ideia da supervisão era:

> Estas posições foram contaminadas, mas a identidade da pessoa continua sendo
> a mesma.

## 1. Começamos com duas neutras por pessoa

Usamos `N_N_0` e `N_N_1` dos **58 sujeitos**, totalizando 116 aquisições de
treino. A rede comparava uma aquisição com a outra: por exemplo, `N_N_1`
como probe e `N_N_0` como galeria. Também fazíamos o sentido inverso.

Cada probe era comparada com **todos os 58 candidatos**, para aprender tanto
com correspondências da mesma pessoa quanto com pessoas diferentes. O par
positivo sempre usava aquisições distintas: a probe não consultava uma cópia
de si mesma como referência positiva.

Na validação e no teste, a galeria foi fixada em **uma `N_N_0` por identidade**.

## 2. Criamos versões contaminadas das probes

Cada face tem **106 descritores FPFH de 33 valores**. As corrupções foram
aplicadas nesses descritores, sem alterar as nuvens 3D ou recalcular o FPFH.

O gerador sorteava:

| Probabilidade | Transformação |
| --- | --- |
| 50% | Manter a vista intacta |
| 35% | Alterar uma região compacta do grid |
| 15% | Alterar posições espalhadas |

Nas vistas alteradas, aproximadamente **10%, 25% ou 40% dos descritores** eram
contaminados. A região compacta era escolhida pelas distâncias no plano
nominal do grid, e não por um intervalo de linhas da matriz. A galeria
permanecia intacta.

Para cada vista alterada, escolhia-se outra face neutra de **outra pessoa do
conjunto de treino**. Os descritores eram misturados nas mesmas posições do
grid. Por exemplo, para uma intensidade de contaminação de 80%:

```text
Descritor alterado = 20% do descritor de A + 80% do descritor de B
```

A intensidade era sorteada entre 60% e 100%. A identidade esperada continuava
sendo **A**, pois somente parte dos seus atributos havia sido alterada.

A mistura era feita nos histogramas já normalizados L1, preservando valores
não negativos e soma unitária em cada bloco de 11 bins. Depois, aplicava-se a
padronização calculada somente nas neutras de treino. Os doadores nunca vinham
da validação, do teste ou de aquisições reais ocluídas.

Essa transformação simula contaminação local dos atributos. Ela não reproduz
integralmente as mudanças geométricas, de registro e de vizinhança FPFH
provocadas por uma oclusão física.

## 3. O gerador fornecia um alvo de confiabilidade

Como produzíamos a corrupção, sabíamos quais posições haviam sido alteradas
e com qual intensidade. O alvo auxiliar era:

```text
Posição intacta: v = 1
Posição alterada: v = 1 − intensidade da contaminação
```

| Posição | Alvo de confiabilidade |
| --- | ---: |
| Intacta | 1 |
| Misturada com 80% de outro descritor | 0,2 |
| Misturada com 60% de outro descritor | 0,4 |

**Essa informação não entrava como entrada da rede.** Era usada na função de
perda para corrigir a saída de confiabilidade `r`. Na inferência, a rede
precisava estimar seus pesos a partir dos atributos da probe e da galeria,
sem receber a máscara produzida pelo gerador.

Esses alvos representam a corrupção artificial inserida. Não são anotações
de visibilidade física ou probabilidades medidas de oclusão real.

## 4. A rede recebia correções por identificação e por confiabilidade

Em cada lote N1, calculávamos o erro de identificação de uma vista intacta
e de uma vista sorteada pelo gerador. No N1 completo, acrescentávamos o erro
de confiabilidade:

```text
Loss de identificação = 0,5 × CE da vista intacta
                       + 0,5 × CE da vista sorteada

Loss total do N1 completo = loss de identificação
                           + 0,5 × loss de confiabilidade
```

`CE` é a entropia cruzada de identificação entre as 58 classes. A loss de
confiabilidade é a média das perdas binárias das duas vistas, balanceando
posições intactas e alteradas quando ambas existem. Ela é aplicada a
comparações genuínas **e impostoras**: uma diferença de identidade não deve
ser ensinada como se fosse uma corrupção.

Assim, a rede era incentivada a:

- reconhecer A na aquisição intacta;
- continuar reconhecendo A quando parte dos descritores fosse contaminada;
- reduzir a confiabilidade nas posições artificialmente alteradas.

A outra saída, **utilidade `a`**, aprendia pela identificação. O peso efetivo
usado em cada comparação local era:

```text
peso do descritor = confiabilidade r × utilidade a
```

Isso permite que uma posição tenha confiabilidade alta, por estar intacta,
mas utilidade baixa para distinguir identidades. A agregação considera esses
pesos e um custo de rejeição; ela não escolhe obrigatoriamente um número fixo
`k` de descritores.

Como sempre havia uma parcela intacta e o gerador mantinha intactas metade
das vistas sorteadas, a exposição média total era de **75% de vistas intactas
e 25% de vistas contaminadas**, considerando as duas parcelas da loss de
identificação.

## 5. Selecionamos os modelos sem consultar as oclusões reais

| Etapa | Dados | Uso |
| --- | --- | --- |
| Treino | `N_N_0/1` e vistas derivadas dessas aquisições | Ajustar os pesos e estimar a normalização |
| Validação N1 | `N_N_2` intacta e nove versões artificiais por face | Escolher checkpoint, ajustar learning rate e determinar a parada |
| Teste | `N_N_3` e aquisições reais com oclusão | Avaliar os modelos congelados |

As nove versões de validação combinavam **disco, faixa e posições
independentes** com as três frações de corrupção. Elas foram geradas antes do
treinamento e mantidas fixas, usando doadores apenas do treino. São versões
derivadas das mesmas 58 faces de validação, não novas aquisições independentes.

O checkpoint N1 era escolhido pelo critério:

```text
J_val = 0,5 × CE das neutras de validação intactas
        + 0,5 × CE média das versões artificiais de validação
```

As máscaras de corrupção não eram usadas para escolher o checkpoint por uma
métrica de segmentação. A seleção usava a identificação nas duas condições
de validação, sem consultar as aquisições reais ocluídas.

## 6. Avaliamos a transferência para oclusões reais

Depois de selecionar e congelar todos os 60 modelos da bateria, avaliamos,
por braço de registro e semente:

- 58 faces neutras `N_N_3`;
- 58 faces reais `O_MOUTH_0`;
- 58 faces reais `O_EYE_0`;
- 39 faces reais `O_HAIR_0`;
- 57 faces reais `O_GLASSES_0`.

Não acrescentamos corrupção artificial a esses testes. A pergunta era se o
aprendizado com contaminações de FPFH derivadas das neutras transferia para as
aquisições realmente ocluídas.

A rede não recebeu supervisão de categorias como boca ou óculos durante o
treino. Os rótulos principais eram as **identidades**, e o alvo auxiliar
indicava a intensidade da corrupção artificial em cada posição.

As oclusões reais já haviam sido observadas em experimentos anteriores e
motivaram o desenho desta rede. Portanto, esta é uma comparação de
desenvolvimento; não constitui uma validação externa independente.

## 7. Diferença entre N0 e as variantes N1

| Variante | Corrupções no treino | Confiabilidade supervisionada | Peso local |
| --- | --- | --- | --- |
| Local N0 — utilidade | Não | Não; `r=1` | `a` |
| Local N1 — utilidade | Sim | Não; `r=1` | `a` |
| Local N1 completo | Sim | Sim, com os alvos do gerador | `r × a` |

O N0 foi selecionado apenas pela validação neutra intacta. As variantes N1
usaram o critério com validação intacta e sintética. A CNN com corrupções e
os encoders uniformes foram controles adicionais para separar o efeito do
treinamento do efeito dos pesos aprendidos.

Nos resultados, os pesos N0 ficaram praticamente uniformes. No N1 completo,
alterar os pesos mudou as decisões, mostrando que eles participam da
identificação. Isso ainda não demonstra uma segmentação correta das regiões
fisicamente ocluídas, nem superioridade sobre todos os comparadores simples.
Essa interpretação está detalhada no
[documento de resultados](rede_selecao_local_resultados.md).

## Referências da implementação

- [Gerador de corrupções](../src/deep_learning/neutral_corruptions.py).
- [Treinamento e seleção dos checkpoints](../src/deep_learning/train_local_matcher.py).
- [Encoder local, pesos e loss de confiabilidade](../src/deep_learning/local_matcher.py).
- [Configuração reproduzível](../configs/deep_learning/local_matcher_suite.json).
