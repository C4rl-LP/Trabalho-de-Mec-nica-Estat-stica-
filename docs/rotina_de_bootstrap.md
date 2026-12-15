# Rotina de bootstrap

Este documento define como estimar incertezas por bootstrap nos experimentos
de Langevin deste projeto. A unidade reamostrada deve corresponder à unidade
independente que gerou a incerteza de interesse. Para a incerteza estatística
entre partículas, essa unidade é a trajetória completa de uma partícula.

## Regra principal

Uma partícula fornece posições correlacionadas ao longo do tempo,
$(x_i(t_0), x_i(t_1), \ldots, x_i(t_K))$. Ao estimar uma incerteza entre
partículas, sorteie índices de partículas com reposição e mantenha juntas
todas as posições associadas a cada índice sorteado.

Não sorteie instantes de tempo como se fossem observações independentes: as
posições consecutivas de uma trajetória são temporalmente correlacionadas.
Também não reamostre velocidades já agregadas por semente quando a incerteza
pretendida é entre partículas; isso troca a unidade amostral e pode deixar
apenas poucas observações no bootstrap.

## Intervalo da posição média ao longo do tempo

Considere uma matriz `posicoes` com shape `(n_tempos, n_particulas)`. Para cada
reamostragem $b$, sorteie `n_particulas` índices com reposição e use os mesmos
índices em todos os instantes:

1. Calcule a trajetória da média reamostrada,
   $\bar{x}^{(b)}(t_k) = N^{-1}\sum_{j=1}^{N}x_{I_j^{(b)}}(t_k)$.
2. Repita para `n_bootstrap` reamostragens.
3. Em cada instante, use os percentis 2,5% e 97,5% das médias reamostradas
   como intervalo bootstrap de 95% para a média naquele instante.

Usar os mesmos índices ao longo do tempo é essencial: cada reamostra representa
um conjunto de trajetórias inteiras. Os limites calculados separadamente em
cada instante são intervalos pontuais; eles não constituem um intervalo
simultâneo para toda a curva.

`experimentos/grafico_langevin_trajetorias.py` aplica esse procedimento ao conjunto de
posições individuais. A faixa colorida representa a incerteza da posição média,
não a dispersão das trajetórias individuais.

## Intervalo da velocidade de drift

O estimador do projeto ajusta uma reta à posição média na janela tardia. Para
cada reamostra de partículas, calcule primeiro a média reamostrada em cada
instante da janela e depois ajuste a inclinação. Se $t_k$ são os tempos dessa
janela, a velocidade adimensional reamostrada é

$$v_B^{*(b)} = \frac{L}{g^2}
\frac{\sum_k (t_k-\bar{t})\,\bar{x}^{(b)}(t_k)}
     {\sum_k (t_k-\bar{t})^2}.$$

O IC de 95% é dado pelos percentis 2,5% e 97,5% das velocidades reamostradas.
A incerteza bootstrap da média pode ser resumida pelo desvio padrão dessas
velocidades. `n_bootstrap` é o número de reamostragens; o tamanho de cada
reamostra é o número de trajetórias disponíveis, não `n_bootstrap`.

Como a inclinação OLS é linear nas posições, esse procedimento equivale a
calcular a inclinação individual de cada trajetória e reamostrar essas
inclinações. `motores_brownianos/otimizacao.py` usa essa equivalência para evitar
guardar todas as posições de todas as partículas durante a otimização.

## Comparação de duas configurações

Se cada partícula da configuração A estiver validamente pareada com uma
partícula da configuração B por números aleatórios comuns, forme diferenças
por par, $\Delta_i = v_{B,i}^* - v_{A,i}^*$, e reamostre os pares. O intervalo
da média das diferenças responde diretamente se a mudança de configuração
altera o drift.

Só use o bootstrap pareado quando o pareamento tiver sido mantido na simulação.
Se as trajetórias das duas configurações forem independentes, reamostre cada
grupo separadamente e forme diferenças entre as médias reamostradas. Se os
passos temporais diferirem, avalie se os números aleatórios realmente definem
um acoplamento apropriado antes de interpretar a comparação como pareada.

## Relato e limites

- Informe o número de partículas e o número de reamostragens.
- Identifique a unidade reamostrada: trajetórias, ou pares de trajetórias.
- Informe a estatística recalculada em cada reamostra e o método do intervalo
  (neste projeto, percentis 2,5% e 97,5%).
- Não interprete um IC bootstrap como medida de erro de discretização, erro
  sistemático, convergência numérica ou incerteza do modelo.
- Muitas reamostragens reduzem o ruído numérico dos percentis, mas não
  substituem um número adequado de trajetórias independentes.
