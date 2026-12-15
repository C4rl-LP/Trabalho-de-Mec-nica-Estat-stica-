# Estado atual

Verificado em 2026-12-13 após a migração incremental do pacote.

## Migração concluída

- `pyproject.toml` define o pacote instalável `motores-brownianos`; as
  dependências também estão em `requirements.txt`. `requeriments.txt` reexporta
  a lista correta para compatibilidade.
- O núcleo reutilizável está em `motores_brownianos/`. `parametros.py`
  centraliza os parâmetros de referência, valida `0<a^*<1` e converte entre
  unidades adimensionais e físicas. `analise.py` centraliza ajustes lineares.
- `rampa.py` contém o núcleo de `experimento_rampa_inclinada`;
  `fokker_planck_motor.py` contém `simular_fokker_planck`.
- A API do potencial passou a oferecer os nomes corretos
  `SerraFourierAtenuada`, `forca_original` e `forca_fourier_calc`; os nomes
  antigos permanecem como aliases.
- `utils_coisa/` e os módulos de entrada antigos na raiz são shims de
  compatibilidade para as novas APIs e executáveis em `experimentos/`.
- O notebook presente foi movido para `notebooks/`; o texto e o enunciado estão
  em `artigo/`; figuras e dados estão em `resultados/`.
- Os scripts que salvam figuras agora escrevem em `resultados/figuras/`; a
  gravação HDF5 padrão usa `resultados/dados/dados.h5`.
- README, AGENT_CONTEXT, arquitetura e este estado foram sincronizados com a
  árvore atual.

## Verificações executadas

- `python -m compileall -q motores_brownianos utils_coisa experimentos *.py`:
  concluído sem erros.
- `python -m unittest discover -s tests -v`: 8 verificações passaram, cobrindo
  conversão de parâmetros, limite de $a^*$, ajuste linear, sinal de drift,
  conservação de massa nos solvers, nomes legados e import compatível por
  `utils_coisa`.
- Importação direta de `motores_brownianos` e dos aliases `utils_coisa` foi
  verificada.
- `pip install --no-deps --no-build-isolation -e .`: instalação editável
  concluída após instalar `setuptools` no ambiente virtual.
- Não rodei os experimentos longos durante a migração.

## Árvore principal

```text
motores_brownianos/   biblioteca instalada
experimentos/         pontos de entrada executáveis
utils_coisa/          aliases de importação legados
notebooks/            notebook Jupyter presente
artigo/               enunciado, texto e relatório LaTeX
resultados/           figuras, dados e resultados da rampa
docs/                 arquitetura, estado e notas técnicas
tests/                verificações rápidas com unittest
```

## Limitações e continuidade

- `FokkerPlanck1D` usa bordas de fluxo nulo; verifique massa nas bordas e
  convergência de malha antes de interpretar valores de drift.
- A positividade do esquema precisa ser acompanhada em cada configuração.
- O pacote mantém aliases ortograficamente antigos (`flock_plank_crank`,
  `Fourie_atenuacao_da_serra`, entre outros) para compatibilidade; não os remova
  sem atualizar consumidores e notebooks.
- `dados.h5` foi movido para `resultados/dados/`; seu conteúdo não foi
  reanalisado nesta migração.
- Os arquivos de notebooks e dados já ausentes antes desta migração não foram
  recriados.
