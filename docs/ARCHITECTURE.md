# Arquitetura

O projeto é um pacote Python instalável com experimentos executáveis, notebook,
material do artigo e resultados separados por tipo.

## Camadas

- `motores_brownianos/` contém a biblioteca. `solver.py` implementa Langevin;
  `fokker_planck.py` implementa o solver conservativo; `fokker_planck_motor.py`
  fornece `simular_fokker_planck`; `rampa.py` fornece
  `experimento_rampa_inclinada`; `parametros.py` centraliza parâmetros e
  conversões; `analise.py` centraliza ajustes lineares.
- `experimentos/` contém os pontos de entrada executáveis. Rode-os como módulos
  (`python -m experimentos.nome_do_script`) a partir da raiz.
- `utils_coisa/` e os scripts homônimos da raiz são shims de compatibilidade.
  Novos imports devem usar `motores_brownianos`.
- `notebooks/` contém o notebook Fokker–Planck existente. Os demais notebooks
  mencionados em registros antigos não estão nesta árvore de trabalho.
- `artigo/` contém o enunciado PDF, o texto do trabalho e o relatório LaTeX.
- `resultados/figuras/` contém figuras; `resultados/dados/` contém dados;
  `resultados/potencial_rampa/` contém a saída organizada da varredura de
  $v^*(\alpha^*)$.
- `docs/` registra documentação e `tests/` contém verificações rápidas com
  `unittest`.

## Fluxo de importação

```text
experimentos/* ───────► motores_brownianos/*
                              ▲
utils_coisa/* (compat) ───────┘
scripts antigos da raiz ─► experimentos/*
```

O pacote pode ser instalado localmente com `python -m pip install -e .`.
Dependências e metadados do pacote estão em `pyproject.toml`; `requirements.txt`
oferece uma lista direta de dependências.

## Convenções de implementação

- Os solvers recebem grandezas físicas; os experimentos convertem os
  parâmetros adimensionais pelas funções de `parametros.py`.
- A serra retorna $F=-dV/dx$; o solver de Langevin recebe $dV/dx$.
- A faixa válida para o parâmetro de assimetria é $0<a^*<1$.
- As saídas de figuras e dados devem ir para `resultados/`, não para a raiz nem
  para `experimentos/`.
- Nomes históricos com erros ortográficos permanecem disponíveis na API por
  compatibilidade. Uma limpeza futura deve manter esses aliases até atualizar
  os notebooks e scripts legados.
- Os nomes novos da API do potencial são `SerraFourierAtenuada`,
  `forca_original` e `forca_fourier_calc`; os aliases antigos continuam
  disponíveis.
