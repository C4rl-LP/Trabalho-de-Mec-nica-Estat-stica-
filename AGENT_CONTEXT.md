# Contexto para agentes — Trabalho de Mecânica Estatística

## Objetivo e fontes

Este repositório estuda motores brownianos por simulação de Langevin e pela
equação de Fokker–Planck. O enunciado acadêmico está em
[`artigo/TrabMecEst2026-2.pdf`](artigo/TrabMecEst2026-2.pdf). Equações e
interpretações físicas devem ser conferidas no enunciado e nos arquivos-fonte;
resultados gráficos não são evidência de convergência sem análise numérica.

## Estrutura atual

- `motores_brownianos/`: API reutilizável. Os módulos centrais são `solver.py`,
  `fokker_planck.py`, `fokker_planck_motor.py`, `potencial_e_forca.py`,
  `rampa.py`, `parametros.py`, `analise.py` e `otimizacao.py`.
- `experimentos/`: programas executáveis; rode como módulos a partir da raiz,
  por exemplo `python -m experimentos.experimento_varredura_alpha_rampa`.
- `utils_coisa/` e os wrappers Python na raiz mantêm compatibilidade com
  imports e comandos antigos. Código novo deve importar de
  `motores_brownianos`.
- `notebooks/`: notebooks presentes na árvore atual.
- `artigo/`: texto do trabalho, enunciado e arquivo LaTeX da varredura de
  potencial com rampa.
- `resultados/`: figuras, dados HDF5 e resultados das varreduras.
- `docs/`: notas de arquitetura, estado e métodos; `tests/` contém verificações
  rápidas via biblioteca padrão `unittest`.

Dependências e instalação: [`pyproject.toml`](pyproject.toml) e
[`requirements.txt`](requirements.txt). `requeriments.txt` permanece como
arquivo de compatibilidade.

## Convenções físicas e numéricas

- Conversões adimensionais: $\tau=\tau^*L^2/g^2$, $a=a^*L$,
  $V_0=V_0^*g^2$ e $\sigma=\sigma^*L$; as funções estão em
  `motores_brownianos/parametros.py`.
- O modelo usa $0<a^*<1$.
- `motores_brownianos.solver.langevin` recebe $dV/dx$ e usa a atualização
  $x\gets x-(dV/dx)f(t)\,dt+g\,dW$, com $dW\sim\mathcal N(0,dt)$.
- A classe do potencial retorna a força $F=-dV/dx$; não passe essa força como
  derivada sem inverter o sinal.
- Os nomes novos do potencial são `SerraFourierAtenuada`, `forca_original` e
  `forca_fourier_calc`. Os aliases históricos com erros de grafia continuam
  disponíveis para compatibilidade.
- Fokker–Planck usa fluxo nulo nas bordas e Crank–Nicolson. Extensão de domínio,
  positividade e refinamento de malha continuam relevantes para validar
  interpretações físicas.
- `simular_fokker_planck` e `experimento_rampa_inclinada` são funções da
  biblioteca; as figuras e relatórios pertencem a `experimentos/`.

## Antes de editar ou executar

1. Consulte `docs/CURRENT_STATE.md`, `docs/ARCHITECTURE.md` e as instruções
   locais aplicáveis.
2. Confira `git status` e preserve alterações preexistentes. Não restaure nem
   apague dados sem autorização explícita.
3. Para resultados científicos, registre parâmetros, sementes, discretização,
   duração, tamanho da amostra e diagnósticos de massa/positividade.
4. Execute verificações rápidas com
   `python -m unittest discover -s tests -v`.
5. Mantenha README, documentação de estado e arquitetura de acordo com os
   caminhos que existem na árvore. Não recrie notebooks/dados ausentes por
   inferência a partir de documentação antiga.
