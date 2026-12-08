# AGENT_CONTEXT.md — Trabalho de Mecânica Estatística (Motores Brownianos)

Documento central de referência técnica e contextual para agentes de IA que atuem neste repositório. Todo o conteúdo abaixo foi extraído diretamente da leitura dos arquivos, notebooks, documentação e histórico Git do diretório. Informações não verificáveis no ambiente atual estão explicitamente marcadas como **pendência de investigação**.

---

## 1. Visão geral do projeto

Este repositório reúne o código computacional, experimentos em Jupyter Notebook, documentação matemática/técnica e dados de simulação do **Trabalho de Mecânica Estatística** (Prof. Luca Moriconi, Instituto de Física – UFRJ), cujo tema é a dinâmica de **motores brownianos** (catracas brownianas / *flashing ratchets*).

O projeto estuda numericamente uma partícula browniana superamortecida submetida a um potencial periódico assimétrico do tipo "serra dentada" suavizado, que é ligado e desligado periodicamente no tempo por uma onda quadrada de período $2\tau$. A dinâmica é investigada por duas abordagens complementares:
1. **Simulação estocástica de trajetórias (Langevin)** via método de Euler–Maruyama (`utils_coisa/solver.py`, `teste_básico.ipynb`, `simulacao_langevin_serra_gaussiana.ipynb`).
2. **Evolução determinística da densidade de probabilidade (Fokker–Planck)** via esquema de Crank–Nicolson (`Foker_plank.ipynb`, `docs/operador_evolucao_fokker_planck.md`).

---

## 2. Objetivos e finalidade

Conforme o enunciado oficial em [TrabMecEst2026-2.pdf](TrabMecEst2026-2.pdf) (Seção II), o trabalho tem como objetivos:

1. **Integrar numericamente a equação de Langevin** (Eq. 1 do enunciado) pelo método de Euler–Maruyama.
2. **Definir um potencial periódico assimétrico suave $V(x)$** (requisito da Eq. 1, já que $V'(x)$ precisa existir). O projeto adota uma serra dentada suavizada por convolução gaussiana em série de Fourier (`utils_coisa/potencial_e_forca.py`), além de explorar regularização por `tanh` em `potencial_serra_convolucao_gaussiana.ipynb`.
3. **Obter resultados numéricos essenciais**:
   - Posição média $\langle x(t) \rangle$ e variância da partícula em função do tempo.
   - Evolução temporal da densidade de probabilidade $\rho(x, t)$ pela solução numérica da equação de Fokker–Planck associada (com dedução analítica a partir de Langevin).
   - Investigação da velocidade média assintótica $v_B = \lim_{t\to\infty} \langle x(t) \rangle / t$ em função do tempo de chaveamento $\tau$, relacionando com o argumento qualitativo $c - b < \sqrt{2D\tau} \ll b - a$.
   - Estudo da substituição $V(x) \to V(x) + \alpha x$ ($\alpha > 0$, notado como $a > 0$ no enunciado) para demonstrar que o motor consegue "subir uma rampa".
4. **Entrega acadêmica**: redação em formato de artigo científico (motivação biológica com cinesina, ATP sintase e bombas de prótons + um exemplo adicional à escolha do grupo, desenvolvimento, conclusão, referências e apêndices com códigos) e arguição oral presencial.

---

## 3. Estrutura de diretórios

```text
.
├── AGENT_CONTEXT.md                          # Este documento (fonte central para agentes)
├── README.md                                 # Mapa resumido do repositório (parcialmente desatualizado)
├── requeriments.txt                          # Lista informal de dependências pip (grafia "requeriments")
├── .gitignore                                # Ignora .venv/, venv/, __pycache__/, env/, .env/
├── TrabMecEst2026-2.pdf                      # Enunciado oficial do trabalho (3 páginas)
├── vizualizacao_initial.py                   # Script de visualização interativa (atualmente com ImportError)
├── utils_coisa/                              # Pacote Python reutilizável do projeto
│   ├── __init__.py                           # Reexporta langevin, alpha_gaussiana, Fourie_atenuacao_da_serra, funcao_resposta
│   ├── solver.py                             # Solver Euler–Maruyama (classe langevin)
│   └── potencial_e_forca.py                  # Potencial serra, atenuação gaussiana de Fourier e função resposta
├── docs/                                     # Documentação técnica e roteiros
│   ├── ARCHITECTURE.md                       # Visão resumida da arquitetura (parcialmente desatualizada)
│   ├── CURRENT_STATE.md                      # Registro de inspeção anterior (parcialmente desatualizado)
│   ├── operador_evolucao_fokker_planck.md    # Derivação e análise detalhada de Foker_plank.ipynb
│   └── proximos_passos.md                    # Roteiro para periodicidade, corrente e otimização de drift
├── teste_básico.ipynb                        # Experimento inicial: difusão livre, Euler–Maruyama e HDF5
├── teste_potencial_fourrier.ipynb            # Estudo inicial da série de Fourier da serra (sem atenuação)
├── potencial_serra_convolucao_gaussiana.ipynb # Teoria e gráficos da convolução gaussiana e regularização tanh
├── simulacao_langevin_serra_gaussiana.ipynb  # Simulação Langevin na serra gaussiana e varredura v_B(tau)
├── Foker_plank.ipynb                         # Implementação inicial de Crank–Nicolson para Fokker–Planck
├── teste_fokker_planck_motor.py              # Evolução Fokker–Planck em domínio extenso e assimétrico
├── experimento_rampa_inclinada.py             # Langevin adimensional com carga linear
├── experimento_varredura_alpha_rampa.py       # Varredura de alpha* e ajuste linear v*(alpha*)
├── experimento_varredura_tau.py               # Varredura de tau* pela simulação de Langevin
├── experimento_varredura_tau_lote.py          # Versão vetorizada da varredura de tau
├── otimizacao_estocastica.py                   # Busca estocástica dos parâmetros adimensionais
├── otimizacao_fokker_planck.py                 # Busca determinística usando a média de Fokker–Planck
├── dados.h5                                  # Arquivo HDF5 de simulação (conteúdo não inspecionado)
└── movimento_aleatorio.h5                    # Arquivo HDF5 gerado por teste_básico.ipynb (não inspecionado)
```

---

## 4. Descrição dos arquivos importantes

### Documentos de especificação e contexto
| Arquivo | Finalidade | Conteúdo principal | Importância / Uso por agentes |
|---|---|---|---|
| [TrabMecEst2026-2.pdf](TrabMecEst2026-2.pdf) | Enunciado oficial | Equações (1)–(7), argumento físico da retificação, requisitos do artigo e referências. | **Fonte de verdade** para formulação física, simplificações permitidas ($\gamma=1$) e entregas obrigatórias. |
| [docs/operador_evolucao_fokker_planck.md](docs/operador_evolucao_fokker_planck.md) | Documentação matemática de Fokker–Planck | Derivação de Itô, forma conservativa/corrente $J$, discretização espacial centrada, Crank–Nicolson, análise de bordas e pendências. | Referência essencial antes de alterar `Foker_plank.ipynb`. Atenção: §7 cita 2 bugs que já foram corrigidos no notebook atual (ver Seção 13). |
| [docs/proximos_passos.md](docs/proximos_passos.md) | Roteiro de evolução | Proposta de propagador periódico (`spsolve`), medição de $v_B$ via corrente, grupos adimensionais e estratégias de otimização (`differential_evolution`, Powell, L-BFGS-B, JAX). | Guia de planejamento para as próximas etapas de Fokker–Planck e otimização. |
| [README.md](README.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/CURRENT_STATE.md](docs/CURRENT_STATE.md) | Contexto legado | Mapas do repositório e registro de inspeção em `2026-11-07`. | Úteis para histórico, mas **desatualizados** em alguns pontos (ver Seção 13). |

### Módulos Python (`utils_coisa/` e scripts)
| Arquivo | Finalidade | Conteúdo principal | Dependentes / Uso por agentes |
|---|---|---|---|
| [utils_coisa/__init__.py](utils_coisa/__init__.py) | Interface do pacote | Exporta `langevin`, `alpha_gaussiana`, `Fourie_atenuacao_da_serra`, `funcao_resposta` em `__all__`. | Ponto de entrada limpo para importar utilitários em novos notebooks/scripts. |
| [utils_coisa/solver.py](utils_coisa/solver.py) | Solver estocástico | Classe `langevin` com `resolver_ate_n_estatisticas(N, x0)` (retorna `tempos, media, variancia`) e `resolver_ate_n(...)` (salva histogramas em HDF5). Suporta `rng` opcional (`np.random.Generator`). | Usado por `simulacao_langevin_serra_gaussiana.ipynb` e `vizualizacao_initial.py`. **Fonte de verdade** para o solver de Langevin. |
| [utils_coisa/potencial_e_forca.py](utils_coisa/potencial_e_forca.py) | Potencial e chaveamento | `alpha_gaussiana(n, sigma, L)`, classe `Fourie_atenuacao_da_serra` (`V_original`, `forca_orginial`, `an`, `bn`, `V_fourier_calc`, `forca_fourrier_calc`, `preparar_forca`, `forca_funcao`) e `funcao_resposta(t, tau_resposta)`. | Usado por `Foker_plank.ipynb` (via `preparar_forca`/`forca_funcao`) e `simulacao_langevin_serra_gaussiana.ipynb` (com nomes antigos quebrados). **Fonte de verdade** para o potencial. |
| [utils_coisa/fokker_planck.py](utils_coisa/fokker_planck.py) | Solver reutilizável de Fokker–Planck | Classe `FokkerPlanck1D` (alias de compatibilidade `flock_plank_crank`), volumes finitos conservativos, fluxo Scharfetter–Gummel, fluxo nulo nas bordas e Crank–Nicolson com fatoração esparsa. Pode alinhar subpassos aos instantes de chaveamento. | Usado pelo notebook `Foker_plank.ipynb` e pelo teste `teste_fokker_planck_motor.py`. A positividade e convergência ainda precisam ser avaliadas numericamente. |
| [teste_fokker_planck_motor.py](teste_fokker_planck_motor.py) | Experimento determinístico da densidade | Usa `FokkerPlanck1D` para evoluir e plotar $\rho(x^*,t^*)$ e a média em domínio extenso assimétrico (padrão $[-8,30]$), com mais espaço à direita. | Monitora massa total, massa nos 2% externos e densidade mínima; esses diagnósticos ainda precisam ser avaliados executando e refinando a simulação. Não é um solver periódico. |
| [experimento_rampa_inclinada.py](experimento_rampa_inclinada.py), [experimento_varredura_alpha_rampa.py](experimento_varredura_alpha_rampa.py) | Carga linear e curva força–velocidade | Simula Langevin com parâmetros adimensionais; varre $\alpha^*$, plota $v^*(\alpha^*)$ e ajusta uma reta. | Código criado, resultados ainda precisam ser executados e interpretados. Para demonstrar subida da rampa, verificar o sinal da velocidade sob carga positiva e quantificar a incerteza. |
| [experimento_varredura_tau.py](experimento_varredura_tau.py), [experimento_varredura_tau_lote.py](experimento_varredura_tau_lote.py), [otimizacao_estocastica.py](otimizacao_estocastica.py) | Varredura e otimização por Langevin | Mede velocidades adimensionais e busca parâmetros na ordem $(\tau^*,a^*,V_0^*,\sigma^*)$. | São experimentos estocásticos; registrar sementes, incerteza e convergência antes de tratar o melhor candidato como resultado validado. |
| [otimizacao_fokker_planck.py](otimizacao_fokker_planck.py) | Busca determinística dos parâmetros | Segue a busca local de `otimizacao_estocastica.py`, calculando $v^*$ pela inclinação tardia de $\langle x^*(t^*)\rangle$ produzida por `simular_fokker_planck`. | Não usa sementes nem erro Monte Carlo. O resultado depende de domínio, resolução espacial/temporal e número de ciclos; reavalie os melhores candidatos com discretização refinada e Langevin. |
| [vizualizacao_initial.py](vizualizacao_initial.py) | Visualização interativa | Função `visualizar(self, nome_arquivo, V, F, x_min, x_max, N_forca=10)` com `Slider` e `CheckButtons` do Matplotlib sobre `.h5`. | **Quebrado no estado atual** (`ImportError` ao importar `resposta_periodica` de `utils_coisa.solver` e assinatura com `self` solto). |

### Notebooks de experimento e dados
| Arquivo | Finalidade | Conteúdo principal | Observações |
|---|---|---|---|
| [teste_básico.ipynb](teste_básico.ipynb) | Protótipo inicial de Langevin | Definição inline antiga de `langevin` (sem `rng`, tempos pré-passo em `estatisticas` e índice inteiro em `.h5`), teste de difusão livre ($V=0, f=0$) em `movimento_aleatorio.h5`, comparação com gaussiana teórica e $\text{Var}(x)=g^2 t$. | Contém célula 6 quebrada (`def po`) e célula 1 com `! pip install`. Não importar código daqui; usar `utils_coisa/solver.py`. |
| [teste_potencial_fourrier.ipynb](teste_potencial_fourrier.ipynb) | Protótipo de Fourier sem atenuação | Dedução dos coeficientes $a_n, b_n$ da serra e gráficos com $N=5$ para $V(x)$ e $F(x)$. | Material exploratório/didático inicial. |
| [potencial_serra_convolucao_gaussiana.ipynb](potencial_serra_convolucao_gaussiana.ipynb) | Estudo de suavização do potencial | Teoria da convolução periódica com núcleo gaussiano, comparação com serra original ($n_{\max}=300$) e alternativa com regularização por `tanh` ($\epsilon=0.1$) + integração numérica do potencial. | Referência teórica e comparativa. A regularização `tanh` não foi migrada para `utils_coisa/potencial_e_forca.py`. |
| [simulacao_langevin_serra_gaussiana.ipynb](simulacao_langevin_serra_gaussiana.ipynb) | Simulação principal de Langevin | Usa `utils_coisa` + interpolação `np.interp` em grade de 8193 pontos para rodar `langevin`, plotar $\langle x(t)\rangle$, $\text{Var}(x)$, $R(t)$ e executar `testar_drift(taus_resposta)` via `np.polyfit`. | Possui outputs salvos, mas **falhará se re-executado** porque chama `V_fourier` e `forca_fourrier` em vez de `V_fourier_calc` e `forca_fourrier_calc`. |
| [Foker_plank.ipynb](Foker_plank.ipynb) | Demonstração interativa de Fokker–Planck | Importa `FokkerPlanck1D` de `utils_coisa.fokker_planck`; mantém o exemplo com $x \in [-10,10]$, $N=401$, $dt=0.05$, $g=0.7$, $\tau=0.1$ e widget. | O exemplo usa fluxo nulo e deve receber `tau_resposta` em `evolucao` para alinhar o chaveamento. O Thomas antigo foi removido. |
| `dados.h5`, `movimento_aleatorio.h5` | Dados HDF5 salvos | Esperado conter datasets `"histogramas"`, `"tempo"` e `"bins"` (conforme `solver.py` e `teste_básico.ipynb`). | **Pendência de investigação**: conteúdo exato não inspecionado pois `h5py` não está instalado no ambiente Python ativo. |

---

## 5. Arquitetura e funcionamento

O projeto não é um pacote Python instalável com CLI ou testes automatizados; trata-se de um **repositório científico híbrido** composto por:
- **Camada de biblioteca (`utils_coisa/`)**: encapsula o integrador estocástico (`solver.py`) e a definição analítica/espectral do potencial serra suavizado e da onda quadrada (`potencial_e_forca.py`).
- **Camada de experimentos (`*.ipynb`)**: notebooks independentes que importam `utils_coisa` (nos notebooks mais recentes) ou definem protótipos locais (nos notebooks mais antigos e em `Foker_plank.ipynb`), executam simulações numéricas e geram visualizações estáticas ou interativas (`ipywidgets`, `matplotlib.widgets`).
- **Camada de persistência (`*.h5`)**: arquivos HDF5 gravados pelo método `langevin.resolver_ate_n` para armazenar séries temporais de histogramas sem manter todas as trajetórias em memória.

### Modelo físico-matemático implementado
1. **Equação de Langevin superamortecida** ($\gamma = 1$):
   $$dx = -V'(x)f(t)\,dt + g\,dW_t, \qquad dW_t \sim \mathcal{N}(0, dt), \qquad D = \frac{g^2}{2} = k_B T.$$
2. **Potencial serra dentada periódico** (período $L = a + b$):
   - Crescente em $[0, b)$ com inclinação $V_0/b$ (força $-V_0/b$).
   - Decrescente em $[b, L)$ com inclinação $-V_0/a$ (força $+V_0/a$).
   - Suavizado por convolução gaussiana periódica via multiplicação dos coeficientes de Fourier $a_n, b_n$ por $\alpha_n = \exp\left(-\frac{1}{2}(2\pi n \sigma / L)^2\right)$.
3. **Equação de Fokker–Planck** (em `Foker_plank.ipynb` e `teste_fokker_planck_motor.py`):
   $$\frac{\partial p}{\partial t} = -\frac{\partial J}{\partial x}, \qquad J(x,t) = F(x,t)p(x,t) - D\frac{\partial p}{\partial x}.$$
   Em `Foker_plank.ipynb`, a implementação antiga usa diferenças centradas e o algoritmo de Thomas. Em `teste_fokker_planck_motor.py`, o fluxo é discretizado por volumes finitos conservativos e cada meia fase é avançada por Crank–Nicolson com fatoração esparsa.

---

## 6. Tecnologias e dependências

- **Linguagem**: Python 3 (ambiente observado: `/opt/anaconda3/envs/ambiente_aluno/bin/python3`, Python `3.13.15`).
- **Bibliotecas declaradas em [requeriments.txt](requeriments.txt)**:
  - `numpy` (presente: `2.5.2`) — álgebra vetorial, Fourier, histogramas, `np.interp`, `np.trapezoid`, `np.polyfit`.
  - `matplotlib` (presente: `3.11.1`) — gráficos 2D e widgets (`Slider`, `CheckButtons`).
  - `scipy` (presente: `1.18.0`) — matrizes esparsas (`scipy.sparse.diags`).
  - `h5py` (**ausente** no ambiente `ambiente_aluno`) — leitura/escrita de `.h5` em `solver.py`, `vizualizacao_initial.py`, `teste_básico.ipynb` e import não utilizado em `Foker_plank.ipynb`.
- **Bibliotecas adicionais usadas nos notebooks** (não listadas em `requeriments.txt`):
  - `ipywidgets` (`8.1.9` instalado) e `IPython.display` — sliders interativos em `Foker_plank.ipynb` e `teste_básico.ipynb`.
  - `functools.partial` (stdlib) — fixação de `sigma` e `L` em `alpha_gaussiana`.

---

## 7. Fluxos de trabalho

### Fluxo A — Simulação de Langevin e cálculo de drift (`simulacao_langevin_serra_gaussiana.ipynb`)
1. Instanciar `alpha = partial(alpha_gaussiana, sigma=sigma, L=L)` e `serra = Fourie_atenuacao_da_serra(alpha, a, L, V_0)`.
2. Pré-computar a força em uma grade fina de um período (`np.linspace(0.0, L, 8193)`) usando `forca_fourrier_calc` (ou `preparar_forca` + `forca_funcao`) e envolver em `np.interp(np.mod(x, L), ...)`.
3. Definir `vderivada(x) = -forca(x)` (inversão de sinal obrigatória!) e `funcao_resposta` discreta por passo `n`.
4. Instanciar `langevin(...)` e chamar `resolver_ate_n_estatisticas(N, x0)` (para $\langle x(t)\rangle$ e $\text{Var}(x)$) ou `resolver_ate_n(...)` (para salvar histogramas em `.h5`).
5. Estimar $v_B(\tau)$ descartando ciclos transientes e ajustando uma reta (`np.polyfit(..., deg=1)[0]`) sobre os ciclos de medição, usando `dt_sim = tau / passos_por_intervalo` para alinhar passos ao chaveamento.

### Fluxo B — Evolução de Fokker–Planck (`Foker_plank.ipynb`)
1. Definir malha uniforme `espaco` (ex.: `np.linspace(-10, 10, 401)`) e condição inicial gaussiana normalizada via `np.trapezoid(p0, espaco)`.
2. Construir a força via `serra.preparar_forca(...)` e `serra.forca_funcao(x - 0.75, ...)` multiplicada por `funcao_resposta(t, tau_resposta)`.
3. Instanciar `flock_plank_crank(g=g, F=F)` e executar `evolucao(dt, p0, N_max, espaco, salvar_distribuicao=True)`.
4. Visualizar distribuição, média e força com `matplotlib` / `ipywidgets`.

---

## 8. Regras de negócio (Regras físicas e matemáticas do problema)

1. **Simplificação $\gamma = 1$**: adotada em todo o código por permissão explícita do enunciado. Implica $D = g^2/2 = k_B T$ e igualdade numérica entre força e velocidade de deriva. Caso $\gamma \ne 1$ seja introduzido no futuro, deve-se dividir $F$ por $\gamma$ e usar $D = g^2/(2\gamma^2)$.
2. **Estado inicial e fase de chaveamento**: em $t=0$ a partícula parte de $x=0$ (delta de Dirac ou gaussiana estreita) com o potencial **desligado** ($f(t)=0$ para $0 \le t < \tau$), alternando para ligado em $\tau \le t < 2\tau$ com período $2\tau$.
3. **Suavidade do potencial**: $V(x)$ deve ser diferenciável/suave para a integração da Eq. (1). A serra por partes (`V_original`) serve apenas como referência visual, nunca para integração direta de Langevin.
4. **Quebra de simetria e direção do drift**: com `b = L - a` e `a > b` (ex.: `a = 1.5, b = 0.5`), o trecho crescente $[0, b)$ é mais curto que o decrescente $[b, L)$, produzindo retificação positiva ($v_B > 0$) na janela $b < \sqrt{2D\tau} \ll a$.
5. **Conservação e positividade em Fokker–Planck**: soluções válidas devem preservar massa ($\int p\,dx = 1$) e $p(x,t) \ge 0$ (sem "corrigir artificialmente" valores negativos para inflar métricas, conforme `docs/proximos_passos.md`).

---

## 9. Convenções e padrões

- **Sinal da força vs. derivada do potencial**:
  - `utils_coisa/solver.py` (`langevin`): espera `vderivada` = $dV/dx$ e aplica `-vderivada * resposta * dt`.
  - `utils_coisa/potencial_e_forca.py`: retorna a **força** $F(x) = -dV/dx$. Sempre passar `-forca(x)` ao `langevin`.
  - `Foker_plank.ipynb` (`flock_plank_crank`): espera diretamente a **força** $F(x, t) = -V'(x)f(t)$.
- **Convenção de tempos no solver de Langevin** (`utils_coisa/solver.py`):
  - `funcao_resposta(i)` recebe o índice inteiro do passo `i` ($0, 1, \dots, N-1$), avaliado no início do passo ($t_i = i\,\Delta t$).
  - Os tempos retornados por `resolver_ate_n_estatisticas` e gravados em `resolver_ate_n` são **pós-passo**: `(i + 1) * dt`.
- **Critério de parada da série de Fourier** (`potencial_e_forca.py`):
  - `parada="N_stop"` trunca em `N_stop` harmônicos.
  - `parada="tol_erro"` interrompe quando o módulo dos coeficientes do próximo harmônico (do potencial em `V_fourier_calc` ou da força em `forca_fourrier_calc` / `preparar_forca`) cai abaixo de `tol_erro`.
- **Idioma**: código, comentários, docstrings (majoritariamente) e documentação em português brasileiro, com termos técnicos de física estatística em português/inglês.
- **Nomes com grafia particular mantidos no código**: `utils_coisa`, `Fourie_atenuacao_da_serra`, `forca_orginial`, `forca_fourrier_calc`, `winner_process`, `flock_plank_crank`, `requeriments.txt`. Não renomear sem atualizar todos os dependentes.

---

## 10. Integrações e APIs

Não há APIs web, bancos de dados ou serviços externos. As interfaces internas principais são:

- **`utils_coisa.langevin`** (`utils_coisa/solver.py`):
  - `__init__(dt, tau_resposta, g, N_pontos, vderivada, funcao_resposta, rng=None)`
  - `resolver_ate_n_estatisticas(N, x0) -> (tempos, media, variancia)`
  - `resolver_ate_n(N, x0, quando_salvar_passo, bins=100, range_hist=None, nome_arquivo="dados.h5")` -> gera HDF5 com datasets `"histogramas"` `(n_salvos, bins)`, `"tempo"` `(n_salvos,)` e `"bins"` `(bins,)`. Importa `h5py` localmente apenas neste método.
- **`utils_coisa.Fourie_atenuacao_da_serra`** (`utils_coisa/potencial_e_forca.py`):
  - `__init__(alpha: callable, a: float, L: float, V_0)`
  - `V_original(x)`, `forca_orginial(x)`, `an(n, atenuado=True)`, `bn(n, atenuado=True)`
  - `V_fourier_calc(x, parada="tol_erro", N_stop=5, tol_erro=0.1, atenuado=True)`
  - `forca_fourrier_calc(x, parada="tol_erro", N_stop=5, tol_erro=0.1, atenuado=True)`
  - `preparar_forca(parada="N_stop", N_stop=5, tol_erro=0.1, atenuado=True) -> (harmonicos, forca_an, forca_bn)`
  - `forca_funcao(x, harmonicos, forca_an, forca_bn)` — avaliação rápida com coeficientes pré-calculados.
- **`utils_coisa.alpha_gaussiana(n, sigma, L)`** e **`utils_coisa.funcao_resposta(t, tau_resposta)`**.
- **`flock_plank_crank`** (`Foker_plank.ipynb`, Célula 0):
  - `__init__(g, F)`
  - `gerar_matrix(n, dt, espaco) -> (A_info, B_info)`
  - `evolucao(dt, p0, N_max, espaco, salvar_distribuicao=False) -> (p_completa, media_info, var_info)`
  - `calcular_estatistica(p, ço)` e `resolver_thomas(cima, baixo, meio, y)`.

---

## 11. Configurações importantes

Não há arquivos de configuração (`.yaml`, `.toml`, `.env`). Os parâmetros físicos e numéricos são definidos diretamente nos notebooks:
- **Série de Fourier + Gaussiana** (`simulacao_langevin_serra_gaussiana.ipynb` e `Foker_plank.ipynb`): `V_0 = 1.0` (ou `0.7`), `a = 1.5`, `L = 2.0` (`b = 0.5`), `sigma = 0.2` (ou `0.15`), `N_modos = 80` (ou `70`).
- **Langevin** (`simulacao_langevin_serra_gaussiana.ipynb`): `dt = 0.01` (ou `0.005` na varredura), `tempo_total = 100.0`, `tau_resposta = 0.5`, `g = 0.7` (e `g_ruido = 2` na varredura), `n_particulas = 2000` (ou `1000`), `x0 = 0.0`.
- **Fokker–Planck** (`Foker_plank.ipynb`): `espaco = np.linspace(-10, 10, 401)` ($\Delta x = 0.05$), `g = 0.7`, `dt = 0.05`, `N_max = 1000`, `sigma0 = 0.05`, `tau_resposta = 0.1`, deslocamento espacial `x - 0.75` na força.

---

## 12. Dependências entre módulos

```text
utils_coisa/solver.py ◄────────────────────── simulacao_langevin_serra_gaussiana.ipynb
        ▲                                                   │
        │ (import quebrado: resposta_periodica)             ▼
vizualizacao_initial.py                        utils_coisa/potencial_e_forca.py
                                                            ▲
                                                            │
                                                    Foker_plank.ipynb
```

- `utils_coisa/__init__.py` depende de `utils_coisa/solver.py` e `utils_coisa/potencial_e_forca.py`.
- `utils_coisa/solver.py` depende de `numpy` e, apenas em `resolver_ate_n`, de `h5py` (import local).
- `utils_coisa/potencial_e_forca.py` depende apenas de `numpy`.
- `simulacao_langevin_serra_gaussiana.ipynb` depende de `utils_coisa.solver` e `utils_coisa.potencial_e_forca` (atualmente quebrado por divergência de nomes de métodos).
- `Foker_plank.ipynb` depende de `numpy`, `scipy.sparse.diags`, `h5py` (não utilizado), `ipywidgets` e `utils_coisa.potencial_e_forca`.
- `teste_básico.ipynb`, `teste_potencial_fourrier.ipynb` e `potencial_serra_convolucao_gaussiana.ipynb` são autocontidos (não importam `utils_coisa`).

---

## 13. Problemas e limitações conhecidos

1. **Chamadas quebradas em `simulacao_langevin_serra_gaussiana.ipynb`**: o notebook chama `serra.V_fourier(...)` e `serra.forca_fourrier(...)` (Células 3 e 5), mas em `utils_coisa/potencial_e_forca.py` os métodos foram renomeados para `V_fourier_calc` e `forca_fourrier_calc`. Re-executar o notebook falhará com `AttributeError`.
2. **Import quebrado e assinatura incorreta em `vizualizacao_initial.py`**: importa `resposta_periodica` de `utils_coisa.solver` (inexistente; o equivalente é `funcao_resposta` em `utils_coisa.potencial_e_forca`) e declara `def visualizar(self, ...)` fora de classe.
3. **Dependência `h5py` ausente no ambiente**: `h5py` não está instalado em `/opt/anaconda3/envs/ambiente_aluno` e `requeriments.txt` tem grafia incorreta (`requeriments.txt`) e não inclui `ipywidgets`. Além disso, `Foker_plank.ipynb` importa `h5py` no topo sem usá-lo.
4. **Limitações físicas e numéricas do solver Fokker–Planck** (`utils_coisa/fokker_planck.py`):
   - O fluxo nulo é uma aproximação de borda refletora; no experimento em domínio extenso é preciso confirmar que a massa próxima às bordas é desprezível e repetir com domínio maior.
   - Crank–Nicolson não garante positividade incondicionalmente; verificar densidades negativas e convergência ao refinar espaço e tempo. O fluxo Scharfetter–Gummel evita a perda de monotonicidade espacial do fluxo centrado quando o número de Péclet de célula é alto.
   - O módulo ainda não implementa célula periódica nem calcula corrente para acompanhar o deslocamento acumulado na reta.
5. **Documentação desatualizada / conflitante**:
   - `README.md` e `docs/ARCHITECTURE.md` citam `teste_potencial.ipynb`, cujo nome real é `teste_potencial_fourrier.ipynb`.
   - `README.md` e `docs/CURRENT_STATE.md` citam uma subpasta espelhada `Trabalho-de-Mec-nica-Estat-stica-/`, que **não existe** no diretório atual.
   - `README.md` referencia `~/AI_CONTEXT/orientacoes/Trabalho_de_Mecanica_Estatistica.md` (externo ao repositório, não verificado).
   - `docs/CURRENT_STATE.md` afirma que `simulacao_langevin_serra_gaussiana.ipynb` não foi executado, mas o arquivo possui outputs salvos.
   - `docs/operador_evolucao_fokker_planck.md` (§7) lista como pendentes em `Foker_plank.ipynb` dois bugs (`F(x,t)` sem `* resposta` e escrita incondicional em `p_completa[n+1]` quando `salvar_distribuicao=False`) que **já foram corrigidos** na versão atual do notebook.
6. **Divergência entre `teste_básico.ipynb` e `utils_coisa/solver.py`**: a classe `langevin` duplicada em `teste_básico.ipynb` usa convenções antigas de tempo (`i` em vez de `(i+1)*dt` no `.h5`, `np.arange(N)*dt` em vez de `(np.arange(N)+1)*dt` nas estatísticas) e possui célula 6 inválida (`def po`).
7. **Lacunas em relação ao enunciado (`TrabMecEst2026-2.pdf`)**: há agora scripts para a rampa inclinada e para a evolução da densidade por Fokker–Planck, mas seus resultados ainda precisam ser executados, validados e comparados. Falta a comparação quantitativa direta entre Fokker–Planck e Langevin, a validação de $v_B(\tau)$ contra $c - b < \sqrt{2D\tau} \ll b - a$, e demonstrar com resultados que o motor sobe uma rampa. Também falta redigir o artigo com a motivação biológica exigida, exemplo tecnológico/biológico adicional, conclusão e referências.
8. **Pendências de investigação**: conteúdo exato (shapes, metadados, parâmetros usados na geração) de `dados.h5` e `movimento_aleatorio.h5` não pôde ser verificado sem `h5py`.

---

## 14. Cuidados que os agentes devem ter

- **Não confundir sinal de `vderivada` e `forca`**: `langevin` recebe $V'(x)$ e subtrai; `Fourie_atenuacao_da_serra` retorna $F(x) = -V'(x)$. Inverter ou esquecer o sinal `-` inverte o sentido do motor.
- **Não copiar código de `teste_básico.ipynb` ou `vizualizacao_initial.py`**: ambos contêm código legado/quebrado. Use sempre `utils_coisa/` como base.
- **Cuidado ao calcular gradientes em $\tau$**: como alertado em `docs/proximos_passos.md`, chavear com módulo/comparação booleana em passo fixo gera descontinuidades em $\tau$; prefira `dt = tau / M` com $M$ fixo por meia fase.
- **Cuidado com `Foker_plank.ipynb`**: não assumir conservação de probabilidade ou regime estacionário periódico antes de implementar as condições de contorno adequadas e verificar `dx * sum(p)`.
- **Preservar compatibilidade de nomes**: não renomear símbolos com typos (`flock_plank_crank`, `Fourie_atenuacao_da_serra`, `forca_orginial`, `forca_fourrier_calc`, `winner_process`) sem atualizar todos os notebooks que os referenciam.

---

## 15. Orientações para novos agentes

1. **O que saber antes de começar**: este é um projeto acadêmico de Física Estatística em Python/Jupyter. O núcleo funcional está em `utils_coisa/`, os experimentos em `*.ipynb` e o planejamento de evolução em `docs/`. Não há suíte de testes automatizados (`pytest`) nem ambiente com `h5py` instalado por padrão.
2. **Quais arquivos ler primeiro** (em ordem):
   1. Este [AGENT_CONTEXT.md](AGENT_CONTEXT.md).
   2. [TrabMecEst2026-2.pdf](TrabMecEst2026-2.pdf) (objetivos e equações oficiais).
   3. [utils_coisa/solver.py](utils_coisa/solver.py) e [utils_coisa/potencial_e_forca.py](utils_coisa/potencial_e_forca.py).
   4. [docs/operador_evolucao_fokker_planck.md](docs/operador_evolucao_fokker_planck.md) e [docs/proximos_passos.md](docs/proximos_passos.md) (se a tarefa envolver Fokker–Planck ou otimização).
3. **Fontes de verdade**:
   - Requisitos e equações físicas: [TrabMecEst2026-2.pdf](TrabMecEst2026-2.pdf).
   - Solver de Langevin: [utils_coisa/solver.py](utils_coisa/solver.py).
   - Potencial serra suavizado e chaveamento: [utils_coisa/potencial_e_forca.py](utils_coisa/potencial_e_forca.py).
   - Não confie cegamente em `README.md` ou `docs/CURRENT_STATE.md` sem conferir os arquivos reais.
4. **Partes que exigem cuidado especial**:
   - Condições de contorno e chaveamento descontínuo no notebook legado `Foker_plank.ipynb`. O novo `teste_fokker_planck_motor.py` usa domínio finito assimétrico com fluxo nulo; confirmar que a massa junto às bordas é desprezível e repetir com domínio maior para verificar independência das bordas.
   - Divergência de nomes entre `utils_coisa/potencial_e_forca.py` e `simulacao_langevin_serra_gaussiana.ipynb`.
   - Scripts que dependem de `h5py` (ausente no Python padrão do ambiente).
5. **Como evitar retrabalho e conflitos**:
   - Centralize novas implementações reutilizáveis (ex.: solver periódico de Fokker–Planck, potencial com rampa $V(x)+\alpha x$, cálculo de corrente) em módulos dentro de `utils_coisa/` e exponha-as em `utils_coisa/__init__.py`, mantendo os notebooks finos e focados em experimentos/gráficos.
   - Antes de editar qualquer notebook, verifique se ele executa de ponta a ponta no ambiente disponível.
   - Ao corrigir nomes ou assinaturas em `utils_coisa/`, faça grep em todo o repositório para atualizar todos os chamadores.
6. **Como adicionar novas funcionalidades respeitando a arquitetura**:
   - **Novo potencial / rampa inclinada**: adicionar método ou classe em `utils_coisa/potencial_e_forca.py` seguindo a convenção de retornar $F(x) = -dV/dx$ (e documentar claramente na docstring).
   - **Solver de Fokker–Planck**: `teste_fokker_planck_motor.py` é um experimento independente em domínio extenso, não substitui o solver periódico proposto em `docs/proximos_passos.md`. Validar o caso de difusão livre, conservação, positividade e convergência em $dx^*$, passo temporal e extensão do domínio antes de interpretar resultados. Um desenvolvimento periódico deve ainda medir corrente $J$ para acompanhar o drift na reta.
   - **Validação**: sempre validar novos solvers contra casos analíticos conhecidos (difusão livre com $\sigma^2(t) = \sigma_0^2 + 2Dt$ e potencial estático com corrente estacionária nula).

---

## 16. Glossário de termos específicos

- **Motor Browniano / Catraca Browniana (*Flashing Ratchet*)**: sistema fora do equilíbrio onde flutuações térmicas são retificadas em movimento dirigido pela combinação de assimetria espacial ($a \ne b$) e chaveamento temporal ($f(t)$).
- **Regime superamortecido**: limite em que o atrito viscoso $\gamma$ domina sobre a inércia ($m\ddot{x} \approx 0$), reduzindo a equação de Langevin à primeira ordem.
- **Método de Euler–Maruyama**: esquema explícito de primeira ordem para EDEs: $x_{n+1} = x_n + u(x_n, t_n)\Delta t + g\Delta W_n$, com $\Delta W_n \sim \mathcal{N}(0, \Delta t)$.
- **Equação de Fokker–Planck**: EDP determinística que governa a evolução temporal da densidade de probabilidade $p(x,t)$ associada a um processo de Langevin.
- **Esquema de Crank–Nicolson**: método implícito de segunda ordem no tempo (média entre os instantes $n$ e $n+1$) usado em `Foker_plank.ipynb`.
- **Algoritmo de Thomas (TDMA)**: método $O(N)$ para resolver sistemas lineares tridiagonais não cíclicos.
- **Convolução gaussiana periódica**: suavização da serra dentada por média local com núcleo gaussiano periodizado $G_{\sigma,L}$, calculada no espaço de Fourier via atenuação $\alpha_n = \exp(-\frac{1}{2}(2\pi n\sigma/L)^2)$.
- **`tau_resposta` ($\tau$)**: duração de cada meia fase (ligada ou desligada) da onda quadrada $f(t)$ de período $2\tau$.
- **Velocidade de drift ($v_B$)**: velocidade média assintótica da partícula, $\lim_{t\to\infty} \langle x(t) \rangle / t$ (ou obtida via integral espacial da corrente $J$ no caso periódico).

---

## 17. Referências para aprofundamento

- **Enunciado e bibliografia base**: [TrabMecEst2026-2.pdf](TrabMecEst2026-2.pdf) — cita Feynman (1963), Astumian & Bier (*PRL* 72, 1994), Astumian (*Science* 276, 1997; *Biophys. J.* 108, 2015), Hwanga & Karplus (*PNAS* 116, 2019) e Hänggi & Marchesoni (*Rev. Mod. Phys.* 81, 2009).
- **Derivação discreta do operador de Fokker–Planck**: [docs/operador_evolucao_fokker_planck.md](docs/operador_evolucao_fokker_planck.md).
- **Roteiro de periodicidade e otimização**: [docs/proximos_passos.md](docs/proximos_passos.md).
- **Regularização por convolução gaussiana vs. `tanh`**: [potencial_serra_convolucao_gaussiana.ipynb](potencial_serra_convolucao_gaussiana.ipynb).
