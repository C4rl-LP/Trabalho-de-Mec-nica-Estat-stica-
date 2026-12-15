# Trabalho de Mecânica Estatística

Simulações de motores brownianos por trajetórias de Langevin e pela equação de
Fokker–Planck. O núcleo reutilizável está no pacote `motores_brownianos`; os
pontos de entrada executáveis ficam em `experimentos/`.

## Instalação

```bash
python -m pip install -e .
```

Para usar também os notebooks, instale `python -m pip install -e ".[notebooks]"`.
O arquivo padronizado de dependências é `requirements.txt`; `requeriments.txt`
continua como alias para compatibilidade.

## Executar

Execute os experimentos como módulos a partir da raiz do repositório, por
exemplo:

```bash
python -m experimentos.experimento_varredura_alpha_rampa
python -m experimentos.teste_fokker_planck_motor
python -m unittest discover -s tests -v
```

Os scripts antigos na raiz são wrappers de compatibilidade. O pacote antigo
`utils_coisa` também reexporta a API de `motores_brownianos`; código novo deve
importar diretamente do pacote novo.

## Reproduzir figuras do artigo

O script `experimentos/reproduzir_figuras.py` permite selecionar quais figuras de
`artigo/motores_brownianos/name.tex` gerar, reaproveitando diretamente os
scripts já existentes em `experimentos/` (sem duplicar código de plotagem):

- **Figura 2** (stencil de Crank–Nicolson): ilustrativa, não possui
  reprodutibilidade por código.
- **Figuras 1 e 12** (potencial e força): `experimentos/plot_potencial_e_forca.py`.
- **Figuras 3, 4 (`4a`, `4b`, `4c`) e 10** (trajetórias de Langevin, testes
  numéricos 1–3 e variância): `experimentos/grafico_langevin_trajetorias.py`.
- **Figuras 5, 6, 7 e 8 (`8a`, `8b`)** (comparação Langevin vs Fokker–Planck e
  convergência em $\Delta x^*$): `experimentos/experimento_comparacao_langevin_fokker_planck.py`.

Para listar todas as figuras disponíveis:

```bash
python -m experimentos.reproduzir_figuras --listar
```

Para reproduzir apenas as figuras desejadas (salvando em `resultados/figuras/`):

```bash
python -m experimentos.reproduzir_figuras 1 12
python -m experimentos.reproduzir_figuras 3 4a 4b 4c 10
python -m experimentos.reproduzir_figuras 5 8a --sem-janela
```

Use `--sem-janela` para apenas salvar os arquivos PNG em `resultados/figuras/`
sem abrir janelas interativas do Matplotlib. Os atalhos `4` (executa `4a`, `4b`
e `4c`), `8` (executa `8a` e `8b`) e `todas` também são aceitos. As figuras 5,
6 e 7 compartilham a mesma simulação e são geradas em uma única execução quando
mais de uma delas é selecionada.

## Estrutura

- `motores_brownianos/`: solver de Langevin, solver e experimento de
  Fokker–Planck, potencial, rampa, parâmetros e análise.
- `experimentos/`: scripts executáveis de varredura, comparação e otimização.
- `notebooks/`: notebooks Jupyter mantidos no projeto.
- `artigo/`: enunciado e textos do trabalho, incluindo o relatório LaTeX da
  varredura da rampa.
- `resultados/figuras/`: figuras dos experimentos.
- `resultados/dados/`: dados HDF5 e tabelas geradas.
- `resultados/potencial_rampa/`: curvas, ajustes e CSV da varredura de carga.
- `docs/`: arquitetura, estado atual e notas técnicas.
- `tests/`: verificações rápidas executáveis com `unittest`.

## Convenções científicas

Os parâmetros adimensionais seguem
$\tau=\tau^*L^2/g^2$, $a=a^*L$, $V_0=V_0^*g^2$ e
$\sigma=\sigma^*L$. O domínio físico deste modelo requer $0<a^*<1$.
O solver de Langevin recebe $dV/dx$; as rotinas de potencial retornam a força
$F=-dV/dx$, portanto a conversão de sinal precisa ser mantida.

Veja [docs/CURRENT_STATE.md](docs/CURRENT_STATE.md) para o estado verificado e
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) para o mapa dos módulos.
