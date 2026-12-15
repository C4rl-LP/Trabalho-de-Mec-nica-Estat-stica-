"""Reproduz seletivamente as figuras do artigo usando os scripts existentes."""

import argparse
from functools import partial

from experimentos import (
    experimento_comparacao_langevin_fokker_planck,
    grafico_langevin_trajetorias,
    plot_potencial_e_forca,
)


def _info_fig2(**_kwargs):
    print(
        "Figura 2 (stencil de Crank–Nicolson): figura ilustrativa, "
        "sem reprodutibilidade por código."
    )


def _info_script_dedicado(nome_figura, script):
    print(
        f"{nome_figura}: não é gerada pelos três scripts principais; "
        f"utilize `{script}`."
    )


_PARAMS_COMP = dict(
    tau_star=0.1,
    a_star=0.94,
    V0_star=2.8125,
    sigma_star=0.0201,
    dt_relativo=0.02,
    tempo_total_star=10.0,
    L=2.0,
    g=1.0,
    n_particulas=10000,
    n_modos=15,
    largura_inicial_star=0.05,
    coeficiente_angular_potencial=0.0,
    x_min_fp_star=-50.0,
    x_max_fp_star=100.0,
    n_bootstrap=200,
)

CATALOGO = {
    "1": {
        "descricao": "Figura 1: Potencial e força (configuração de referência)",
        "chave_execucao": "fig1",
        "executar": partial(
            plot_potencial_e_forca.main,
            L=2.0,
            g=1.0,
            a_star=0.9479,
            V0_star=2.8125,
            sigma_star=0.0201,
            n_modos=15,
            n_pontos=2001,
            nome_arquivo="fig01_potencial_e_forca.png",
        ),
    },
    "2": {
        "descricao": "Figura 2: Stencil de Crank–Nicolson (ilustrativa, sem código)",
        "chave_execucao": "fig2",
        "executar": _info_fig2,
    },
    "3": {
        "descricao": "Figura 3: Trajetórias de Langevin (1000 partículas, dt*=0.01)",
        "chave_execucao": "fig3",
        "executar": partial(
            grafico_langevin_trajetorias.main,
            parametros=(0.1, 0.9479, 2.8125, 0.0201),
            alpha_rampa_star=0.0,
            n_particulas=1000,
            L=2.0,
            g=1.0,
            dt_star=0.01,
            tempo_total_star=100.0,
            n_modos=15,
            nome_arquivo="fig03_langevin_1000_particulas.png",
        ),
    },
    "4a": {
        "descricao": "Figura 4a (Teste 1): Langevin com dt*=0.01, N=100, 15 modos",
        "chave_execucao": "fig4a",
        "executar": partial(
            grafico_langevin_trajetorias.main,
            parametros=(0.1, 0.9479, 2.8125, 0.0201),
            alpha_rampa_star=0.0,
            n_particulas=100,
            L=2.0,
            g=1.0,
            dt_star=0.01,
            tempo_total_star=100.0,
            n_modos=15,
            nome_arquivo="fig04a_teste1_100_particulas.png",
        ),
    },
    "4b": {
        "descricao": "Figura 4b (Teste 2): Langevin com dt*=0.05, N=1000, 150 modos",
        "chave_execucao": "fig4b",
        "executar": partial(
            grafico_langevin_trajetorias.main,
            parametros=(0.1, 0.9479, 2.8125, 0.0201),
            alpha_rampa_star=0.0,
            n_particulas=1000,
            L=2.0,
            g=1.0,
            dt_star=0.05,
            tempo_total_star=100.0,
            n_modos=150,
            nome_arquivo="fig04b_teste2_150_modos.png",
        ),
    },
    "4c": {
        "descricao": "Figura 4c (Teste 3): Langevin com dt*=0.01, N=1000, 15 modos",
        "chave_execucao": "fig4c",
        "executar": partial(
            grafico_langevin_trajetorias.main,
            parametros=(0.1, 0.9479, 2.8125, 0.0201),
            alpha_rampa_star=0.0,
            n_particulas=1000,
            L=2.0,
            g=1.0,
            dt_star=0.01,
            tempo_total_star=100.0,
            n_modos=15,
            nome_arquivo="fig04c_teste3_dt001.png",
        ),
    },
    "5": {
        "descricao": "Figura 5: Comparação das médias (Langevin vs Fokker–Planck)",
        "chave_execucao": "fig5_7",
        "executar": partial(
            experimento_comparacao_langevin_fokker_planck.main,
            **_PARAMS_COMP,
            dx_fp_star=0.00125,
            prefixo_arquivo="fig05_07_comparacao",
        ),
    },
    "6": {
        "descricao": "Figura 6: Comparação das variâncias (Langevin vs Fokker–Planck)",
        "chave_execucao": "fig5_7",
        "executar": partial(
            experimento_comparacao_langevin_fokker_planck.main,
            **_PARAMS_COMP,
            dx_fp_star=0.00125,
            prefixo_arquivo="fig05_07_comparacao",
        ),
    },
    "7": {
        "descricao": "Figura 7: Evolução da densidade rho(x*, t*) em t*=0.2, 5, 10",
        "chave_execucao": "fig5_7",
        "executar": partial(
            experimento_comparacao_langevin_fokker_planck.main,
            **_PARAMS_COMP,
            dx_fp_star=0.00125,
            prefixo_arquivo="fig05_07_comparacao",
        ),
    },
    "8a": {
        "descricao": "Figura 8a: Comparação de médias com dx*=0.0125",
        "chave_execucao": "fig8a",
        "executar": partial(
            experimento_comparacao_langevin_fokker_planck.main,
            **_PARAMS_COMP,
            dx_fp_star=0.0125,
            prefixo_arquivo="fig08a_dx_00125",
        ),
    },
    "8b": {
        "descricao": "Figura 8b: Comparação de médias com dx*=0.005",
        "chave_execucao": "fig8b",
        "executar": partial(
            experimento_comparacao_langevin_fokker_planck.main,
            **_PARAMS_COMP,
            dx_fp_star=0.005,
            prefixo_arquivo="fig08b_dx_0005",
        ),
    },
    "9": {
        "descricao": "Figura 9: Varredura de tau* (use experimento_varredura_tau.py)",
        "chave_execucao": "fig9",
        "executar": partial(
            _info_script_dedicado,
            "Figura 9",
            "python -m experimentos.experimento_varredura_tau",
        ),
    },
    "10": {
        "descricao": "Figura 10: Variância das trajetórias para configuração otimizada",
        "chave_execucao": "fig10",
        "executar": partial(
            grafico_langevin_trajetorias.main,
            parametros=(0.04828, 0.93925, 2.90536, 0.01582),
            alpha_rampa_star=0.0,
            n_particulas=2000,
            L=2.0,
            g=1.0,
            dt_star=0.02 * 0.04828,
            tempo_total_star=25.0,
            n_modos=15,
            semente=17,
            nome_arquivo="fig10_variancia_otimizada.png",
        ),
    },
    "11": {
        "descricao": "Figura 11: Otimização estocástica (use otimizacao_estocastica.py)",
        "chave_execucao": "fig11",
        "executar": partial(
            _info_script_dedicado,
            "Figura 11",
            "python -m experimentos.otimizacao_estocastica",
        ),
    },
    "12": {
        "descricao": "Figura 12: Potencial e força da configuração otimizada",
        "chave_execucao": "fig12",
        "executar": partial(
            plot_potencial_e_forca.main,
            L=2.0,
            g=1.0,
            a_star=0.93925,
            V0_star=2.90536,
            sigma_star=0.01582,
            n_modos=15,
            n_pontos=2001,
            nome_arquivo="fig12_potencial_e_forca_otimizado.png",
        ),
    },
    "13": {
        "descricao": "Figura 13: Varredura de rampa v*(alpha*) (use experimento_varredura_alpha_rampa.py)",
        "chave_execucao": "fig13",
        "executar": partial(
            _info_script_dedicado,
            "Figura 13",
            "python -m experimentos.experimento_varredura_alpha_rampa",
        ),
    },
}

ATALHOS = {
    "4": ("4a", "4b", "4c"),
    "8": ("8a", "8b"),
    "todas": tuple(CATALOGO.keys()),
}


def expandir_selecao(itens):
    """Expande atalhos como '4', '8' e 'todas' para chaves do catálogo."""
    selecionadas = []
    for item in itens:
        chave = item.lower().removeprefix("fig")
        if chave in ATALHOS:
            selecionadas.extend(ATALHOS[chave])
        elif chave in CATALOGO:
            selecionadas.append(chave)
        else:
            opcoes = ", ".join([*CATALOGO.keys(), *ATALHOS.keys()])
            raise SystemExit(
                f"Figura inválida: {item!r}. Opções disponíveis: {opcoes}"
            )
    return selecionadas


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reproduz seletivamente as figuras de artigo/motores_brownianos/name.tex "
            "reaproveitando os scripts existentes em experimentos/."
        )
    )
    parser.add_argument(
        "figuras",
        nargs="*",
        help="Identificadores das figuras (ex: 1 3 4a 5 8b 10 12 ou 'todas').",
    )
    parser.add_argument(
        "--listar",
        action="store_true",
        help="Lista todas as figuras disponíveis e encerra.",
    )
    parser.add_argument(
        "--sem-janela",
        action="store_true",
        help="Salva as figuras sem abrir janelas interativas (plt.show).",
    )
    args = parser.parse_args()

    if args.listar or not args.figuras:
        print("Figuras disponíveis:")
        for chave, info in CATALOGO.items():
            print(f"  {chave:>3} - {info['descricao']}")
        print("\nAtalhos: 4 (4a, 4b, 4c), 8 (8a, 8b), todas")
        return

    chaves = expandir_selecao(args.figuras)
    executadas = set()
    for chave in chaves:
        entrada = CATALOGO[chave]
        chave_exec = entrada["chave_execucao"]
        if chave_exec in executadas:
            print(f"Pulando {chave} (já executada no mesmo lote: {chave_exec}).")
            continue
        executadas.add(chave_exec)
        print(f"\n>>> {entrada['descricao']}")
        entrada["executar"](mostrar=not args.sem_janela)


if __name__ == "__main__":
    main()
