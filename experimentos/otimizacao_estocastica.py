"""Ponto de entrada para a busca estocástica do motor."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from motores_brownianos.analise import ajustar_reta
from motores_brownianos.otimizacao import otimizar_motor, velocidade_para_tau_lote
from motores_brownianos.relatorios import imprimir_parametros_experimento


def main():
    # Ordem das coordenadas: tau*, a*, V0*, sigma*.
    limites = np.array([
        [0.01, 2.5],
        [0.7, 0.95],
        [2.4, 3],
        [0.01, 0.07],
    ])
    inicial = np.array([0.1,0.94,2.81248725,  0.02009179 ])
    L, g = 2.0, 1.0
    dt_estrela, tempo_total_estrela = 0.02, 25.0
    n_particulas, sementes = 1000, (17, 29)
    fracao_transiente = 0.5
    n_bootstrap, progresso_a_cada = 2000, 10
    imprimir_parametros_experimento("Otimização estocástica de Langevin", {
        "limites (tau*, a*, V0*, sigma*)": limites,
        "configuração inicial": inicial,
        "L": L, "g": g,
        "configuração física inicial (tau, a, V0, sigma)": (
            inicial[0] * L**2 / g**2, inicial[1] * L,
            inicial[2] * g**2, inicial[3] * L,
        ),
        "dt relativo a tau*": dt_estrela,
        "dt físico inicial": dt_estrela * inicial[0] * L**2 / g**2,
        "tempo total adimensional": tempo_total_estrela,
        "tempo total físico": tempo_total_estrela * L**2 / g**2,
        "partículas por semente": n_particulas,
        "modos de Fourier": 15,
        "sementes da simulação": sementes,
        "iterações máximas": 20,
        "tentativas sem melhora": 12,
        "aceitações inconclusivas máximas": 3,
        "reamostragens bootstrap": n_bootstrap,
        "passos por atualização de progresso": progresso_a_cada,
        "fração transiente": fracao_transiente,
        "semente da busca": None,
    })
    resultado = otimizar_motor(
        limites=limites,
        inicial=inicial,
        L=L,
        g=g,
        dt_estrela=dt_estrela,
        tempo_total_estrela=tempo_total_estrela,
        n_particulas=n_particulas,
        sementes=sementes,
        max_iteracoes=20,
        max_sem_melhora=12,
        max_aceitacoes_inconclusivas=3,
        n_bootstrap=n_bootstrap,
        progresso_a_cada=progresso_a_cada,
        fracao_transiente=fracao_transiente,
    )
    print("Melhor configuração (tau*, a*, V0*, sigma*):")
    print(resultado["melhor_configuracao"])
    print(f"v_B* = {resultado['velocidade_media']:.6g} "
          f"± {resultado['incerteza']:.3g} (erro bootstrap da média)")
    print("IC bootstrap 95% da média = "
          f"[{resultado['intervalo_bootstrap'][0]:.6g}, "
          f"{resultado['intervalo_bootstrap'][1]:.6g}]")
    print(f"desvio entre partículas = {resultado['desvio_particulas']:.3g}")
    print(f"configurações aceitas = {len(resultado['historico']) - 1}")

    tau_star, a_star, V0_star, sigma_star = resultado["melhor_configuracao"]
    tau = tau_star * L**2 / g**2
    resultado_variancia = velocidade_para_tau_lote(
        tau,
        L=L,
        a=a_star * L,
        V0=V0_star * g**2,
        sigma=sigma_star * L,
        g=g,
        dt=dt_estrela * tau,
        tempo_total=tempo_total_estrela * L**2 / g**2,
        n_particulas=n_particulas,
        sementes=sementes,
        n_modos=15,
        fracao_transiente=fracao_transiente,
        progresso_a_cada=progresso_a_cada,
        retornar_variancia=True,
    )
    _, tempos_variancia, variancia = resultado_variancia
    inicio_ajuste = int(fracao_transiente * len(tempos_variancia))
    inclinacao_variancia, intercepto_variancia = ajustar_reta(
        tempos_variancia[inicio_ajuste:], variancia[inicio_ajuste:]
    )
    imprimir_parametros_experimento("Diagnóstico da variância da melhor configuração", {
        "melhor configuração (tau*, a*, V0*, sigma*)":
            resultado["melhor_configuracao"],
        "parâmetros físicos (tau, a, V0, sigma)":
            (tau, a_star * L, V0_star * g**2, sigma_star * L),
        "L": L, "g": g,
        "dt* relativo a tau*": dt_estrela,
        "dt físico": dt_estrela * tau,
        "tempo total*": tempo_total_estrela,
        "tempo total físico": tempo_total_estrela * L**2 / g**2,
        "partículas totais": n_particulas * len(sementes),
        "modos de Fourier": 15,
        "sementes": sementes,
        "passos": len(tempos_variancia),
        "fração transiente do ajuste": fracao_transiente,
        "janela do ajuste (t* inicial)": tempos_variancia[inicio_ajuste],
        "inclinação do ajuste linear de variância": inclinacao_variancia,
        "intercepto do ajuste": intercepto_variancia,
    })

    fig_variancia, ax_variancia = plt.subplots(figsize=(8, 4.5))
    ax_variancia.plot(tempos_variancia, variancia, label="variância das trajetórias")
    ax_variancia.plot(
        tempos_variancia, tempos_variancia, color="tab:purple", ls="--", lw=1.5,
        label=r"difusão livre: $\mathrm{Var}(x^*)=t^*$ ($g^*=1$; $g^2t$)",
    )
    ax_variancia.axvspan(
        tempos_variancia[inicio_ajuste], tempos_variancia[-1],
        color="tab:orange", alpha=0.18, label="janela do ajuste tardio",
    )
    ax_variancia.plot(
        tempos_variancia[inicio_ajuste:],
        inclinacao_variancia * tempos_variancia[inicio_ajuste:] + intercepto_variancia,
        "--", label=rf"ajuste linear: $m={inclinacao_variancia:.4g}$",
    )
    ax_variancia.set(
        xlabel=r"tempo adimensional $t^*$",
        ylabel=r"variância adimensional $\mathrm{Var}(x^*)$",
        title="Variância das trajetórias na melhor configuração",
    )
    ax_variancia.grid(alpha=0.3)
    ax_variancia.legend()
    fig_variancia.tight_layout()
    pasta_figuras = Path(__file__).resolve().parents[1] / "resultados" / "figuras"
    pasta_figuras.mkdir(parents=True, exist_ok=True)
    caminho_figura = pasta_figuras / "variancia_trajetorias_otimizacao.png"
    fig_variancia.savefig(caminho_figura, dpi=180)
    print(f"Figura da variância salva em: {caminho_figura}")
    plt.show()

    velocidades = [item["velocidade_media"] for item in resultado["historico"]]
    iteracoes = np.arange(len(velocidades))
    plt.figure(figsize=(8, 4.5))
    plt.plot(iteracoes, velocidades, "o-")
    plt.xlabel("interação aceita")
    plt.ylabel(r"$v_B^*$")
    plt.title("Velocidade de drift ao longo da otimização")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
