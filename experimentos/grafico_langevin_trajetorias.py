"""Gera trajetórias, posição média e variância para a simulação de Langevin."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from motores_brownianos.analise import ajustar_reta
from motores_brownianos.rampa import experimento_rampa_inclinada
from motores_brownianos.relatorios import imprimir_parametros_experimento


def main(
    *,
    parametros=(0.1, 0.9479104, 2.81248725, 0.02009179),
    alpha_rampa_star=0.0,
    fracao_transiente=0.5,
    n_particulas=100,
    n_bootstrap=500,
    L=2.0,
    g=1.0,
    dt_star=0.005,
    tempo_total_star=100.0,
    n_modos=15,
    semente=None,
    nome_arquivo="figura_langevin_trajetorias.png",
    mostrar=True,
):
    # Parâmetros adimensionais usados no experimento da rampa inclinada.
    tau_star, a_star, V0_star, sigma_star = parametros
    tau = tau_star * L**2 / g**2
    imprimir_parametros_experimento("Langevin: trajetórias e variância", {
        "parâmetros adimensionais (tau*, a*, V0*, sigma*)": parametros,
        "parâmetros físicos (tau, a, V0, sigma)": (
            tau_star * L**2 / g**2, a_star * L,
            V0_star * g**2, sigma_star * L,
        ),
        "L": L, "g": g, "alpha_rampa*": alpha_rampa_star,
        "força de carga física": alpha_rampa_star * g**2 / L,
        "dt*": dt_star, "dt físico": dt_star * tau,
        "tempo total*": tempo_total_star,
        "tempo total físico": tempo_total_star * L**2 / g**2,
        "número de passos": round(tempo_total_star / dt_star),
        "partículas/trajetórias": n_particulas,
        "reamostragens bootstrap": n_bootstrap,
        "modos de Fourier": n_modos,
        "fração transiente": fracao_transiente, "semente": semente,
    })

    velocidade, tempos, media, variancia, amostras = experimento_rampa_inclinada(
        *parametros,
        L=L,
        g=g,
        alpha_rampa_star=alpha_rampa_star,
        dt_star=dt_star,
        tempo_total_star=tempo_total_star,
        n_particulas=n_particulas,
        n_modos=n_modos,
        semente=semente,
        fracao_transiente=fracao_transiente,
        retornar_amostras=True,
    )

    inicio = int(fracao_transiente * len(tempos))
    fim_ajuste = len(tempos) - 1
    inclinacao, intercepto = ajustar_reta(tempos[inicio:], media[inicio:])
    ajuste = inclinacao * tempos[inicio:] + intercepto

    # Reamostra partículas inteiras, mantendo juntas suas posições ao longo
    # do tempo, e calcula o IC percentil de 95% da posição média em cada t.
    rng_bootstrap = np.random.default_rng(None if semente is None else semente + 1)
    pesos_bootstrap = rng_bootstrap.multinomial(
        n_particulas,
        np.full(n_particulas, 1.0 / n_particulas),
        size=n_bootstrap,
    )
    medias_bootstrap = amostras @ pesos_bootstrap.T / n_particulas
    limite_inferior, limite_superior = np.quantile(
        medias_bootstrap, [0.025, 0.975], axis=1
    )

    fig, (ax_media, ax_variancia) = plt.subplots(
        2, 1, figsize=(9, 8), sharex=True, constrained_layout=True
    )

    ax_media.axvspan(
        tempos[inicio], tempos[fim_ajuste], color="tab:red", alpha=0.07,
        label="janela do ajuste tardio",
    )
    for i in range(amostras.shape[1]):
        ax_media.plot(tempos, amostras[:, i], color="tab:blue", alpha=0.025, lw=0.5)
    ax_media.fill_between(
        tempos, limite_inferior, limite_superior,
        color="tab:orange", alpha=0.28,
        label="IC bootstrap 95% da média", zorder=2,
    )
    ax_media.plot(tempos, media, color="black", lw=1.8, label="posição média")
    ax_media.plot(
        tempos[inicio:], ajuste, color="tab:red", ls="--", lw=1.6,
        label=rf"ajuste linear: $v^*={velocidade:.4g}$",
    )
    ax_media.set_ylabel(r"posição adimensional $x^*$")
    ax_media.set_title("Trajetórias de Langevin e posição média")
    ax_media.grid(alpha=0.25)
    ax_media.legend(loc="best")

    ax_variancia.plot(tempos, variancia, color="tab:green", lw=1.4)
    ax_variancia.plot(
        tempos, tempos, color="tab:purple", ls="--", lw=1.5,
        label=r"força constante: variância $=t$ ($g=1$)",
    )
    ax_variancia.axvspan(
        tempos[inicio], tempos[fim_ajuste], color="tab:red", alpha=0.07
    )
    ax_variancia.set_xlabel(r"tempo adimensional $t^*$")
    ax_variancia.set_ylabel(r"variância de $x^*$")
    ax_variancia.set_title("Variância do conjunto de trajetórias")
    ax_variancia.grid(alpha=0.25)
    ax_variancia.legend(loc="best")

    pasta_figuras = Path(__file__).resolve().parents[1] / "resultados" / "figuras"
    pasta_figuras.mkdir(parents=True, exist_ok=True)
    caminho_figura = pasta_figuras / nome_arquivo
    fig.savefig(caminho_figura, dpi=180)
    print(f"Figura salva em: {caminho_figura}")
    print(f"Janela do ajuste: t* de {tempos[inicio]:.6g} a {tempos[fim_ajuste]:.6g}")
    print(f"Velocidade média ajustada: v* = {velocidade:.6g}")
    if mostrar:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
