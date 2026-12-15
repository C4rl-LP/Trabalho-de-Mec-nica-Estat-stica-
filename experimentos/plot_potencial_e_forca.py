"""Plota a serra original e suavizada, junto com suas forças."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from motores_brownianos.potencial_e_forca import (
    SerraFourierAtenuada,
    alpha_gaussiana,
)
from motores_brownianos.relatorios import imprimir_parametros_experimento


def main(
    *,
    L=2.0,
    g=1.0,
    a_star=0.93,
    V0_star=2.90,
    sigma_star=0.0109179,
    n_modos=15,
    n_pontos=2001,
    nome_arquivo="potencial_e_forca_serra.png",
    mostrar=True,
):
    # Parâmetros adimensionais da configuração de referência do motor.

    # Converte para as grandezas físicas utilizadas pela classe do potencial.
    a = a_star * L
    b = L - a
    V0 = V0_star * g**2
    sigma = sigma_star * L
    x = np.linspace(0.0, L, n_pontos)

    serra = SerraFourierAtenuada(
        partial(alpha_gaussiana, sigma=sigma, L=L),
        a=a,
        L=L,
        V_0=V0,
    )
    potencial_original = serra.V_original(x)
    forca_original = serra.forca_original(x)
    potencial_suavizado = serra.V_fourier_calc(
        x, parada="N_stop", N_stop=n_modos, atenuado=True
    )
    forca_suavizada = serra.forca_fourier_calc(
        x, parada="N_stop", N_stop=n_modos, atenuado=True
    )

    imprimir_parametros_experimento("Potencial e força da serra", {
        "L": L,
        "g": g,
        "parâmetros adimensionais (a*, V0*, sigma*)":
            (a_star, V0_star, sigma_star),
        "parâmetros físicos (a, b, V0, sigma)": (a, b, V0, sigma),
        "truncamento da série de Fourier": n_modos,
        "pontos no gráfico": n_pontos,
        "intervalo de posição": (0.0, L),
    })

    fig, (ax_potencial, ax_forca) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, constrained_layout=True
    )
    ax_potencial.plot(x, potencial_original, label="potencial não suavizado")
    ax_potencial.plot(
        x, potencial_suavizado, "--", lw=1.8,
        label=f"potencial suavizado ({n_modos} modos)",
    )
    ax_potencial.set_ylabel("potencial V(x)")
    ax_potencial.set_title("Potencial periódico")
    ax_potencial.grid(alpha=0.25)
    ax_potencial.legend()

    ax_forca.plot(x, forca_original, label="força não suavizada")
    ax_forca.plot(
        x, forca_suavizada, "--", lw=1.8,
        label=f"força suavizada ({n_modos} modos)",
    )
    ax_forca.set_xlabel("posição x")
    ax_forca.set_ylabel("força F(x)")
    ax_forca.set_title("Força periódica")
    ax_forca.grid(alpha=0.25)
    ax_forca.legend()

    pasta_figuras = Path(__file__).resolve().parents[1] / "resultados" / "figuras"
    pasta_figuras.mkdir(parents=True, exist_ok=True)
    caminho_figura = pasta_figuras / nome_arquivo
    fig.savefig(caminho_figura, dpi=180)
    print(f"Figura salva em: {caminho_figura}")
    if mostrar:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
