"""Motor browniano sob carga linear com interface adimensional.

Os parâmetros ``tau*``, ``a*``, ``V0*`` e ``sigma*`` são convertidos para a
simulação física, que usa ``L=2`` e ``g=1`` por padrão. Os resultados são
retornados em unidades adimensionais.
"""

import matplotlib.pyplot as plt
import numpy as np

from motores_brownianos.relatorios import imprimir_parametros_experimento
from motores_brownianos.rampa import experimento_rampa_inclinada


def main():
    # Melhor configuração encontrada: (tau*, a*, V0*, sigma*).
    parametros = (0.1, 0.9479104, 2.81248725, 0.02009179)
    alpha_rampa_star = 2
    L, g = 2.0, 1.0
    dt_star, tempo_total_star = 0.005, 100.0
    n_particulas, n_modos, fracao_transiente = 3000, 120, 0.5
    semente = None
    tau_star, a_star, V0_star, sigma_star = parametros
    imprimir_parametros_experimento("Langevin: rampa inclinada", {
        "parâmetros adimensionais (tau*, a*, V0*, sigma*)": parametros,
        "parâmetros físicos (tau, a, V0, sigma)": (
            tau_star * L**2 / g**2, a_star * L,
            V0_star * g**2, sigma_star * L,
        ),
        "força de carga física": alpha_rampa_star * g**2 / L,
        "L": L, "g": g,
        "alpha_rampa*": alpha_rampa_star,
        "dt*": dt_star,
        "dt físico": dt_star * L**2 / g**2,
        "tempo total*": tempo_total_star,
        "tempo total físico": tempo_total_star * L**2 / g**2,
        "número de passos": round(tempo_total_star / dt_star),
        "partículas": n_particulas, "modos de Fourier": n_modos,
        "fração transiente": fracao_transiente, "semente": semente,
    })
    v_star, tempos, media, variancia = experimento_rampa_inclinada(
        *parametros,
        L=L,
        g=g,
        alpha_rampa_star=alpha_rampa_star,
        dt_star=dt_star,
        tempo_total_star=tempo_total_star,
        n_particulas=n_particulas,
        semente=semente,
        n_modos=n_modos,
        fracao_transiente=fracao_transiente,
        retornar_trajetoria=True,
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tempos, media, label=r"$\langle x^*(t^*)\rangle$")
    ax.fill_between(
        tempos,
        media - np.sqrt(variancia / n_particulas),
        media + np.sqrt(variancia / n_particulas),
        alpha=0.2,
        label="erro padrão da média",
    )
    ax.set(
        xlabel=r"tempo adimensional $t^*$",
        ylabel=r"posição média adimensional $\langle x^*\rangle$",
        title=rf"Serra sob carga: $\alpha^*={alpha_rampa_star}$, $v^*={v_star:.3g}$",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()
    print(f"velocidade média adimensional v* = {v_star:.6g}")


if __name__ == "__main__":
    main()

