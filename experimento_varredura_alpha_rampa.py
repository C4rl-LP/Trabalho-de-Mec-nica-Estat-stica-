"""Varre a carga adimensional e plota a velocidade de deriva ``v*``."""

import matplotlib.pyplot as plt
import numpy as np

from experimento_rampa_inclinada import experimento_rampa_inclinada


def varrer_alpha(
    alphas_star,
    tau_star,
    a_star,
    V0_star,
    sigma_star,
    *,
    dt_star=0.005,
    tempo_total_star=50.0,
    n_particulas=1000,
    semente=12345,
):
    """Retorna os valores de ``v*`` para cada ``alpha*`` informado.

    A mesma semente é usada em todos os pontos, o que permite comparar os
    efeitos de ``alpha*`` com a mesma sequência de ruído.
    """
    alphas_star = np.asarray(alphas_star, dtype=float)
    if alphas_star.ndim != 1 or alphas_star.size == 0:
        raise ValueError("alphas_star deve ser um vetor não vazio")
    if not np.all(np.isfinite(alphas_star)):
        raise ValueError("todos os valores de alpha* devem ser finitos")

    velocidades_star = np.empty_like(alphas_star)
    for i, alpha_star in enumerate(alphas_star):
        velocidades_star[i] = experimento_rampa_inclinada(
            tau_star,
            a_star,
            V0_star,
            sigma_star,
            alpha_rampa_star=float(alpha_star),
            dt_star=dt_star,
            tempo_total_star=tempo_total_star,
            n_particulas=n_particulas,
            semente=semente,
        )
        print(
            f"{i + 1:>3}/{len(alphas_star)}: "
            f"alpha*={alpha_star:.6g}, v*={velocidades_star[i]:.6g}"
        )
    return velocidades_star


def main():
    # Melhor configuração encontrada: (tau*, a*, V0*, sigma*).
    tau_star, a_star, V0_star, sigma_star = (
        0.1,
        0.9479104,
        2.81248725,
        0.02009179,
    )
    alphas_star = np.linspace(0, 2.0, 21)

    velocidades_star = varrer_alpha(
        alphas_star,
        tau_star,
        a_star,
        V0_star,
        sigma_star,
    )

    inclinacao, intercepto = np.polyfit(alphas_star, velocidades_star, deg=1)
    ajuste_linear = inclinacao * alphas_star + intercepto
    print("Ajuste linear v* = m alpha* + b:")
    print(f"m = {inclinacao:.8g}")
    print(f"b = {intercepto:.8g}")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(alphas_star, velocidades_star, "o-", markersize=4)
    ax.plot(
        alphas_star,
        ajuste_linear,
        "--",
        label=rf"ajuste: $v^*={inclinacao:.3g}\alpha^* {intercepto:+.3g}$",
    )
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.axvline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.set(
        xlabel=r"carga adimensional $\alpha^*$",
        ylabel=r"velocidade adimensional $v^*$",
        title=(
            r"Curva de força-velocidade "
            rf"($\tau^*={tau_star:.3g}$, $a^*={a_star:.3g}$, "
            rf"$V_0^*={V0_star:.3g}$, $\sigma^*={sigma_star:.3g}$)"
        ),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
