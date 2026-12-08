"""Motor browniano sob carga linear, inteiramente em variáveis adimensionais.

Os parâmetros do potencial são ``tau*``, ``a*``, ``V0*`` e ``sigma*``.
A função principal retorna a velocidade média ``v*``.
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np

from utils_coisa.potencial_e_forca import (
    Fourie_atenuacao_da_serra,
    alpha_gaussiana,
    funcao_resposta,
)
from utils_coisa.solver import langevin


def experimento_rampa_inclinada(
    tau_star,
    a_star,
    V0_star,
    sigma_star,
    *,
    alpha_rampa_star=0.0,
    dt_star=0.005,
    tempo_total_star=100.0,
    n_particulas=3000,
    semente=None,
    n_modos=120,
    fracao_transiente=0.5,
    retornar_trajetoria=False,
):
    """Simula com parâmetros adimensionais e retorna ``v*``.

    Usa ``L*=g*=1``, portanto ``tau=tau*``, ``a=a*``, ``V0=V0*`` e
    ``sigma=sigma*`` no solver. A inclinação ``alpha_rampa_star`` representa
    a força constante adimensional ``-alpha_rampa_star``.

    Com ``retornar_trajetoria=True``, retorna ``(v*, tempos*, media*, var*)``.
    """
    parametros = (tau_star, a_star, V0_star, sigma_star, dt_star, tempo_total_star)
    if not all(np.isfinite(p) and p > 0 for p in parametros):
        raise ValueError("tau*, a*, V0*, sigma*, dt* e tempo_total* devem ser positivos")
    if not np.isfinite(alpha_rampa_star):
        raise ValueError("alpha_rampa* deve ser finito")
    if n_particulas < 1 or n_modos < 1:
        raise ValueError("n_particulas e n_modos devem ser positivos")
    if not 0 <= fracao_transiente < 1:
        raise ValueError("fracao_transiente deve estar no intervalo [0, 1)")

    # No sistema adimensional, L*=1 e g*=1; a saída da regressão é v*.
    L_star = 1.0
    serra = Fourie_atenuacao_da_serra(
        partial(alpha_gaussiana, sigma=sigma_star, L=L_star),
        a=a_star,
        L=L_star,
        V_0=V0_star,
    )
    x_grade = np.linspace(0.0, L_star, 16385)
    F_grade = serra.forca_fourrier_calc(
        x_grade,
        parada="N_stop",
        N_stop=n_modos,
        atenuado=True,
        alpha_rampa=alpha_rampa_star,
    )

    def derivada_potencial(x):
        return -np.interp(np.mod(x, L_star), x_grade, F_grade)

    dinamica = langevin(
        dt=dt_star,
        tau_resposta=tau_star,
        g=1.0,
        N_pontos=n_particulas,
        vderivada=derivada_potencial,
        funcao_resposta=lambda passo: funcao_resposta(passo * dt_star, tau_star),
        rng=np.random.default_rng(semente),
    )
    n_passos = int(round(tempo_total_star / dt_star))
    tempos, media, variancia = dinamica.resolver_ate_n_estatisticas(
        N=n_passos, x0=0.0
    )
    inicio = int(fracao_transiente * len(tempos))
    if inicio >= len(tempos) - 1:
        raise ValueError("tempo_total* deve permitir pelo menos dois pontos no ajuste")
    velocidade_star = float(np.polyfit(tempos[inicio:], media[inicio:], deg=1)[0])
    if retornar_trajetoria:
        return velocidade_star, tempos, media, variancia
    return velocidade_star


def main():
    # Melhor configuração encontrada: (tau*, a*, V0*, sigma*).
    parametros = (0.1, 0.9479104, 2.81248725, 0.02009179)
    alpha_rampa_star = 2
    v_star, tempos, media, variancia = experimento_rampa_inclinada(
        *parametros,
        alpha_rampa_star=alpha_rampa_star,
        retornar_trajetoria=True,
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tempos, media, label=r"$\langle x^*(t^*)\rangle$")
    ax.fill_between(
        tempos,
        media - np.sqrt(variancia / 3000),
        media + np.sqrt(variancia / 3000),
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
    print(f"Parâmetros (tau*, a*, V0*, sigma*) = {parametros}")
    print(f"alpha_rampa* = {alpha_rampa_star:g}")
    print(f"velocidade média adimensional v* = {v_star:.6g}")


if __name__ == "__main__":
    main()
