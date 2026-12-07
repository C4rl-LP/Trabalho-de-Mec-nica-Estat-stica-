"""Experimento: motor browniano contra uma rampa linear (carga positiva).

Executar na raiz do projeto com ``python experimento_rampa_inclinada.py``.
O potencial assimétrico fica alternadamente desligado e ligado; durante a
fase ligada, soma-se a carga ``alpha_rampa*x`` ao potencial da serra.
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


def main():
    # Parâmetros escolhidos para operar na janela de retificação da serra.
    L, a, V0 = 2.0, 1.5, 1.0
    sigma, g = 0.2, 0.7
    alpha_rampa = 0.05  # força de carga: -alpha_rampa
    dt, tau, tempo_total = 0.005, 0.5, 100.0
    n_particulas = 3000
    n_passos = int(round(tempo_total / dt))

    serra = Fourie_atenuacao_da_serra(
        partial(alpha_gaussiana, sigma=sigma, L=L), a=a, L=L, V_0=V0
    )
    x_grade = np.linspace(0.0, L, 16385)
    F_grade = serra.forca_fourrier_calc(
        x_grade, parada="N_stop", N_stop=120, atenuado=True,
        alpha_rampa=alpha_rampa,
    )

    def forca(x):
        # Força periódica da serra somada à força constante da carga.
        return np.interp(np.mod(x, L), x_grade, F_grade)

    def derivada_potencial(x):
        return -forca(x)  # langevin recebe dV/dx, não F=-dV/dx

    resposta = lambda passo: funcao_resposta(passo * dt, tau)
    dinamica = langevin(
        dt=dt,
        tau_resposta=tau,
        g=g,
        N_pontos=n_particulas,
        vderivada=derivada_potencial,
        funcao_resposta=resposta,
        rng=np.random.default_rng(),
    )

    tempos, media, variancia = dinamica.resolver_ate_n_estatisticas(
        N=n_passos, x0=0.0
    )
    janela = tempos >= 0.5 * tempo_total
    velocidade_media = np.polyfit(tempos[janela], media[janela], deg=1)[0]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tempos, media, label=r"$\langle x(t)\rangle$ (Langevin)")
    ax.fill_between(
        tempos,
        media - np.sqrt(variancia / n_particulas),
        media + np.sqrt(variancia / n_particulas),
        alpha=0.2,
        label="erro padrão da média",
    )
    ax.set(xlabel="tempo", ylabel=r"$\langle x(t)\rangle$", title=(
        rf"Serra intermitente sob carga: $\alpha={alpha_rampa}$, "
        rf"inclinação ajustada $v={velocidade_media:.3g}$"
    ))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    plt.show()
    print(f"alpha_rampa = {alpha_rampa:g} (força constante = {-alpha_rampa:g})")
    print(f"velocidade média ajustada na segunda metade = {velocidade_media:.6g}")


if __name__ == "__main__":
    main()
