"""Compara Langevin e Fokker--Planck com os parâmetros da otimização."""

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from motores_brownianos.analise import ajustar_reta
from motores_brownianos.fokker_planck import FokkerPlanck1D
from motores_brownianos.potencial_e_forca import (
    SerraFourierAtenuada,
    alpha_gaussiana,
    funcao_resposta,
)
from motores_brownianos.solver import langevin
from motores_brownianos.relatorios import imprimir_parametros_experimento


def main(
    *,
    tau_star=0.04828,
    a_star=0.93,
    V0_star=2.90,
    sigma_star=0.0109179,
    dt_relativo=0.002,
    tempo_total_star=10.0,
    L=2.0,
    g=1.0,
    n_particulas=10000,
    n_modos=15,
    semente=None,
    largura_inicial_star=0.05,
    coeficiente_angular_potencial=0.0,
    x_min_fp_star=-50.0,
    x_max_fp_star=100.0,
    dx_fp_star=0.00125,
    n_bootstrap=200,
    prefixo_arquivo=None,
    mostrar=True,
):
    # Passo a passo:
    # 1. Definir os parâmetros adimensionais da otimização e convertê-los
    #    para os parâmetros físicos exigidos pelos módulos motores_brownianos.
    # 2. Criar a mesma distribuição gaussiana inicial para as partículas e
    #    para a densidade de Fokker–Planck.
    # 3. Evoluir as partículas com Langevin e a densidade com Fokker–Planck.
    # 4. Converter os resultados de volta para unidades adimensionais.
    # 5. Mostrar média, variância e distribuições em três instantes.

    escala_x = L
    escala_t = L**2 / g**2
    tau = tau_star * escala_t
    a = a_star * L
    V0 = V0_star * g**2
    sigma = sigma_star * L
    dt = dt_relativo * tau
    tempo_total = tempo_total_star * escala_t
    largura_inicial = largura_inicial_star * escala_x
    faces_star = np.arange(
        x_min_fp_star, x_max_fp_star + dx_fp_star, dx_fp_star
    )
    n_celulas_fp = len(faces_star) - 1
    dominio_fp_star = (float(faces_star[0]), float(faces_star[-1]))
    faces = faces_star * escala_x
    dx = dx_fp_star * escala_x

    n_passos = int(round(tempo_total / dt))
    passos = np.array([0, n_passos // 2 - 1, n_passos - 1])
    tempos_salvos = (passos + 1) * dt / escala_t
    passos_bootstrap = np.unique(np.linspace(0, n_passos - 1, 101, dtype=int))
    passos_salvos = np.unique(np.concatenate((passos, passos_bootstrap)))
    n_bootstrap = 200
    imprimir_parametros_experimento("Comparação Langevin–Fokker–Planck", {
        "parâmetros adimensionais (tau*, a*, V0*, sigma*)":
            (tau_star, a_star, V0_star, sigma_star),
        "parâmetros físicos (L, g, tau, a, V0, sigma)":
            (L, g, tau, a, V0, sigma),
        "coeficiente angular físico somado ao potencial": coeficiente_angular_potencial,
        "força constante física correspondente": -coeficiente_angular_potencial,
        "coeficiente angular adimensional equivalente":
            coeficiente_angular_potencial * L / g**2,
        "força constante adimensional correspondente":
            -coeficiente_angular_potencial * L / g**2,
        "dt relativo a tau": dt_relativo,
        "dt físico": dt,
        "tempo total adimensional": tempo_total_star,
        "tempo total físico": tempo_total,
        "número de passos": n_passos,
        "partículas": n_particulas,
        "largura inicial adimensional": largura_inicial_star,
        "modos de Fourier": n_modos,
        "semente": semente,
        "reamostragens bootstrap": n_bootstrap,
        "partículas amostradas por instante bootstrap": n_particulas,
        "passos salvos para histogramas": passos.tolist(),
        "domínio Fokker–Planck adimensional": dominio_fp_star,
        "dx Fokker–Planck adimensional": dx_fp_star,
        "domínio Fokker–Planck físico":
            (float(faces[0]), float(faces[-1])),
        "dx Fokker–Planck físico": dx,
        "células Fokker–Planck": n_celulas_fp,
    })
    rng = np.random.default_rng(semente)
    pontos_iniciais = rng.normal(0.0, largura_inicial, n_particulas)

    potencial = SerraFourierAtenuada(
        partial(alpha_gaussiana, sigma=sigma, L=L),
        a=a,
        L=L,
        V_0=V0,
    )
    x_grade = np.linspace(0.0, L, 4097)
    forca_grade = potencial.forca_fourier_calc(
        x_grade, parada="N_stop", N_stop=n_modos, atenuado=True,
        alpha_rampa=coeficiente_angular_potencial,
    )

    def derivada_potencial(x):
        return -np.interp(np.mod(x, L), x_grade, forca_grade)

    dinamica = langevin(
        dt=dt,
        tau_resposta=tau,
        g=g,
        N_pontos=n_particulas,
        vderivada=derivada_potencial,
        funcao_resposta=lambda passo: funcao_resposta(passo * dt, tau),
        rng=np.random.default_rng(semente),
    )
    tempos_l, medias_l, variancias_l, amostras = dinamica.resolver_ate_n_estatisticas(
        N=n_passos,
        x0=pontos_iniciais,
        passos_salvos=passos_salvos,
        progresso_a_cada=100,
    )
    tempos_l /= escala_t
    medias_l /= escala_x
    variancias_l /= escala_x**2

    # Bootstrap percentil da média: reamostra partículas em tempos espaçados.
    amostras_bootstrap = amostras[np.searchsorted(passos_salvos, passos_bootstrap)]
    rng_bootstrap = np.random.default_rng(None if semente is None else semente + 1)
    medias_bootstrap = np.empty((len(passos_bootstrap), n_bootstrap))
    for i, amostra in enumerate(amostras_bootstrap):
        indices = rng_bootstrap.integers(
            0, n_particulas, size=(n_bootstrap, n_particulas)
        )
        medias_bootstrap[i] = np.mean(amostra[indices] / escala_x, axis=1)
    limite_inferior, limite_superior = np.quantile(
        medias_bootstrap, [0.025, 0.975], axis=1
    )
    tempos_bootstrap = (passos_bootstrap + 1) * dt / escala_t

    # Domínio extenso para que o fluxo nulo não afete a distribuição observada.
    x_fp_star = 0.5 * (faces_star[:-1] + faces_star[1:])
    x_fp = x_fp_star * escala_x

    def forca_total(x, t):
        return funcao_resposta(t, tau) * potencial.forca_fourier_calc(
            x, parada="N_stop", N_stop=n_modos, atenuado=True,
            alpha_rampa=coeficiente_angular_potencial,
        )

    fp = FokkerPlanck1D(g=g, F=forca_total)
    densidade_inicial = np.exp(-0.5 * (x_fp / largura_inicial) ** 2)
    densidade_inicial /= np.sum(densidade_inicial) * dx
    distribuicoes_fp, medias_fp, variancias_fp = fp.evolucao(
        dt=dt,
        p0=densidade_inicial,
        N_max=n_passos + 1,
        espaco=x_fp,
        salvar_distribuicao=True,
        tau_resposta=tau,
        indices_distribuicao=passos + 1,
        progresso_a_cada=100,
    )

    tempos_fp = np.arange(1, n_passos + 1) * dt / escala_t
    medias_fp /= escala_x
    variancias_fp /= escala_x**2
    distribuicoes_fp *= escala_x

    # Velocidade de drift: inclinação da média na metade final da simulação.
    inicio_ajuste_l = len(tempos_l) // 2
    velocidade_l, intercepto_l = ajustar_reta(
        tempos_l[inicio_ajuste_l:], medias_l[inicio_ajuste_l:]
    )
    medias_fp_com_tempo = medias_fp[1:]
    inicio_ajuste_fp = len(tempos_fp) // 2
    velocidade_fp, intercepto_fp = ajustar_reta(
        tempos_fp[inicio_ajuste_fp:], medias_fp_com_tempo[inicio_ajuste_fp:]
    )

    pasta_figuras = Path(__file__).resolve().parents[1] / "resultados" / "figuras"
    if prefixo_arquivo is not None:
        pasta_figuras.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tempos_l, medias_l, label="Langevin: média")
    ax.fill_between(
        tempos_bootstrap,
        limite_inferior,
        limite_superior,
        alpha=0.22,
        label="IC bootstrap 95% da média",
    )
    ax.plot(tempos_fp, medias_fp_com_tempo, label="Fokker–Planck: média")
    ax.plot(
        tempos_l[inicio_ajuste_l:],
        velocidade_l * tempos_l[inicio_ajuste_l:] + intercepto_l,
        "--",
        label=rf"drift Langevin: $v^*={velocidade_l:.4g}$",
    )
    ax.plot(
        tempos_fp[inicio_ajuste_fp:],
        velocidade_fp * tempos_fp[inicio_ajuste_fp:] + intercepto_fp,
        ":",
        label=rf"drift Fokker–Planck: $v^*={velocidade_fp:.4g}$",
    )
    ax.set(xlabel=r"tempo adimensional $t^*$", ylabel=r"média $\langle x^*\rangle$",
           title="Comparação das médias")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if prefixo_arquivo is not None:
        caminho = pasta_figuras / f"{prefixo_arquivo}_media.png"
        fig.savefig(caminho, dpi=180)
        print(f"Figura salva em: {caminho}")
    if mostrar:
        plt.show()
    else:
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tempos_l, variancias_l, label="Langevin")
    ax.plot(tempos_fp, variancias_fp[1:], "--", label="Fokker–Planck")
    ax.set(xlabel=r"tempo adimensional $t^*$", ylabel=r"variância $\mathrm{Var}(x^*)$",
           title="Comparação das variâncias")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if prefixo_arquivo is not None:
        caminho = pasta_figuras / f"{prefixo_arquivo}_variancia.png"
        fig.savefig(caminho, dpi=180)
        print(f"Figura salva em: {caminho}")
    if mostrar:
        plt.show()
    else:
        plt.close(fig)

    amostras_distribuicao = amostras[np.searchsorted(passos_salvos, passos)]
    for indice, (amostra, tempo, densidade_fp) in enumerate(
        zip(amostras_distribuicao, tempos_salvos, distribuicoes_fp), start=1
    ):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        amostra_star = amostra / escala_x
        ax.hist(amostra_star, bins=10000, range=(x_fp_star[0], x_fp_star[-1]), density=True,
                alpha=0.45, label="Langevin (histograma)")
        ax.plot(x_fp_star, densidade_fp, label="Fokker–Planck")
        ax.set(title=rf"Distribuição em $t^*={tempo:g}$", xlabel=r"posição $x^*$",
               ylabel=r"densidade $\rho(x^*)$")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
        fig.tight_layout()
        if prefixo_arquivo is not None:
            caminho = pasta_figuras / f"{prefixo_arquivo}_dist_{indice}.png"
            fig.savefig(caminho, dpi=180)
            print(f"Figura salva em: {caminho}")
        if mostrar:
            plt.show()
        else:
            plt.close(fig)


if __name__ == "__main__":
    main()
