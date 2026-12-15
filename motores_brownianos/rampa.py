"""Núcleo da simulação de Langevin com potencial periódico e rampa."""

from functools import partial

import numpy as np

from .analise import ajustar_velocidade
from .parametros import converter_parametros_adimensionais
from .potencial_e_forca import (
    SerraFourierAtenuada,
    alpha_gaussiana,
    funcao_resposta,
)
from .solver import langevin


def experimento_rampa_inclinada(
    tau_star,
    a_star,
    V0_star,
    sigma_star,
    *,
    L=2.0,
    g=1.0,
    alpha_rampa_star=0.0,
    dt_star=0.005,
    tempo_total_star=100.0,
    n_particulas=3000,
    semente=None,
    n_modos=120,
    fracao_transiente=0.5,
    retornar_trajetoria=False,
    retornar_amostras=False,
):
    """Simula com parâmetros adimensionais e retorna ``v*``.

    Com ``retornar_trajetoria=True``, retorna ``(v*, tempos*, media*, var*)``.
    Com ``retornar_amostras=True``, também retorna as posições de todas as
    partículas em cada instante, com shape ``(n_passos, n_particulas)``.
    """
    valores = (tau_star, a_star, V0_star, sigma_star, dt_star, tempo_total_star)
    if not all(np.isfinite(v) and v > 0 for v in (*valores, L, g)):
        raise ValueError("parâmetros, L e g devem ser positivos e finitos")
    if not 0 < a_star < 1:
        raise ValueError("a_star deve estar entre zero e um")
    if not np.isfinite(alpha_rampa_star):
        raise ValueError("alpha_rampa* deve ser finito")
    if n_particulas < 1 or n_modos < 1:
        raise ValueError("n_particulas e n_modos devem ser positivos")
    if not 0 <= fracao_transiente < 1:
        raise ValueError("fracao_transiente deve estar no intervalo [0, 1)")

    fisicos = converter_parametros_adimensionais(
        tau_star, a_star, V0_star, sigma_star, L=L, g=g
    )
    tau, a, V0, sigma = (
        fisicos["tau"], fisicos["a"], fisicos["V0"], fisicos["sigma"]
    )
    alpha_rampa = alpha_rampa_star * g**2 / L
    dt = dt_star * L**2 / g**2
    tempo_total = tempo_total_star * L**2 / g**2

    serra = SerraFourierAtenuada(
        partial(alpha_gaussiana, sigma=sigma, L=L), a=a, L=L, V_0=V0
    )
    grade_x = np.linspace(0.0, L, 16385)
    grade_forca = serra.forca_fourier_calc(
        grade_x,
        parada="N_stop",
        N_stop=n_modos,
        atenuado=True,
        alpha_rampa=alpha_rampa,
    )

    def derivada_potencial(x):
        return -np.interp(np.mod(x, L), grade_x, grade_forca)

    dinamica = langevin(
        dt=dt,
        tau_resposta=tau,
        g=g,
        N_pontos=n_particulas,
        vderivada=derivada_potencial,
        funcao_resposta=lambda passo: funcao_resposta(passo * dt, tau),
        rng=np.random.default_rng(semente),
    )
    n_passos = int(round(tempo_total / dt))
    if retornar_amostras:
        tempos, media, variancia, amostras = dinamica.resolver_ate_n_estatisticas(
            N=n_passos,
            x0=0.0,
            passos_salvos=np.arange(n_passos),
        )
    else:
        tempos, media, variancia = dinamica.resolver_ate_n_estatisticas(
            N=n_passos, x0=0.0
        )
    inicio = int(fracao_transiente * len(tempos))
    if inicio >= len(tempos) - 1:
        raise ValueError("tempo_total* deve permitir ao menos dois pontos no ajuste")
    tempos = tempos * g**2 / L**2
    media = media / L
    variancia = variancia / L**2
    if retornar_amostras:
        amostras = amostras / L
    velocidade_star, _ = ajustar_velocidade(tempos, media, fracao_transiente)
    if retornar_amostras:
        return velocidade_star, tempos, media, variancia, amostras
    if retornar_trajetoria:
        return velocidade_star, tempos, media, variancia
    return velocidade_star
