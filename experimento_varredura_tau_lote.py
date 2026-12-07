"""Protótipo isolado: simula várias sementes em arrays vetorizados."""

from functools import partial

import numpy as np

from utils_coisa.potencial_e_forca import (
    Fourie_atenuacao_da_serra,
    alpha_gaussiana,
)


def velocidade_para_tau_lote(
    tau, *, L, a, V0, sigma, g, dt, tempo_total, n_particulas,
    sementes, n_modos=15, fracao_transiente=0.5,
):
    """Retorna uma velocidade por semente, evoluindo réplicas em lote.

    Mantém um gerador independente para cada semente e gera ruído passo a
    passo, evitando armazenar ``(passos, sementes, partículas)`` em memória.
    """
    sementes = tuple(sementes)
    if not sementes:
        raise ValueError("informe ao menos uma semente")
    if tau <= 0 or dt <= 0 or tempo_total <= 0 or n_particulas <= 0:
        raise ValueError("tau, dt, tempo_total e n_particulas devem ser positivos")

    serra = Fourie_atenuacao_da_serra(
        partial(alpha_gaussiana, sigma=sigma, L=L), a=a, L=L, V_0=V0
    )
    harmonicos, coef_sin, coef_cos = serra.preparar_forca(
        parada="N_stop", N_stop=n_modos, atenuado=True
    )
    grade_x = np.linspace(0.0, L, 4097)
    grade_F = serra.forca_funcao(grade_x, harmonicos, coef_sin, coef_cos)
    rngs = [np.random.default_rng(seed) for seed in sementes]
    n_passos = int(round(tempo_total / dt))
    if n_passos < 2:
        raise ValueError("a simulação precisa ter ao menos dois passos")

    # Eixo 0 = semente; eixo 1 = partículas dentro daquela repetição.
    x = np.zeros((len(sementes), n_particulas), dtype=float)
    medias = np.empty((n_passos, len(sementes)), dtype=float)
    tempos = (np.arange(n_passos) + 1) * dt
    sqrt_dt = np.sqrt(dt)
    for i in range(n_passos):
        resposta = float(np.mod(i * dt, 2 * tau) >= tau)
        F = np.interp(np.mod(x, L), grade_x, grade_F)
        ruido = np.stack([rng.normal(size=n_particulas) for rng in rngs])
        x += resposta * F * dt + g * sqrt_dt * ruido
        medias[i] = np.mean(x, axis=1)

    inicio = int(fracao_transiente * n_passos)
    if inicio >= n_passos - 1:
        raise ValueError("fração transiente deixa poucos pontos para o ajuste")
    t = tempos[inicio:]
    y = medias[inicio:]
    # Inclinação da regressão linear por semente, com operações vetorizadas.
    tc = t - np.mean(t)
    yc = y - np.mean(y, axis=0, keepdims=True)
    incl_s = np.sum(tc[:, None] * yc, axis=0) / np.sum(tc**2)
    return (L / g**2) * incl_s
