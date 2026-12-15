"""Simulação de Fokker--Planck do motor em domínio finito extenso."""

from functools import partial
import warnings

import numpy as np

from .fokker_planck import FokkerPlanck1D
from .parametros import converter_parametros_adimensionais
from .potencial_e_forca import SerraFourierAtenuada, alpha_gaussiana


def simular_fokker_planck(
    *,
    tau_star=0.1,
    a_star=0.9479104,
    V0_star=2.81248725,
    sigma_star=0.02009179,
    alpha_rampa_star=0.0,
    L=2.0,
    g=1.0,
    x0_star=0.0,
    largura_inicial_star=0.05,
    x_min_star=-14.0,
    x_max_star=30.0,
    dx_star=0.01,
    passos_por_meia_fase=40,
    n_ciclos=20,
    n_modos=120,
    guardar_a_cada_meias_fases=2,
    avisar_bordas=True,
):
    """Resolve Fokker--Planck e devolve malha, tempos e densidades adimensionais."""
    positivos = (tau_star, a_star, V0_star, sigma_star, L, g, largura_inicial_star, dx_star)
    if not all(np.isfinite(v) and v > 0 for v in positivos):
        raise ValueError("parâmetros físicos e passos devem ser positivos e finitos")
    if not 0 < a_star < 1:
        raise ValueError("a_star deve estar entre zero e um")
    if not x_min_star < x0_star < x_max_star:
        raise ValueError("x0_star deve estar dentro do domínio")
    if not np.isfinite(alpha_rampa_star):
        raise ValueError("alpha_rampa_star deve ser finito")
    if passos_por_meia_fase < 1 or n_ciclos < 1 or n_modos < 1:
        raise ValueError("passos_por_meia_fase, n_ciclos e n_modos devem ser positivos")
    if guardar_a_cada_meias_fases < 1:
        raise ValueError("guardar_a_cada_meias_fases deve ser positivo")

    fisicos = converter_parametros_adimensionais(
        tau_star, a_star, V0_star, sigma_star, L=L, g=g
    )
    tau = fisicos["tau"]
    alpha_rampa = alpha_rampa_star * g**2 / L
    x0 = x0_star * L
    largura_inicial = largura_inicial_star * L

    n_celulas = int(np.ceil((x_max_star - x_min_star) / dx_star))
    aresta_direita = x_min_star + n_celulas * dx_star
    faces_star = x_min_star + np.arange(n_celulas + 1) * dx_star
    faces = faces_star * L
    x = 0.5 * (faces[:-1] + faces[1:])
    dx = dx_star * L

    potencial = SerraFourierAtenuada(
        partial(alpha_gaussiana, sigma=fisicos["sigma"], L=L),
        a=fisicos["a"],
        L=L,
        V_0=fisicos["V0"],
    )

    def forca_total(posicoes, tempo):
        fase_ligada = float(np.mod(tempo, 2 * tau) >= tau)
        return fase_ligada * potencial.forca_fourier_calc(
            posicoes,
            parada="N_stop",
            N_stop=n_modos,
            atenuado=True,
            alpha_rampa=alpha_rampa,
        )

    fp = FokkerPlanck1D(g=g, F=forca_total)
    dt = tau / passos_por_meia_fase
    avancadores = [
        fp.preparar_avancador(fp.F(faces, 0.5 * tau), dx, dt),
        fp.preparar_avancador(fp.F(faces, 1.5 * tau), dx, dt),
    ]

    densidade = np.exp(-0.5 * ((x - x0) / largura_inicial) ** 2)
    densidade /= np.sum(densidade) * dx
    tempos = [0.0]
    historico = [densidade.copy()]
    massa_total = [float(np.sum(densidade) * dx)]
    largura_borda = max(1, n_celulas // 50)
    massa_borda = [float((np.sum(densidade[:largura_borda]) +
                          np.sum(densidade[-largura_borda:])) * dx)]

    for meia_fase in range(2 * n_ciclos):
        avancar = avancadores[meia_fase % 2]
        for _ in range(passos_por_meia_fase):
            densidade = avancar(densidade)
        if (meia_fase + 1) % guardar_a_cada_meias_fases == 0:
            tempos.append((meia_fase + 1) * tau)
            historico.append(densidade.copy())
            massa_total.append(float(np.sum(densidade) * dx))
            massa_borda.append(float(
                (np.sum(densidade[:largura_borda]) +
                 np.sum(densidade[-largura_borda:])) * dx
            ))

    historico = np.asarray(historico)
    tempos = np.asarray(tempos)
    medias = np.sum(historico * x[None, :], axis=1) * dx
    massas = np.asarray(massa_total)
    massas_borda = np.asarray(massa_borda)
    if np.min(historico) < -1e-8:
        warnings.warn(
            f"densidade negativa detectada (mínimo {np.min(historico):.3e}); "
            "refine dx_star e/ou passos_por_meia_fase",
            RuntimeWarning,
        )
    if np.max(np.abs(massas - 1.0)) > 1e-8:
        warnings.warn("a massa total afastou-se de 1; confira a discretização", RuntimeWarning)
    if avisar_bordas and np.max(massas_borda) > 1e-6:
        warnings.warn(
            "há probabilidade relevante perto das bordas; aumente o domínio, "
            "especialmente x_max_star no sentido do drift",
            RuntimeWarning,
        )

    return {
        "x": x / L,
        "tempos": tempos * g**2 / L**2,
        "densidades": historico * L,
        "medias": medias / L,
        "massas": massas,
        "massas_borda": massas_borda,
        "dx": dx_star,
        "x_min": x_min_star,
        "x_max": aresta_direita,
    }
