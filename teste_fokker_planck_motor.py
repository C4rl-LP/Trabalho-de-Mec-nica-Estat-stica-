"""Teste de Fokker--Planck para o motor browniano em domínio extenso.

A densidade evolui na reta aproximada por um intervalo finito assimétrico:
há mais espaço à direita, no sentido esperado do drift. As bordas usam fluxo
nulo e ficam longe da região ocupada; o diagnóstico de massa junto às bordas
ajuda a verificar se essa aproximação continua adequada.

Executar da raiz do projeto: ``python teste_fokker_planck_motor.py``.
"""

from functools import partial
import warnings

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from utils_coisa.potencial_e_forca import (
    Fourie_atenuacao_da_serra,
    alpha_gaussiana,
)
from utils_coisa.fokker_planck import FokkerPlanck1D


def simular_fokker_planck(
    *,
    tau_star=0.1,
    a_star=0.9479104,
    V0_star=2.81248725,
    sigma_star=0.02009179,
    alpha_rampa_star=0.0,
    L_star=1.0,
    g_star=1.0,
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
    """Resolve a Fokker--Planck e devolve malha, tempos e densidades.

    Todas as grandezas com sufixo ``_star`` são adimensionais. O esquema
    espacial é de volumes finitos, conservativo; o avanço temporal é
    Crank--Nicolson, com o chaveamento tratado em passos separados.
    """
    positivos = (
        tau_star, a_star, V0_star, sigma_star, L_star, g_star,
        largura_inicial_star, dx_star,
    )
    if not all(np.isfinite(v) and v > 0 for v in positivos):
        raise ValueError("parâmetros físicos e passos devem ser positivos e finitos")
    if not x_min_star < x0_star < x_max_star:
        raise ValueError("x0_star deve estar dentro do domínio")
    if not 0 < a_star < L_star:
        raise ValueError("a_star deve estar entre zero e L_star")
    if not np.isfinite(alpha_rampa_star):
        raise ValueError("alpha_rampa_star deve ser finito")
    if passos_por_meia_fase < 1 or n_ciclos < 1 or n_modos < 1:
        raise ValueError("passos_por_meia_fase, n_ciclos e n_modos devem ser positivos")
    if guardar_a_cada_meias_fases < 1:
        raise ValueError("guardar_a_cada_meias_fases deve ser positivo")

    # Grade de volumes finitos: as coordenadas são centros de células.
    n_celulas = int(np.ceil((x_max_star - x_min_star) / dx_star))
    aresta_direita = x_min_star + n_celulas * dx_star
    faces = x_min_star + np.arange(n_celulas + 1) * dx_star
    x = 0.5 * (faces[:-1] + faces[1:])
    dx = dx_star

    potencial = Fourie_atenuacao_da_serra(
        partial(alpha_gaussiana, sigma=sigma_star, L=L_star),
        a=a_star,
        L=L_star,
        V_0=V0_star,
    )
    # O solver do projeto usa gamma*=1; D*=g*^2/2. A função F segue a mesma
    # convenção de força do notebook e incorpora o chaveamento temporal.
    def forca_total(x, t):
        fase_ligada = float(np.mod(t, 2 * tau_star) >= tau_star)
        return fase_ligada * potencial.forca_fourrier_calc(
            x,
            parada="N_stop",
            N_stop=n_modos,
            atenuado=True,
            alpha_rampa=alpha_rampa_star,
        )

    fp = FokkerPlanck1D(g=g_star, F=forca_total)
    dt = tau_star / passos_por_meia_fase
    # Cada meia fase tem força fixa; fatoramos as matrizes uma única vez.
    avancadores = [
        fp.preparar_avancador(fp.F(faces, 0.5 * tau_star), dx, dt),
        fp.preparar_avancador(fp.F(faces, 1.5 * tau_star), dx, dt),
    ]

    densidade = np.exp(-0.5 * ((x - x0_star) / largura_inicial_star) ** 2)
    densidade /= np.sum(densidade) * dx
    tempos = [0.0]
    historico = [densidade.copy()]
    massa_total = [float(np.sum(densidade) * dx)]
    massa_borda = [float((np.sum(densidade[:max(1, n_celulas // 50)]) +
                          np.sum(densidade[-max(1, n_celulas // 50):])) * dx)]

    for meia_fase in range(2 * n_ciclos):
        avancar = avancadores[meia_fase % 2]
        for _ in range(passos_por_meia_fase):
            densidade = avancar(densidade)
        tempo = (meia_fase + 1) * tau_star
        if (meia_fase + 1) % guardar_a_cada_meias_fases == 0:
            tempos.append(tempo)
            historico.append(densidade.copy())
            massa_total.append(float(np.sum(densidade) * dx))
            largura_borda = max(1, n_celulas // 50)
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
        "x": x,
        "tempos": tempos,
        "densidades": historico,
        "medias": medias,
        "massas": massas,
        "massas_borda": massas_borda,
        "dx": dx,
        "x_min": x_min_star,
        "x_max": aresta_direita,
    }


def main():
    resultado = simular_fokker_planck()
    x = resultado["x"]
    tempos = resultado["tempos"]
    densidades = resultado["densidades"]
    densidades_log = np.ma.masked_less_equal(densidades, 0.0)
    valores_positivos = densidades[densidades > 0.0]
    if valores_positivos.size == 0:
        raise ValueError("não há valores positivos de densidade para o mapa logarítmico")
    rho_max = float(np.max(valores_positivos))
    rho_min = max(float(np.min(valores_positivos)), rho_max * 1e-8)

    fig, (ax_densidade, ax_media) = plt.subplots(
        2, 1, figsize=(10, 8), constrained_layout=True
    )
    mapa = ax_densidade.pcolormesh(
        x,
        tempos,
        densidades_log,
        shading="auto",
        cmap="magma",
        norm=LogNorm(vmin=rho_min, vmax=rho_max),
    )
    fig.colorbar(mapa, ax=ax_densidade, label=r"densidade $\rho(x^*,t^*)$")
    ax_densidade.set(
        xlabel=r"posição adimensional $x^*$",
        ylabel=r"tempo adimensional $t^*$",
        title="Evolução da densidade de probabilidade (domínio estendido à direita)",
    )
    medias = resultado["medias"]
    inicio_ajuste = len(tempos) // 2
    if len(tempos) - inicio_ajuste < 2:
        raise ValueError("são necessários ao menos dois tempos na janela do ajuste")
    v_star, intercepto = np.polyfit(
        tempos[inicio_ajuste:], medias[inicio_ajuste:], deg=1
    )
    media_ajustada = v_star * tempos[inicio_ajuste:] + intercepto
    ax_media.plot(tempos, medias, "o-", markersize=3, label="média Fokker–Planck")
    ax_media.plot(
        tempos[inicio_ajuste:],
        media_ajustada,
        "--",
        label=rf"ajuste tardio: $v^*\approx {v_star:.4g}$",
    )
    ax_media.set(
        xlabel=r"tempo adimensional $t^*$",
        ylabel=r"média local $\langle x^*\rangle$",
        title="Deslocamento da distribuição",
    )
    ax_media.grid(alpha=0.25)
    ax_media.legend()
    plt.show()

    print(f"Domínio: [{resultado['x_min']:.4g}, {resultado['x_max']:.4g}] em x*")
    print(f"Passo espacial dx* = {resultado['dx']:.4g}")
    print(f"Massa final = {resultado['massas'][-1]:.12g}")
    print(f"Massa máxima nos 2% externos = {np.max(resultado['massas_borda']):.3e}")
    print(f"Mínimo de rho = {np.min(densidades):.3e}")
    print(f"Velocidade adimensional aproximada v* = {v_star:.8g}")
    print(
        "Nota: a média mostrada é a média dentro do domínio finito. "
        "Se a densidade alcançar a borda direita, aumente x_max_star e repita."
    )


if __name__ == "__main__":
    main()
