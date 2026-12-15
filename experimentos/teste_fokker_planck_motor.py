"""Teste de Fokker--Planck para o motor browniano em domínio extenso.

A densidade evolui na reta aproximada por um intervalo finito assimétrico:
há mais espaço à direita, no sentido esperado do drift. As bordas usam fluxo
nulo e ficam longe da região ocupada; o diagnóstico de massa junto às bordas
ajuda a verificar se essa aproximação continua adequada.

Executar da raiz do projeto: ``python -m experimentos.teste_fokker_planck_motor``.
"""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from motores_brownianos.analise import ajustar_reta
from motores_brownianos.relatorios import imprimir_parametros_experimento
from motores_brownianos.fokker_planck_motor import simular_fokker_planck


def main():
    configuracao = {
        "tau_star": 0.1,
        "a_star": 0.9479104,
        "V0_star": 2.81248725,
        "sigma_star": 0.02009179,
        "alpha_rampa_star": 0.0,
        "L": 2.0,
        "g": 1.0,
        "x0_star": 0.0,
        "largura_inicial_star": 0.05,
        "x_min_star": -14.0,
        "x_max_star": 30.0,
        "dx_star": 0.01,
        "passos_por_meia_fase": 40,
        "n_ciclos": 20,
        "n_modos": 120,
        "guardar_a_cada_meias_fases": 2,
        "avisar_bordas": True,
    }
    tau_phys = configuracao["tau_star"] * configuracao["L"]**2 / configuracao["g"]**2
    parametros_relatorio = {
        **configuracao,
        "parâmetros físicos (tau, a, V0, sigma)": (
            tau_phys,
            configuracao["a_star"] * configuracao["L"],
            configuracao["V0_star"] * configuracao["g"]**2,
            configuracao["sigma_star"] * configuracao["L"],
        ),
        "dt físico": tau_phys / configuracao["passos_por_meia_fase"],
        "tempo total físico": 2 * configuracao["n_ciclos"] * tau_phys,
        "dx físico": configuracao["dx_star"] * configuracao["L"],
        "fração da série usada no ajuste tardio": 0.5,
    }
    imprimir_parametros_experimento("Fokker–Planck: motor browniano", parametros_relatorio)
    resultado = simular_fokker_planck(**configuracao)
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
    v_star, intercepto = ajustar_reta(tempos[inicio_ajuste:], medias[inicio_ajuste:])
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

