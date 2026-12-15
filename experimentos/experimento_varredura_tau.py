"""Varredura da velocidade de deriva em função de ``tau*``.

As grandezas físicas ``L``, ``g``, ``a/L``, ``V0/g²`` e ``sigma/L`` ficam
fixas. O único parâmetro de controle é ``tau* = g² tau/L²``.
"""

from functools import partial
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

from motores_brownianos.potencial_e_forca import SerraFourierAtenuada, alpha_gaussiana
from motores_brownianos.solver import langevin
from motores_brownianos.otimizacao import (
    calcular_velocidade_drift,
    velocidade_fokker_planck,
)
from motores_brownianos.relatorios import imprimir_parametros_experimento


def velocidade_para_tau(tau, *, L, a, V0, sigma, g, dt, tempo_total,
                        n_particulas, sementes=None, n_repeticoes=1, n_modos=15,
                        fracao_transiente=0.5, retornar_posicoes=False):
    """Retorna velocidades por semente e, opcionalmente, posições tardias."""
    if tau <= 0 or dt <= 0 or tempo_total <= 0:
        raise ValueError("tau, dt e tempo_total devem ser positivos")
    if sementes is None:
        sementes = (None,) * n_repeticoes
    serra = SerraFourierAtenuada(
        partial(alpha_gaussiana, sigma=sigma, L=L), a=a, L=L, V_0=V0
    )
    # Prepara os coeficientes uma vez e usa diretamente a série de Fourier.
    harmonicos, forca_an, forca_bn = serra.preparar_forca(
        parada="N_stop", N_stop=n_modos, atenuado=True
    )

    def derivada(x):
        return -serra.forca_funcao(x, harmonicos, forca_an, forca_bn)

    n_passos = int(round(tempo_total / dt))
    inicio_ajuste = int(fracao_transiente * n_passos)
    passos_ajuste = np.arange(inicio_ajuste, n_passos)
    velocidades = []
    posicoes = []
    tempos_ajuste = None
    for semente in sementes:
        sim = langevin(
            dt=dt, tau_resposta=tau, g=g, N_pontos=n_particulas,
            vderivada=derivada,
            # O solver fornece o índice do passo; convertemos para t.
            funcao_resposta=lambda passo: float(
                np.mod(passo * dt, 2 * tau) >= tau
            ),
            rng=np.random.default_rng(semente),
        )
        tempos, _, _, snapshots = sim.resolver_ate_n_estatisticas(
            n_passos, 0.0, passos_salvos=passos_ajuste, progresso_a_cada=1000
        )
        tempos_ajuste = tempos[passos_ajuste]
        media_ajuste = np.mean(snapshots, axis=1)
        velocidades.append(calcular_velocidade_drift(
            tempos_ajuste, media_ajuste, fracao_transiente=0.0, L=L, g=g
        ))
        posicoes.append(snapshots)
    velocidades = np.asarray(velocidades)
    if retornar_posicoes:
        return velocidades, tempos_ajuste, np.concatenate(posicoes, axis=1)
    return velocidades


def executar_varredura(
    tau_estrelas=(0.03, 0.1, 0.3, 1.0, 3.0),
    *, L=2.0, g=1.0, a_estrelas=(0.75,), V0_estrelas=(1.0,),
    sigma_estrelas=(0.1,),
    dt_estrela=0.02, tempo_total_estrela=100.0, n_particulas=2000,
    sementes=None, n_repeticoes=1, fracao_transiente=0.5,
    n_bootstrap=2000, rng=None,
):
    """Varia o produto cartesiano dos parâmetros adimensionais informados."""
    tau_estrelas = np.asarray(tau_estrelas, dtype=float)
    a_estrelas = np.asarray(a_estrelas, dtype=float)
    V0_estrelas = np.asarray(V0_estrelas, dtype=float)
    sigma_estrelas = np.asarray(sigma_estrelas, dtype=float)
    if L <= 0 or g <= 0 or dt_estrela <= 0 or tempo_total_estrela <= 0:
        raise ValueError("L, g, dt_estrela e tempo_total_estrela devem ser positivos")
    if n_repeticoes < 1:
        raise ValueError("n_repeticoes deve ser pelo menos 1")
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap deve ser pelo menos 2")
    rng = np.random.default_rng() if rng is None else rng
    if tau_estrelas.ndim != 1 or not tau_estrelas.size or np.any(tau_estrelas <= 0):
        raise ValueError("tau* deve ser um vetor não vazio de valores positivos")
    if a_estrelas.ndim != 1 or not a_estrelas.size or np.any((a_estrelas <= 0.5) | (a_estrelas >= 1)):
        raise ValueError("use 0.5 < a* < 1 para a serra assimétrica com a > b")
    if V0_estrelas.ndim != 1 or not V0_estrelas.size or np.any(V0_estrelas < 0):
        raise ValueError("V0* deve ser um vetor não vazio e não negativo")
    if sigma_estrelas.ndim != 1 or not sigma_estrelas.size or np.any(sigma_estrelas <= 0):
        raise ValueError("sigma* deve ser um vetor não vazio e positivo")
    resultados = []
    configuracoes = product(tau_estrelas, a_estrelas, V0_estrelas, sigma_estrelas)
    for tau_star, a_star, V0_star, sigma_star in configuracoes:
        tau = tau_star * L**2 / g**2
        a, V0, sigma = a_star * L, V0_star * g**2, sigma_star * L
        dt_vdd = dt_estrela * tau
        tempo_total_vdd = tempo_total_estrela * L**2/g**2
        amostras, tempos_ajuste, posicoes_ajuste = velocidade_para_tau(
            tau, L=L, a=a, V0=V0, sigma=sigma, g=g, dt=dt_vdd,
            tempo_total=tempo_total_vdd, n_particulas=n_particulas,
            sementes=sementes, n_repeticoes=n_repeticoes,
            fracao_transiente=fracao_transiente, retornar_posicoes=True,
        )
        n_amostras = posicoes_ajuste.shape[1]
        tempos_centrados = tempos_ajuste - np.mean(tempos_ajuste)
        denominador = np.sum(tempos_centrados**2)
        # Como a inclinação OLS é linear nas posições, reamostrar as
        # trajetórias e ajustar a média equivale a reamostrar as inclinações
        # individuais de cada partícula.
        velocidades_particulas = (
            np.sum(tempos_centrados[:, None] * posicoes_ajuste, axis=0)
            / denominador * (L / g**2)
        )
        indices_bootstrap = rng.integers(
            0, n_amostras, size=(n_bootstrap, n_amostras)
        )
        velocidades_bootstrap = np.mean(
            velocidades_particulas[indices_bootstrap], axis=1
        )
        intervalo_bootstrap = np.percentile(velocidades_bootstrap, [2.5, 97.5])
        velocidade_media = calcular_velocidade_drift(
            tempos_ajuste, np.mean(posicoes_ajuste, axis=1),
            fracao_transiente=0.0, L=L, g=g,
        )
        resultados.append({
            "tau*": tau_star, "a*": a_star, "V0*": V0_star,
            "sigma*": sigma_star, "v_media": velocidade_media,
            "incerteza": np.std(velocidades_bootstrap, ddof=1),
            "intervalo_bootstrap": intervalo_bootstrap,
            "desvio_sementes": (
                np.std(amostras, ddof=1) if len(amostras) > 1 else None
            ),
            "amostras": amostras,
        })
    return resultados


def main():
    # Escolha aqui uma única variável: "tau*", "a*", "V0*" ou "sigma*".
    variavel = "tau*"
    valores = {
        "tau*": np.linspace(.01, .1, 6),
        "a*": np.linspace(0.6, 0.9, 7),
        "V0*": np.linspace(1, 4, 10),
        "sigma*": np.linspace(0.05, 0.25, 7),
    }
    fixos = dict(tau_estrelas=(.03,), a_estrelas=(0.85,),
                 V0_estrelas=(2.8,), sigma_estrelas=(0.05,))
    if variavel == "tau*":
        fixos["tau_estrelas"] = valores[variavel]
    elif variavel == "a*":
        fixos["a_estrelas"] = valores[variavel]
    elif variavel == "V0*":
        fixos["V0_estrelas"] = valores[variavel]
    elif variavel == "sigma*":
        fixos["sigma_estrelas"] = valores[variavel]
    else:
        raise ValueError("variavel deve ser 'tau*', 'a*', 'V0*' ou 'sigma*'")

    L, g = 2.0, 1.0
    dt_estrela, tempo_total_estrela = 0.02, 10.0
    n_particulas, n_repeticoes = 2000, 1
    n_bootstrap = 2000
    sementes, fracao_transiente = None, 0.5
    chave_varredura = {
        "tau*": "tau_estrelas", "a*": "a_estrelas",
        "V0*": "V0_estrelas", "sigma*": "sigma_estrelas",
    }
    imprimir_parametros_experimento("Varredura Langevin", {
        "variável varrida": variavel,
        "valores": valores[variavel],
        "parâmetros fixos": {
            label: float(fixos[chave][0])
            for label, chave in chave_varredura.items()
            if label != variavel
        },
        "L": L, "g": g,
        "conversões": "tau=tau* L²/g²; a=a* L; V0=V0* g²; sigma=sigma* L",
        "dt* relativo a tau*": dt_estrela,
        "tempo total*": tempo_total_estrela,
        "tempo total físico": tempo_total_estrela * L**2 / g**2,
        "partículas por repetição": n_particulas,
        "número de repetições": n_repeticoes,
        "reamostragens bootstrap": n_bootstrap,
        "sementes": sementes,
        "fração transiente": fracao_transiente,
        "modos de Fourier": 15,
    })
    resultados = executar_varredura(
        **fixos, L=L, g=g, dt_estrela=dt_estrela,
        tempo_total_estrela=tempo_total_estrela,
        n_particulas=n_particulas, sementes=sementes,
        n_repeticoes=n_repeticoes, fracao_transiente=fracao_transiente,
        n_bootstrap=n_bootstrap,
    )
    x = np.array([r[variavel] for r in resultados])
    media = np.array([r["v_media"] for r in resultados])
    intervalo = np.array([r["intervalo_bootstrap"] for r in resultados])
    erro = np.maximum(0.0, np.vstack((media - intervalo[:, 0], intervalo[:, 1] - media)))
    indice = np.argmax(media)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(x, media, yerr=erro, fmt="o-", capsize=3,
                label="IC bootstrap 95% da média")
    if variavel == "tau*":
        ax.set_xscale("log")
    ax.set(xlabel=rf"${variavel}$", ylabel=r"$v_B^*$",
           title=rf"Velocidade de deriva versus ${variavel}$")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    plt.show()
    print(f"máximo amostrado: {variavel}={x[indice]:g}, "
          f"v_B*={media[indice]:.6g}, IC bootstrap 95%="
          f"[{intervalo[indice, 0]:.6g}, {intervalo[indice, 1]:.6g}]")
    for r in resultados:
        desvio_sementes = (
            f"{r['desvio_sementes']:.3g}"
            if r["desvio_sementes"] is not None else "n/a (uma repetição)"
        )
        print(f"{variavel}={r[variavel]:g}  v_B*={r['v_media']: .6g}  "
              f"IC bootstrap 95%={r['intervalo_bootstrap']}  "
              f"desvio entre sementes={desvio_sementes}  "
              f"amostras={r['amostras']}")


if __name__ == "__main__":
    main()
