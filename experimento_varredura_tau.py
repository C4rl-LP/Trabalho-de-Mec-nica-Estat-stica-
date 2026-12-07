"""Varredura da velocidade de deriva em função de ``tau*``.

As grandezas físicas ``L``, ``g``, ``a/L``, ``V0/g²`` e ``sigma/L`` ficam
fixas. O único parâmetro de controle é ``tau* = g² tau/L²``.
"""

from functools import partial
from itertools import product

import matplotlib.pyplot as plt
import numpy as np

from utils_coisa.potencial_e_forca import Fourie_atenuacao_da_serra, alpha_gaussiana
from utils_coisa.solver import langevin


def calcular_velocidade_drift(tempos, medias, fracao_transiente=0.5,
                              L=None, g=None):
    """Ajusta a velocidade no trecho assintótico de uma série de médias.

    ``medias`` pode vir diretamente do Langevin ou de
    ``integral(x * rho(x,t), x)`` no Fokker--Planck. Se ``L`` e ``g`` forem
    fornecidos, retorna a velocidade adimensional ``v_B*``; caso contrário,
    retorna a velocidade nas unidades de ``tempos`` e ``medias``.
    """
    tempos = np.asarray(tempos, dtype=float)
    medias = np.asarray(medias, dtype=float)
    if tempos.ndim != 1 or medias.shape != tempos.shape or len(tempos) < 2:
        raise ValueError("tempos e medias devem ser vetores de mesmo tamanho")
    inicio = int(fracao_transiente * len(tempos))
    if inicio >= len(tempos) - 1:
        raise ValueError("a fração transiente deve deixar pontos para o ajuste")
    velocidade = np.polyfit(tempos[inicio:], medias[inicio:], 1)[0]
    if (L is None) != (g is None):
        raise ValueError("L e g devem ser fornecidos juntos")
    return velocidade if L is None else (L / g**2) * velocidade


def velocidade_fokker_planck(tempos, espaco, densidades,
                             fracao_transiente=0.5, L=None, g=None,
                             normalizar=True):
    """Calcula ``v_B`` ou ``v_B*`` a partir de densidades de Fokker--Planck.

    ``densidades[i]`` deve ser a densidade no instante ``tempos[i]`` e ter o
    mesmo tamanho de ``espaco``. A integral espacial usa ``np.trapezoid``.
    """
    tempos = np.asarray(tempos, dtype=float)
    espaco = np.asarray(espaco, dtype=float)
    densidades = np.asarray(densidades, dtype=float)
    if densidades.ndim != 2 or densidades.shape[1] != espaco.size:
        raise ValueError("densidades deve ter shape (n_tempos, n_pontos_espaciais)")
    massas = np.trapezoid(densidades, espaco, axis=1)
    if np.any(massas <= 0):
        raise ValueError("a densidade deve ter massa positiva")
    if normalizar:
        densidades = densidades / massas[:, None]
    medias = np.trapezoid(densidades * espaco[None, :], espaco, axis=1)
    return calcular_velocidade_drift(
        tempos, medias, fracao_transiente=fracao_transiente, L=L, g=g
    )


def velocidade_para_tau(tau, *, L, a, V0, sigma, g, dt, tempo_total,
                        n_particulas, sementes=None, n_repeticoes=3, n_modos=15,
                        fracao_transiente=0.5):
    """Retorna velocidades de cada semente e seus tempos dimensionais."""
    if tau <= 0 or dt <= 0 or tempo_total <= 0:
        raise ValueError("tau, dt e tempo_total devem ser positivos")
    if sementes is None:
        sementes = (None,) * n_repeticoes
    serra = Fourie_atenuacao_da_serra(
        partial(alpha_gaussiana, sigma=sigma, L=L), a=a, L=L, V_0=V0
    )
    # Prepara os coeficientes uma vez e usa diretamente a série de Fourier.
    harmonicos, forca_an, forca_bn = serra.preparar_forca(
        parada="N_stop", N_stop=n_modos, atenuado=True
    )

    def derivada(x):
        return -serra.forca_funcao(x, harmonicos, forca_an, forca_bn)

    n_passos = int(round(tempo_total / dt))
    velocidades = []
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
        tempos, media, _ = sim.resolver_ate_n_estatisticas(n_passos, 0.0)
        velocidades.append(calcular_velocidade_drift(
            tempos, media, fracao_transiente=fracao_transiente, L=L, g=g
        ))
    return np.asarray(velocidades)


def executar_varredura(
    tau_estrelas=(0.03, 0.1, 0.3, 1.0, 3.0),
    *, L=2.0, g=1.0, a_estrelas=(0.75,), V0_estrelas=(1.0,),
    sigma_estrelas=(0.1,),
    dt_estrela=0.02, tempo_total_estrela=100.0, n_particulas=2000,
    sementes=None, n_repeticoes=3, fracao_transiente=0.5,
):
    """Varia o produto cartesiano dos parâmetros adimensionais informados."""
    tau_estrelas = np.asarray(tau_estrelas, dtype=float)
    a_estrelas = np.asarray(a_estrelas, dtype=float)
    V0_estrelas = np.asarray(V0_estrelas, dtype=float)
    sigma_estrelas = np.asarray(sigma_estrelas, dtype=float)
    if L <= 0 or g <= 0 or dt_estrela <= 0 or tempo_total_estrela <= 0:
        raise ValueError("L, g, dt_estrela e tempo_total_estrela devem ser positivos")
    if n_repeticoes < 2:
        raise ValueError("São necessárias ao menos duas repetições")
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
        amostras = velocidade_para_tau(
            tau, L=L, a=a, V0=V0, sigma=sigma, g=g, dt=dt_vdd,
            tempo_total=tempo_total_vdd, n_particulas=n_particulas,
            sementes=sementes, n_repeticoes=n_repeticoes,
            fracao_transiente=fracao_transiente,
        )
        resultados.append({
            "tau*": tau_star, "a*": a_star, "V0*": V0_star,
            "sigma*": sigma_star, "v_media": np.mean(amostras),
            "incerteza": np.std(amostras, ddof=1), "amostras": amostras,
        })
    return resultados


def main():
    # Escolha aqui uma única variável: "tau*", "a*", "V0*" ou "sigma*".
    variavel = "V0*"
    valores = {
        "tau*": np.linspace(2, 4, 6),
        "a*": np.linspace(0.6, 0.9, 7),
        "V0*": np.linspace(1, 4, 10),
        "sigma*": np.linspace(0.05, 0.25, 7),
    }
    fixos = dict(tau_estrelas=(2.0,), a_estrelas=(0.85,),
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

    resultados = executar_varredura(**fixos)
    x = np.array([r[variavel] for r in resultados])
    media = np.array([r["v_media"] for r in resultados])
    erro = np.array([r["incerteza"] / np.sqrt(len(r["amostras"])) for r in resultados])
    indice = np.argmax(media)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.errorbar(x, media, yerr=erro, fmt="o-", capsize=3)
    if variavel == "tau*":
        ax.set_xscale("log")
    ax.set(xlabel=rf"${variavel}$", ylabel=r"$v_B^*$",
           title=rf"Velocidade de deriva versus ${variavel}$")
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    plt.show()
    print(f"máximo amostrado: {variavel}={x[indice]:g}, "
          f"v_B*={media[indice]:.6g} ± {erro[indice]:.3g}")
    for r in resultados:
        print(f"{variavel}={r[variavel]:g}  v_B*={r['v_media']: .6g}  amostras={r['amostras']}")


if __name__ == "__main__":
    main()
