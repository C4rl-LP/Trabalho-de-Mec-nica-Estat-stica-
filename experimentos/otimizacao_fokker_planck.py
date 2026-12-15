"""Busca local dos parâmetros do motor usando a média de Fokker--Planck.

A estrutura da busca segue ``otimizacao_estocastica.py``, mas o objetivo é
determinístico: maximizar a inclinação tardia de <x*(t*)>, sem sementes ou
erro estatístico de trajetórias.
"""

import numpy as np
import matplotlib.pyplot as plt

from motores_brownianos.analise import ajustar_reta
from motores_brownianos.fokker_planck_motor import simular_fokker_planck
from motores_brownianos.relatorios import imprimir_parametros_experimento


def otimizar_motor_fokker_planck(
    limites,
    inicial,
    *,
    max_iteracoes=100,
    max_sem_melhora=10,
    fracao_passo=0.1,
    fracao_passo_minima=1e-3,
    fracao_transiente=0.5,
    n_ciclos=30,
    passos_por_meia_fase=40,
    x_min_star=-14.0,
    x_max_star=30.0,
    dx_star=0.02,
    largura_inicial_star=0.05,
    n_modos=80,
    alpha_rampa_star=0.0,
    L=2.0,
    g=1.0,
    massa_borda_maxima=1e-6,
    densidade_negativa_tolerada=1e-8,
    rng=None,
):
    """Maximiza ``v*`` na caixa, na ordem ``(tau*, a*, V0*, sigma*)``.

    Os passos em ``tau*`` e ``a*`` são aditivos; os passos em ``V0*`` e
    ``sigma*`` são logarítmicos. Cada avaliação ajusta uma reta à média de
    Fokker--Planck na fração final dos ciclos.

    As discretizações padrão são para uma busca inicial. Reavalie os melhores
    candidatos com malha e passos temporais mais finos e domínio maior.
    """
    limites = np.asarray(limites, dtype=float)
    atual = np.asarray(inicial, dtype=float)
    if limites.shape != (4, 2) or atual.shape != (4,):
        raise ValueError("limites deve ter shape (4, 2), inicial shape (4,)")
    if (
        not np.all(np.isfinite(limites))
        or not np.all(np.isfinite(atual))
        or np.any(limites[:, 0] >= limites[:, 1])
        or np.any(atual < limites[:, 0])
        or np.any(atual > limites[:, 1])
    ):
        raise ValueError("limites inválidos ou inicial fora da caixa")
    if np.any(limites[:, 0] <= 0):
        raise ValueError("os quatro parâmetros devem ter limites positivos")
    if not 0 < atual[1] < 1:
        raise ValueError("a* inicial deve estar entre 0 e 1")
    if max_iteracoes < 1 or max_sem_melhora < 1 or n_ciclos < 4:
        raise ValueError("iterações e ciclos devem ser positivos; use ao menos 4 ciclos")
    if not 0 < fracao_transiente < 1:
        raise ValueError("fracao_transiente deve estar entre 0 e 1")
    if fracao_passo <= 0 or fracao_passo_minima <= 0:
        raise ValueError("frações de passo devem ser positivas")
    if passos_por_meia_fase < 1 or dx_star <= 0:
        raise ValueError("passos_por_meia_fase e dx_star devem ser positivos")
    rng = np.random.default_rng() if rng is None else rng

    def transformar(p):
        return np.array([p[0], p[1], np.log(p[2]), np.log(p[3])])

    def inverter(q):
        return np.array([q[0], q[1], np.exp(q[2]), np.exp(q[3])])

    q_limites = np.column_stack(
        (transformar(limites[:, 0]), transformar(limites[:, 1]))
    )
    q_atual = transformar(atual)
    largura = q_limites[:, 1] - q_limites[:, 0]

    def avaliar(configuracao):
        tau_star, a_star, V0_star, sigma_star = configuracao
        if not 0 < a_star < 1:
            return None
        resultado = simular_fokker_planck(
            tau_star=tau_star,
            a_star=a_star,
            V0_star=V0_star,
            sigma_star=sigma_star,
            L=L,
            g=g,
            alpha_rampa_star=alpha_rampa_star,
            x_min_star=x_min_star,
            x_max_star=x_max_star,
            dx_star=dx_star,
            passos_por_meia_fase=passos_por_meia_fase,
            n_ciclos=n_ciclos,
            n_modos=n_modos,
            # Guardar uma densidade por ciclo: suficiente para ajustar o drift.
            guardar_a_cada_meias_fases=2,
            largura_inicial_star=largura_inicial_star,
            avisar_bordas=False,
        )
        if np.min(resultado["densidades"]) < -densidade_negativa_tolerada:
            return None
        if np.max(resultado["massas_borda"]) > massa_borda_maxima:
            return None
        tempos = resultado["tempos"]
        medias = resultado["medias"]
        inicio = int(fracao_transiente * len(tempos))
        if len(tempos) - inicio < 2:
            return None
        inclinacao, intercepto = ajustar_reta(tempos[inicio:], medias[inicio:])
        return {
            "velocidade": float(inclinacao),
            "intercepto": float(intercepto),
            "massa_final": float(resultado["massas"][-1]),
            "massa_borda_maxima": float(np.max(resultado["massas_borda"])),
            "rho_minimo": float(np.min(resultado["densidades"])),
        }

    atual_info = avaliar(atual)
    if atual_info is None:
        raise ValueError(
            "a configuração inicial falhou nos critérios de domínio/positividade; "
            "amplie o domínio ou refine a discretização"
        )
    melhor = atual.copy()
    melhor_info = atual_info.copy()
    historico = [{"configuracao": atual.copy(), **atual_info, "tipo": "inicial"}]
    sem_melhora = 0

    for _ in range(max_iteracoes):
        direcao = rng.normal(size=4)
        norma = np.linalg.norm(direcao)
        if norma == 0:
            continue
        proposta_q = q_atual + (direcao / norma) * fracao_passo * largura
        # Reflete propostas nas faces da caixa, como no otimizador Langevin.
        for j, (lo, hi) in enumerate(q_limites):
            while proposta_q[j] < lo or proposta_q[j] > hi:
                proposta_q[j] = (
                    2 * lo - proposta_q[j]
                    if proposta_q[j] < lo
                    else 2 * hi - proposta_q[j]
                )
        proposta = inverter(proposta_q)
        proposta_info = avaliar(proposta)
        aceita = (
            proposta_info is not None
            and proposta_info["velocidade"] > atual_info["velocidade"]
        )
        if aceita:
            atual, q_atual, atual_info = proposta, proposta_q, proposta_info
            sem_melhora = 0
            historico.append(
                {"configuracao": atual.copy(), **atual_info, "tipo": "melhora"}
            )
            if atual_info["velocidade"] > melhor_info["velocidade"]:
                melhor, melhor_info = atual.copy(), atual_info.copy()
        else:
            sem_melhora += 1

        if sem_melhora >= max_sem_melhora:
            fracao_passo *= 0.5
            sem_melhora = 0
            if fracao_passo < fracao_passo_minima:
                break

    return {
        "melhor_configuracao": melhor,
        "velocidade_media": melhor_info["velocidade"],
        "intercepto_ajuste": melhor_info["intercepto"],
        "diagnosticos": melhor_info,
        "historico": historico,
    }


def main():
    limites = np.array([
        [0.01, .2],
        [0.7, 0.99],
        [2.4, 3.2],
        [0.01, 0.07],
    ])
    inicial = np.array([0.1, 0.9479104, 2.81248725, 0.02009179])
    imprimir_parametros_experimento("Otimização Fokker–Planck", {
        "limites (tau*, a*, V0*, sigma*)": limites,
        "configuração inicial": inicial,
        "L": 2.0, "g": 1.0,
        "configuração física inicial (tau, a, V0, sigma)": (
            inicial[0] * 2.0**2, inicial[1] * 2.0,
            inicial[2], inicial[3] * 2.0,
        ),
        "dt físico por meia fase na inicialização": inicial[0] * 2.0**2 / 40,
        "tempo físico por avaliação": 2 * 30 * inicial[0] * 2.0**2,
        "iterações máximas": 100,
        "tentativas sem melhora": 10,
        "fração inicial do passo de busca": 0.1,
        "fração mínima do passo": 1e-3,
        "ciclos por avaliação": 30,
        "passos por meia fase": 40,
        "fracao transiente": 0.5,
        "dx adimensional": 0.02,
        "domínio adimensional": (-14.0, 30.0),
        "modos de Fourier": 80,
        "largura inicial adimensional": 0.05,
        "carga adimensional": 0.0,
        "semente da busca": 42,
    })
    resultado = otimizar_motor_fokker_planck(
        limites,
        inicial,
        max_iteracoes=100,
        max_sem_melhora=10,
        n_ciclos=30,
        passos_por_meia_fase=40,
        x_min_star=-14.0,
        x_max_star=30.0,
        L=2.0,
        g=1.0,
        dx_star=0.02,
        largura_inicial_star=0.05,
        n_modos=80,
        alpha_rampa_star=0.0,
        fracao_transiente=0.5,
        fracao_passo=0.1,
        fracao_passo_minima=1e-3,
        rng=np.random.default_rng(42),
    )

    print("Melhor configuração Fokker–Planck (tau*, a*, V0*, sigma*):")
    print(resultado["melhor_configuracao"])
    print(f"v* aproximada = {resultado['velocidade_media']:.8g}")
    print(f"Diagnósticos: {resultado['diagnosticos']}")
    print(f"configurações aceitas = {len(resultado['historico']) - 1}")

    velocidades = [item["velocidade"] for item in resultado["historico"]]
    plt.figure(figsize=(8, 4.5))
    plt.plot(np.arange(len(velocidades)), velocidades, "o-")
    plt.xlabel("iteração aceita")
    plt.ylabel(r"$v^*$ (Fokker--Planck)")
    plt.title("Busca determinística da velocidade de drift")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
