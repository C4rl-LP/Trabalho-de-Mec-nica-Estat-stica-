"""Rotinas compartilhadas para varredura e otimização estocástica."""

from functools import partial

import numpy as np
from scipy.integrate import trapezoid

from .analise import ajustar_reta
from .potencial_e_forca import SerraFourierAtenuada, alpha_gaussiana


def calcular_velocidade_drift(tempos, medias, fracao_transiente=0.5, L=None, g=None):
    tempos, medias = np.asarray(tempos, dtype=float), np.asarray(medias, dtype=float)
    if tempos.ndim != 1 or medias.shape != tempos.shape or len(tempos) < 2:
        raise ValueError("tempos e medias devem ser vetores de mesmo tamanho")
    inicio = int(fracao_transiente * len(tempos))
    if inicio >= len(tempos) - 1:
        raise ValueError("a fração transiente deve deixar pontos para o ajuste")
    velocidade, _ = ajustar_reta(tempos[inicio:], medias[inicio:])
    if (L is None) != (g is None):
        raise ValueError("L e g devem ser fornecidos juntos")
    return velocidade if L is None else (L / g**2) * velocidade


def velocidade_fokker_planck(tempos, espaco, densidades, fracao_transiente=0.5,
                             L=None, g=None, normalizar=True):
    tempos, espaco = np.asarray(tempos, dtype=float), np.asarray(espaco, dtype=float)
    densidades = np.asarray(densidades, dtype=float)
    if densidades.ndim != 2 or densidades.shape[1] != espaco.size:
        raise ValueError("densidades deve ter shape (n_tempos, n_pontos_espaciais)")
    massas = trapezoid(densidades, espaco, axis=1)
    if np.any(massas <= 0):
        raise ValueError("a densidade deve ter massa positiva")
    if normalizar:
        densidades = densidades / massas[:, None]
    medias = trapezoid(densidades * espaco[None, :], espaco, axis=1)
    return calcular_velocidade_drift(tempos, medias, fracao_transiente, L, g)


def velocidade_para_tau_lote(tau, *, L, a, V0, sigma, g, dt, tempo_total,
                             n_particulas, sementes, n_modos=15,
                             fracao_transiente=0.5, progresso_a_cada=None,
                             retornar_variancia=False,
                             retornar_velocidades_particulas=False):
    """Retorna velocidades por semente ou por partícula, além da variância.

    Com ``retornar_variancia=True``, o retorno é ``(velocidades, tempos*,
    variancia*)``, onde a variância agrega as partículas de todas as sementes.
    Com ``retornar_velocidades_particulas=True``, retorna uma velocidade por
    trajetória, na ordem semente-partícula, calculada na janela tardia.
    """
    sementes = tuple(sementes)
    if not sementes:
        raise ValueError("informe ao menos uma semente")
    if tau <= 0 or dt <= 0 or tempo_total <= 0 or n_particulas <= 0:
        raise ValueError("tau, dt, tempo_total e n_particulas devem ser positivos")
    serra = SerraFourierAtenuada(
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
    x = np.zeros((len(sementes), n_particulas), dtype=float)
    medias = np.empty((n_passos, len(sementes)), dtype=float)
    variancias = np.empty(n_passos, dtype=float) if retornar_variancia else None
    tempos = (np.arange(n_passos) + 1) * dt
    inicio = int(fracao_transiente * n_passos)
    tempos_ajuste = tempos[inicio:]
    tempos_ajuste_centrados = tempos_ajuste - np.mean(tempos_ajuste)
    denominador_ajuste = np.sum(tempos_ajuste_centrados**2)
    soma_posicao_tempo = np.zeros_like(x)
    for i in range(n_passos):
        resposta = float(np.mod(i * dt, 2 * tau) >= tau)
        F = np.interp(np.mod(x, L), grade_x, grade_F)
        ruido = np.stack([rng.normal(size=n_particulas) for rng in rngs])
        x += resposta * F * dt + g * np.sqrt(dt) * ruido
        medias[i] = np.mean(x, axis=1)
        if i >= inicio:
            soma_posicao_tempo += x * tempos_ajuste_centrados[i - inicio]
        if retornar_variancia:
            variancias[i] = np.var(x)
        if progresso_a_cada and (i + 1) % progresso_a_cada == 0:
            print(f"Langevin em lote: passo {i + 1}/{n_passos}", end="\r", flush=True)
    if progresso_a_cada:
        print(f"Langevin em lote: passo {n_passos}/{n_passos}")
    if inicio >= n_passos - 1:
        raise ValueError("fração transiente deixa poucos pontos para o ajuste")
    t, y = tempos[inicio:], medias[inicio:]
    tc = t - np.mean(t)
    yc = y - np.mean(y, axis=0, keepdims=True)
    incl_s = np.sum(tc[:, None] * yc, axis=0) / np.sum(tc**2)
    velocidades = (L / g**2) * incl_s
    if retornar_velocidades_particulas:
        if retornar_variancia:
            raise ValueError(
                "retornar_variancia e retornar_velocidades_particulas "
                "não podem ser usados juntos"
            )
        velocidades_particulas = (
            soma_posicao_tempo / denominador_ajuste * (L / g**2)
        )
        return velocidades_particulas.ravel()
    if retornar_variancia:
        return velocidades, tempos * g**2 / L**2, variancias / L**2
    return velocidades


def otimizar_motor(limites, inicial, *, L, g, dt_estrela, tempo_total_estrela,
                   n_particulas, sementes, max_iteracoes, max_sem_melhora,
                   max_aceitacoes_inconclusivas, fracao_transiente=0.5,
                   fracao_passo=0.1, fracao_passo_minima=1e-3,
                   n_bootstrap=2000, rng=None, progresso_a_cada=None):
    """Busca máximo de v_B* em caixa na ordem (tau*, a*, V0*, sigma*)."""
    limites, atual = np.asarray(limites, float), np.asarray(inicial, float)
    sementes = tuple(sementes)
    if limites.shape != (4, 2) or atual.shape != (4,):
        raise ValueError("limites deve ter shape (4, 2), inicial shape (4,)")
    if (np.any(limites[:, 0] >= limites[:, 1]) or np.any(atual < limites[:, 0])
            or np.any(atual > limites[:, 1])):
        raise ValueError("limites inválidos ou inicial fora do hipercubo")
    if L <= 0 or g <= 0 or dt_estrela <= 0 or tempo_total_estrela <= 0:
        raise ValueError("L, g, dt_estrela e tempo_total_estrela devem ser positivos")
    if not sementes or max_iteracoes < 1 or max_sem_melhora < 1 or max_aceitacoes_inconclusivas < 0:
        raise ValueError("seeds e limites de tentativas/iterações inválidos")
    if np.any(limites[:, 0] <= 0) or n_bootstrap < 2:
        raise ValueError("parâmetros positivos e n_bootstrap >= 2 são necessários")
    rng = np.random.default_rng() if rng is None else rng

    def boot_medias(xs):
        idx = rng.integers(0, len(xs), size=(n_bootstrap, len(xs)))
        return np.mean(np.asarray(xs)[idx], axis=1)

    def resumo(xs):
        bs = boot_medias(xs)
        return {"incerteza_bootstrap": float(np.std(bs, ddof=1)),
                "variancia_bootstrap": float(np.var(bs, ddof=1)),
                "intervalo_bootstrap": np.percentile(bs, [2.5, 97.5])}

    def transformar(p):
        return np.array([p[0], p[1], np.log(p[2]), np.log(p[3])])

    def inverter(q):
        return np.array([q[0], q[1], np.exp(q[2]), np.exp(q[3])])

    qlim = np.column_stack((transformar(limites[:, 0]), transformar(limites[:, 1])))
    q = transformar(atual)
    largura = qlim[:, 1] - qlim[:, 0]

    def simular(p):
        tau_star, a_star, V0_star, sigma_star = p
        tau = tau_star * L**2 / g**2
        return velocidade_para_tau_lote(
            tau, L=L, a=a_star * L, V0=V0_star * g**2, sigma=sigma_star * L,
            g=g, dt=dt_estrela * tau,
            tempo_total=tempo_total_estrela * L**2 / g**2,
            n_particulas=n_particulas, sementes=sementes, n_modos=15,
            fracao_transiente=fracao_transiente,
            progresso_a_cada=progresso_a_cada,
            retornar_velocidades_particulas=True)

    if fracao_passo <= 0 or fracao_passo_minima <= 0:
        raise ValueError("frações de passo devem ser positivas")
    amostras = simular(atual)
    melhor, amostras_melhor = atual.copy(), amostras.copy()
    desvio_particulas = lambda xs: float(np.std(xs, ddof=1))
    resumo_atual = resumo(amostras)
    historico = [{"configuracao": atual.copy(), "velocidade_media": float(np.mean(amostras)),
                  "incerteza": resumo_atual["incerteza_bootstrap"], **resumo_atual,
                  "desvio_particulas": desvio_particulas(amostras), "tipo": "inicial"}]
    sem_melhora = inconclusivas = 0
    for _ in range(max_iteracoes):
        direcao = rng.normal(size=4)
        direcao /= np.linalg.norm(direcao)
        proposta_q = q + direcao * fracao_passo * largura
        for j, (lo, hi) in enumerate(qlim):
            while proposta_q[j] < lo or proposta_q[j] > hi:
                proposta_q[j] = 2 * lo - proposta_q[j] if proposta_q[j] < lo else 2 * hi - proposta_q[j]
        proposta = inverter(proposta_q)
        novas = simular(proposta)
        delta_amostras = novas - amostras
        delta = float(np.mean(delta_amostras))
        bs_delta = boot_medias(delta_amostras)
        intervalo_delta = np.percentile(bs_delta, [2.5, 97.5])
        convincente = intervalo_delta[0] > 0
        inconclusiva_positiva = delta > 0 and not convincente
        aceita = convincente or (inconclusiva_positiva and inconclusivas < max_aceitacoes_inconclusivas)
        if aceita:
            atual, q, amostras = proposta, proposta_q, novas
            sem_melhora = 0
            inconclusivas = inconclusivas + 1 if inconclusiva_positiva else 0
            if np.mean(amostras) > np.mean(amostras_melhor):
                melhor, amostras_melhor = atual.copy(), amostras.copy()
            resumo_atual = resumo(amostras)
            historico.append({"configuracao": atual.copy(), "velocidade_media": float(np.mean(amostras)),
                              "incerteza": resumo_atual["incerteza_bootstrap"], **resumo_atual,
                              "intervalo_delta_bootstrap": intervalo_delta,
                              "incerteza_delta_bootstrap": float(np.std(bs_delta, ddof=1)),
                              "desvio_particulas": desvio_particulas(amostras),
                              "tipo": "melhora" if convincente else "inconclusiva"})
        else:
            sem_melhora += 1
        if sem_melhora >= max_sem_melhora:
            fracao_passo *= 0.5
            sem_melhora = 0
            if fracao_passo < fracao_passo_minima:
                break
    resumo_melhor = resumo(amostras_melhor)
    return {"melhor_configuracao": melhor, "velocidade_media": float(np.mean(amostras_melhor)),
            "incerteza": resumo_melhor["incerteza_bootstrap"], **resumo_melhor,
            "desvio_particulas": desvio_particulas(amostras_melhor),
            "historico": historico}
