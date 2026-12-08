"""Busca local estocástica simples para maximizar a velocidade do motor."""

import numpy as np
import matplotlib.pyplot as plt

from experimento_varredura_tau_lote import velocidade_para_tau_lote


def otimizar_motor(limites, inicial, *, L, g, dt_estrela,
                   tempo_total_estrela, n_particulas, sementes,
                   max_iteracoes, max_sem_melhora,
                   max_aceitacoes_inconclusivas, fracao_transiente=0.5,
                   fracao_passo=0.1, fracao_passo_minima=1e-3,
                   rng=None):
    """Busca máximo de v_B* em caixa na ordem (tau*, a*, V0*, sigma*).

    Os passos são aditivos em tau*, a* e logarítmicos em V0*, sigma*.
    Propostas são comparadas por diferenças pareadas usando as mesmas seeds.
    """
    limites = np.asarray(limites, dtype=float)
    atual = np.asarray(inicial, dtype=float)
    sementes = tuple(sementes)
    if limites.shape != (4, 2) or atual.shape != (4,):
        raise ValueError("limites deve ter shape (4, 2), inicial shape (4,)")
    if np.any(limites[:, 0] >= limites[:, 1]) or np.any(atual < limites[:, 0]) or np.any(atual > limites[:, 1]):
        raise ValueError("limites inválidos ou inicial fora do hipercubo")
    if L <= 0 or g <= 0 or dt_estrela <= 0 or tempo_total_estrela <= 0:
        raise ValueError("L, g, dt_estrela e tempo_total_estrela devem ser positivos")
    if not sementes or max_iteracoes < 1 or max_sem_melhora < 1 or max_aceitacoes_inconclusivas < 0:
        raise ValueError("seeds e limites de tentativas/iterações inválidos")
    if np.any(limites[:, 0] <= 0):
        raise ValueError("os quatro parâmetros devem ter limites positivos")
    rng = np.random.default_rng() if rng is None else rng

    def transformar(p):
        return np.array([p[0], p[1], np.log(p[2]), np.log(p[3])])

    def inverter(q):
        return np.array([q[0], q[1], np.exp(q[2]), np.exp(q[3])])

    q_limites = np.column_stack((transformar(limites[:, 0]), transformar(limites[:, 1])))
    q_atual = transformar(atual)
    largura = q_limites[:, 1] - q_limites[:, 0]

    def simular(p):
        tau_star, a_star, V0_star, sigma_star = p
        tau = tau_star * L**2 / g**2
        return velocidade_para_tau_lote(
            tau, L=L, a=a_star * L, V0=V0_star * g**2,
            sigma=sigma_star * L, g=g, dt=dt_estrela * tau,
            tempo_total=tempo_total_estrela * L**2 / g**2,
            n_particulas=n_particulas, sementes=sementes, n_modos=15,
            fracao_transiente=fracao_transiente,
        )

    if fracao_passo <= 0 or fracao_passo_minima <= 0:
        raise ValueError("frações de passo devem ser positivas")
    amostras_atual = simular(atual)
    melhor, amostras_melhor = atual.copy(), amostras_atual.copy()
    desvio = lambda xs: float(np.std(xs, ddof=1))
    erro_padrao = lambda xs: desvio(xs) / np.sqrt(len(xs))
    historico = [{"configuracao": atual.copy(), "velocidade_media": float(np.mean(amostras_atual)),
                  "incerteza": erro_padrao(amostras_atual),
                  "desvio_sementes": desvio(amostras_atual), "tipo": "inicial"}]
    sem_melhora = inconclusivas = 0
    for _ in range(max_iteracoes):
        direcao = rng.normal(size=4)
        direcao /= np.linalg.norm(direcao)
        proposta_q = q_atual + direcao * fracao_passo * largura
        # Reflete a proposta nas faces do hipercubo.
        for j, (lo, hi) in enumerate(q_limites):
            while proposta_q[j] < lo or proposta_q[j] > hi:
                proposta_q[j] = 2 * lo - proposta_q[j] if proposta_q[j] < lo else 2 * hi - proposta_q[j]
        proposta = inverter(proposta_q)
        amostras = simular(proposta)
        diferencas = amostras - amostras_atual
        delta = float(np.mean(diferencas))
        erro_delta = float(np.std(diferencas, ddof=1) / np.sqrt(len(diferencas)))
        convincente = delta > 1.96 * erro_delta
        inconclusiva_positiva = delta > 0 and not convincente
        aceita = convincente or (inconclusiva_positiva and inconclusivas < max_aceitacoes_inconclusivas)
        if aceita:
            atual, q_atual, amostras_atual = proposta, proposta_q, amostras
            sem_melhora = 0
            inconclusivas = inconclusivas + 1 if inconclusiva_positiva else 0
            if np.mean(amostras_atual) > np.mean(amostras_melhor):
                melhor, amostras_melhor = atual.copy(), amostras_atual.copy()
            historico.append({"configuracao": atual.copy(), "velocidade_media": float(np.mean(amostras_atual)),
                              "incerteza": erro_padrao(amostras_atual),
                              "desvio_sementes": desvio(amostras_atual),
                              "tipo": "melhora" if convincente else "inconclusiva"})
        else:
            sem_melhora += 1
        if sem_melhora >= max_sem_melhora:
            fracao_passo *= 0.5
            sem_melhora = 0
            if fracao_passo < fracao_passo_minima:
                break
    return {"melhor_configuracao": melhor,
            "velocidade_media": float(np.mean(amostras_melhor)),
            "incerteza": erro_padrao(amostras_melhor),
            "desvio_sementes": desvio(amostras_melhor),
            "historico": historico}


def main():
    # Ordem das coordenadas: tau*, a*, V0*, sigma*.
    limites = np.array([
        [0.01, 2.5],
        [0.7, 0.95],
        [2.4, 3],
        [0.01, 0.07],
    ])
    inicial = np.array([0.1,0.94,2.81248725,  0.02009179 ])
    resultado = otimizar_motor(
        limites=limites,
        inicial=inicial,
        L=2.0,
        g=1.0,
        dt_estrela=0.02,
        tempo_total_estrela=100.0,
        n_particulas=1000,
        sementes=(17, 29, 43, 61, 79),
        max_iteracoes=500,
        max_sem_melhora=12,
        max_aceitacoes_inconclusivas=3,
    )
    print("Melhor configuração (tau*, a*, V0*, sigma*):")
    print(resultado["melhor_configuracao"])
    print(f"v_B* = {resultado['velocidade_media']:.6g} "
          f"± {resultado['incerteza']:.3g} (erro padrão)")
    print(f"desvio entre sementes = {resultado['desvio_sementes']:.3g}")
    print(f"configurações aceitas = {len(resultado['historico']) - 1}")

    velocidades = [item["velocidade_media"] for item in resultado["historico"]]
    iteracoes = np.arange(len(velocidades))
    plt.figure(figsize=(8, 4.5))
    plt.plot(iteracoes, velocidades, "o-")
    plt.xlabel("interação aceita")
    plt.ylabel(r"$v_B^*$")
    plt.title("Velocidade de drift ao longo da otimização")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
