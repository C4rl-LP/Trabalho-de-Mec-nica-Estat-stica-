"""Solvers para a dinâmica de Langevin."""

from pathlib import Path

import numpy as np


class langevin:
    """Integrador de Euler--Maruyama para a equação de Langevin superamortecida."""

    def __init__(
        self,
        dt: float,
        tau_resposta: float,
        g: float,
        N_pontos: int,
        vderivada,
        funcao_resposta,
        rng=None,
    ):
        self.dt = dt
        self.tau_resposta = tau_resposta
        self.g = g
        self.N_pontos = N_pontos
        self.funcao_resposta = funcao_resposta
        self.vderivada = vderivada
        self.rng = rng

    def V_derivada(self, x: np.ndarray) -> np.ndarray:
        return self.vderivada(x)

    def Funcao_resposta(self, n: int) -> float:
        return self.funcao_resposta(n)

    def winner_process(self, dt: float, N_pontos: int) -> np.ndarray:
        if self.rng is None:
            return np.random.normal(0, np.sqrt(dt), N_pontos)
        return self.rng.normal(0, np.sqrt(dt), N_pontos)

    def resolver_ate_n_estatisticas(
        self, N: int, x0: float, passos_salvos=None, progresso_a_cada=None
    ):
        """Retorna estatísticas por passo e, opcionalmente, posições salvas."""
        x_atual = np.broadcast_to(np.asarray(x0, dtype=float), (self.N_pontos,)).copy()
        if passos_salvos is not None:
            passos_salvos = np.asarray(passos_salvos, dtype=int)
            if passos_salvos.ndim != 1 or np.any(passos_salvos < 0) or np.any(passos_salvos >= N):
                raise ValueError("passos_salvos deve conter índices entre 0 e N-1")
            snapshots = np.empty((passos_salvos.size, self.N_pontos), dtype=float)
            indices_snapshot = {int(passo): i for i, passo in enumerate(passos_salvos)}
        tempos = (np.arange(N) + 1) * self.dt
        media = np.empty(N, dtype=float)
        variancia = np.empty(N, dtype=float)

        for i in range(N):
            resposta = self.Funcao_resposta(i)
            dW = self.winner_process(self.dt, self.N_pontos)
            x_atual = (
                x_atual
                - self.V_derivada(x_atual) * resposta * self.dt
                + self.g * dW
            )
            media[i] = np.mean(x_atual)
            variancia[i] = np.var(x_atual)
            if passos_salvos is not None and i in indices_snapshot:
                snapshots[indices_snapshot[i]] = x_atual
            if progresso_a_cada and (i + 1) % progresso_a_cada == 0:
                print(f"Langevin: passo {i + 1}/{N}", end="\r", flush=True)

        if passos_salvos is not None:
            if progresso_a_cada:
                print(f"Langevin: passo {N}/{N}")
            return tempos, media, variancia, snapshots
        if progresso_a_cada:
            print(f"Langevin: passo {N}/{N}")
        return tempos, media, variancia

    def resolver_ate_n(
        self,
        N: int,
        x0: float,
        quando_salvar_passo: int,
        bins: int = 100,
        range_hist: tuple = None,
        nome_arquivo: str = "resultados/dados/dados.h5",
    ):
        """Salva histogramas do conjunto de partículas em arquivo HDF5."""
        import h5py

        x_atual = np.full(self.N_pontos, x0, dtype=float)
        n_salvos = (N - 1) // quando_salvar_passo + 1
        Path(nome_arquivo).parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(nome_arquivo, "w") as arquivo:
            histogramas = arquivo.create_dataset(
                "histogramas", shape=(n_salvos, bins), dtype=np.float64
            )
            tempos = arquivo.create_dataset("tempo", shape=(n_salvos,), dtype=np.float64)
            bins_dataset = arquivo.create_dataset("bins", shape=(bins,), dtype=np.float64)
            indice_histograma = 0

            for i in range(N):
                resposta = self.Funcao_resposta(i)
                dW = self.winner_process(self.dt, self.N_pontos)
                x_atual = (
                    x_atual
                    - self.V_derivada(x_atual) * resposta * self.dt
                    + self.g * dW
                )

                if i % quando_salvar_passo == 0:
                    hist, edges = np.histogram(
                        x_atual,
                        bins=bins,
                        range=range_hist,
                        density=True,
                    )
                    histogramas[indice_histograma] = hist
                    tempos[indice_histograma] = (i + 1) * self.dt
                    bins_dataset[:] = (edges[:-1] + edges[1:]) / 2
                    indice_histograma += 1



