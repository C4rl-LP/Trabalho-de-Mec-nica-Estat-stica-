"""Solver 1D conservativo para a equação de Fokker--Planck.

Usa volumes finitos nas interfaces, fluxo nulo nas bordas e Crank--Nicolson
para cada intervalo em que a força é fixa. A malha ``espaco`` contém os
centros das células; por isso a densidade é normalizada com ``dx * sum(p)``.
"""

import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import factorized


class FokkerPlanck1D:
    """Propagador de densidades para ``dp/dt = -d(F p)/dx + D d²p/dx²``.

    ``F(x, t)`` deve retornar a velocidade de deriva (força dividida por
    ``gamma``). Com ``gamma=1``, como no projeto, é a força ``-dV/dx``.
    """

    def __init__(self, g: float, F):
        if not np.isfinite(g) or g <= 0:
            raise ValueError("g deve ser positivo e finito")
        if not callable(F):
            raise TypeError("F deve ser uma função F(x, t)")
        self.g = float(g)
        self.D = self.g**2 / 2.0
        self.funcao_F = F

    def F(self, x, t):
        """Avalia a velocidade de deriva, preservando o formato de ``x``."""
        valor = np.asarray(self.funcao_F(np.asarray(x), t), dtype=float)
        if valor.ndim == 0:
            valor = np.full_like(np.asarray(x, dtype=float), valor.item())
        return np.broadcast_to(valor, np.shape(x)).astype(float, copy=False)

    @staticmethod
    def validar_malha(espaco):
        x = np.asarray(espaco, dtype=float)
        if x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x)):
            raise ValueError("espaco deve ser um vetor finito com ao menos 3 células")
        dxs = np.diff(x)
        if np.any(dxs <= 0) or not np.allclose(dxs, dxs[0]):
            raise ValueError("os centros da malha devem ser uniformes e crescentes")
        return x, float(dxs[0])

    def calcular_estatistica(self, p, espaco):
        """Retorna média e variância usando a quadratura de volumes finitos."""
        x, dx = self.validar_malha(espaco)
        p = np.asarray(p, dtype=float)
        if p.shape != x.shape:
            raise ValueError("p e espaco devem ter o mesmo shape")
        massa = float(np.sum(p) * dx)
        if not np.isfinite(massa) or massa <= 0:
            raise ValueError("a densidade deve ter massa positiva e finita")
        media = float(np.sum(p * x) * dx / massa)
        variancia = float(np.sum(p * (x - media) ** 2) * dx / massa)
        return media, variancia

    def operador(self, forca_faces, dx):
        """Monta o gerador espacial conservativo com fluxo externo zero.

        ``forca_faces`` tem um valor em cada interface, portanto shape N+1
        para N células. O fluxo interno usa ajuste exponencial Scharfetter--Gummel.
        """
        Ff = np.asarray(forca_faces, dtype=float)
        n = Ff.size - 1
        if n < 3 or dx <= 0 or not np.all(np.isfinite(Ff)):
            raise ValueError("forças nas interfaces ou dx inválidos")
        # Fluxo Scharfetter--Gummel (ajuste exponencial). Reduz-se à deriva
        # centrada para |F dx / D| pequeno, mas mantém coeficientes monotônicos
        # quando a força local é grande em relação à difusão na célula.
        peclet = Ff * dx / self.D

        def bernoulli(z):
            z = np.asarray(z, dtype=float)
            valor = np.empty_like(z)
            pequeno = np.abs(z) < 1e-5
            positivo = z > 50.0
            negativo = z < -50.0
            regular = ~(pequeno | positivo | negativo)
            zs = z[pequeno]
            valor[pequeno] = 1.0 - zs / 2.0 + zs**2 / 12.0
            zp = z[positivo]
            ep = np.exp(-zp)
            valor[positivo] = zp * ep / (1.0 - ep)
            zn = z[negativo]
            valor[negativo] = -zn / (1.0 - np.exp(zn))
            zr = z[regular]
            valor[regular] = zr / np.expm1(zr)
            return valor

        a = (self.D / dx) * bernoulli(-peclet)
        b = -(self.D / dx) * bernoulli(peclet)

        inferior = a[1:n] / dx
        superior = -b[1:n] / dx
        diagonal = np.empty(n)
        diagonal[0] = -a[1] / dx
        diagonal[1:-1] = (b[1:n - 1] - a[2:n]) / dx
        diagonal[-1] = b[-2] / dx
        return diags(
            (inferior, diagonal, superior),
            offsets=(-1, 0, 1),
            shape=(n, n),
            format="csc",
        )

    def preparar_avancador(self, forca_faces, dx, dt):
        """Fatora uma etapa de Crank--Nicolson para força constante no passo."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt deve ser positivo e finito")
        gerador = self.operador(forca_faces, dx)
        n = gerador.shape[0]
        I = eye(n, format="csc")
        esquerda = I - 0.5 * dt * gerador
        direita = I + 0.5 * dt * gerador
        resolver = factorized(esquerda)

        def avancar(p):
            return np.asarray(resolver(direita @ np.asarray(p, dtype=float)))

        return avancar

    def evolucao(
        self,
        dt: float,
        p0: np.ndarray,
        N_max: int,
        espaco: np.ndarray,
        salvar_distribuicao: bool = False,
        tau_resposta: float | None = None,
    ):
        """Evolui a densidade em passos ``dt`` e retorna histórico e momentos.

        Quando ``tau_resposta`` é informado, cada passo é subdividido para
        terminar exatamente nos instantes de chaveamento ``k*tau``. Para
        preservar compatibilidade com a chamada antiga do notebook, a função
        de força pode também chavear-se por conta própria.
        """
        x, dx = self.validar_malha(espaco)
        p = np.asarray(p0, dtype=float).copy()
        if p.shape != x.shape or N_max < 1 or dt <= 0:
            raise ValueError("p0 deve acompanhar a malha e N_max/dt ser positivos")
        massa0 = float(np.sum(p) * dx)
        if massa0 <= 0 or not np.isfinite(massa0):
            raise ValueError("p0 deve ter massa positiva e finita")
        p /= massa0
        tempos = np.arange(N_max, dtype=float) * dt
        historico = np.empty((N_max, x.size), dtype=float) if salvar_distribuicao else None
        medias = np.empty(N_max, dtype=float)
        variancias = np.empty(N_max, dtype=float)
        faces = np.concatenate(([x[0] - dx / 2], (x[:-1] + x[1:]) / 2,
                                [x[-1] + dx / 2]))
        cache = {}

        for n in range(N_max):
            medias[n], variancias[n] = self.calcular_estatistica(p, x)
            if historico is not None:
                historico[n] = p
            if n == N_max - 1:
                break
            t0 = n * dt
            t1 = (n + 1) * dt
            limites = [t0]
            if tau_resposta is not None:
                if tau_resposta <= 0:
                    raise ValueError("tau_resposta deve ser positivo")
                k0 = int(np.floor(t0 / tau_resposta)) + 1
                while k0 * tau_resposta < t1 - 1e-13 * max(1.0, abs(t1)):
                    limites.append(k0 * tau_resposta)
                    k0 += 1
            limites.append(t1)
            for ta, tb in zip(limites[:-1], limites[1:]):
                tm = 0.5 * (ta + tb)
                Ff = self.F(faces, tm)
                # Reutiliza a fatoração quando a força permanece igual
                # (por exemplo, ao longo de uma meia fase da onda quadrada).
                chave = (tb - ta, Ff.tobytes())
                avancar = cache.get(chave)
                if avancar is None:
                    avancar = self.preparar_avancador(Ff, dx, tb - ta)
                    cache[chave] = avancar
                p = avancar(p)

        return historico, medias, variancias


# Mantém o nome usado no notebook antigo enquanto o código migra para a API nova.
flock_plank_crank = FokkerPlanck1D
