"""Análises estatísticas compartilhadas pelos experimentos."""

import numpy as np


def ajustar_reta(x, y):
    """Retorna inclinação e intercepto do ajuste linear ``y = m*x + b``."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.size < 2:
        raise ValueError("x e y devem ser vetores de mesmo tamanho com ao menos 2 pontos")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("x e y devem conter apenas valores finitos")
    if np.all(x == x[0]):
        raise ValueError("x deve conter ao menos dois valores distintos")
    inclinacao, intercepto = np.polyfit(x, y, deg=1)
    return float(inclinacao), float(intercepto)


def ajustar_velocidade(tempos, medias, fracao_transiente=0.5):
    """Ajusta o drift na porção final dos dados e devolve ``(m, b)``."""
    if not 0 <= fracao_transiente < 1:
        raise ValueError("fracao_transiente deve estar no intervalo [0, 1)")
    tempos = np.asarray(tempos, dtype=float)
    medias = np.asarray(medias, dtype=float)
    if tempos.ndim != 1 or medias.shape != tempos.shape or tempos.size < 2:
        raise ValueError("tempos e medias devem ser vetores de mesmo tamanho")
    inicio = int(fracao_transiente * tempos.size)
    if tempos.size - inicio < 2:
        raise ValueError("a janela de ajuste deve conter ao menos dois pontos")
    return ajustar_reta(tempos[inicio:], medias[inicio:])
