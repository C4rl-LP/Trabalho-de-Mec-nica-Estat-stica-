"""Parâmetros e conversões entre unidades adimensionais e físicas."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ParametrosAdimensionais:
    """Conjunto de parâmetros positivos na ordem usada nos experimentos."""

    tau_star: float = 0.1
    a_star: float = 0.9479104
    V0_star: float = 2.81248725
    sigma_star: float = 0.02009179

    def __post_init__(self):
        valores = (self.tau_star, self.a_star, self.V0_star, self.sigma_star)
        if not all(math.isfinite(v) and v > 0 for v in valores):
            raise ValueError("os parâmetros adimensionais devem ser positivos e finitos")
        if self.a_star >= 1:
            raise ValueError("a_star deve ser menor que 1")

    def para_fisicos(self, *, L=2.0, g=1.0):
        """Converte o conjunto para ``tau, a, V0, sigma`` físicos."""
        return converter_parametros_adimensionais(
            self.tau_star,
            self.a_star,
            self.V0_star,
            self.sigma_star,
            L=L,
            g=g,
        )


def converter_parametros_adimensionais(
    tau_star, a_star, V0_star, sigma_star, *, L=2.0, g=1.0
):
    """Converte ``(tau*, a*, V0*, sigma*)`` para unidades físicas."""
    valores = (tau_star, a_star, V0_star, sigma_star, L, g)
    if not all(math.isfinite(v) and v > 0 for v in valores):
        raise ValueError("parâmetros, L e g devem ser positivos e finitos")
    if a_star >= 1:
        raise ValueError("a_star deve ser menor que 1")
    return {
        "tau": tau_star * L**2 / g**2,
        "a": a_star * L,
        "V0": V0_star * g**2,
        "sigma": sigma_star * L,
    }


PARAMETROS_REFERENCIA = ParametrosAdimensionais()
