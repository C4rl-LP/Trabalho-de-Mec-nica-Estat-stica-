"""Modelos e ferramentas para simulações de motores brownianos."""

from .analise import ajustar_reta, ajustar_velocidade
from .fokker_planck import FokkerPlanck1D, flock_plank_crank
from .fokker_planck_motor import simular_fokker_planck
from .otimizacao import (
    calcular_velocidade_drift,
    otimizar_motor,
    velocidade_fokker_planck,
    velocidade_para_tau_lote,
)
from .parametros import (
    PARAMETROS_REFERENCIA,
    ParametrosAdimensionais,
    converter_parametros_adimensionais,
)
from .potencial_e_forca import (
    Fourie_atenuacao_da_serra,
    SerraFourierAtenuada,
    alpha_gaussiana,
    funcao_resposta,
)
from .rampa import experimento_rampa_inclinada
from .relatorios import imprimir_parametros_experimento
from .solver import langevin

__all__ = [
    "ajustar_reta",
    "ajustar_velocidade",
    "FokkerPlanck1D",
    "flock_plank_crank",
    "simular_fokker_planck",
    "calcular_velocidade_drift",
    "otimizar_motor",
    "velocidade_fokker_planck",
    "velocidade_para_tau_lote",
    "PARAMETROS_REFERENCIA",
    "ParametrosAdimensionais",
    "converter_parametros_adimensionais",
    "Fourie_atenuacao_da_serra",
    "SerraFourierAtenuada",
    "alpha_gaussiana",
    "funcao_resposta",
    "experimento_rampa_inclinada",
    "imprimir_parametros_experimento",
    "langevin",
]
