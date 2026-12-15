"""Helpers for identifying experiment runs in terminal output."""

from pprint import pformat


def imprimir_parametros_experimento(titulo, parametros):
    """Print the chosen settings and derived quantities for an experiment."""
    print(f"\n=== {titulo} ===")
    for nome, valor in parametros.items():
        print(f"{nome}: {pformat(valor, compact=True)}")
