import numpy as np
import unittest

from motores_brownianos.analise import ajustar_reta, ajustar_velocidade
from motores_brownianos.fokker_planck import FokkerPlanck1D
from motores_brownianos.fokker_planck_motor import simular_fokker_planck
from motores_brownianos.parametros import (
    ParametrosAdimensionais,
    converter_parametros_adimensionais,
)
from motores_brownianos.potencial_e_forca import (
    Fourie_atenuacao_da_serra,
    SerraFourierAtenuada,
)
from motores_brownianos.solver import langevin


class TestMotoresBrownianos(unittest.TestCase):
    def test_conversao_adimensional_para_fisica(self):
        fisicos = converter_parametros_adimensionais(
            0.1, 0.8, 2.0, 0.03, L=2.0, g=1.0
        )
        esperado = {"tau": 0.4, "a": 1.6, "V0": 2.0, "sigma": 0.06}
        for nome, valor in esperado.items():
            self.assertAlmostEqual(fisicos[nome], valor)


    def test_parametro_a_deve_ser_estritamente_menor_que_um(self):
        with self.assertRaisesRegex(ValueError, "menor que 1"):
            ParametrosAdimensionais(a_star=1.0)


    def test_ajuste_linear_e_velocidade_tardia(self):
        t = np.arange(10, dtype=float)
        y = -2.5 * t + 0.75
        np.testing.assert_allclose(ajustar_reta(t, y), (-2.5, 0.75))
        np.testing.assert_allclose(
            ajustar_velocidade(t, y, fracao_transiente=0.5), (-2.5, 0.75)
        )


    def test_fokker_planck_conserva_massa_para_difusao_livre(self):
        x = np.linspace(-5.0, 5.0, 101)
        dx = x[1] - x[0]
        p0 = np.exp(-0.5 * x**2)
        p0 /= np.sum(p0) * dx
        solver = FokkerPlanck1D(
            g=1.0, F=lambda posicoes, tempo: np.zeros_like(posicoes)
        )

        distribuicoes, medias, variancias = solver.evolucao(
            dt=0.001,
            p0=p0,
            N_max=3,
            espaco=x,
            salvar_distribuicao=True,
            indices_distribuicao=[0, 1, 2],
        )

        massas = np.sum(distribuicoes, axis=1) * dx
        self.assertTrue(np.allclose(massas, 1.0, atol=1e-12))
        self.assertTrue(np.all(np.isfinite(medias)))
        self.assertTrue(np.all(np.isfinite(variancias)))


    def test_import_compatibilidade_utils_coisa(self):
        from utils_coisa.solver import langevin as solver_legado

        self.assertIs(solver_legado, langevin)

    def test_aliases_legados_do_potencial(self):
        self.assertIs(Fourie_atenuacao_da_serra, SerraFourierAtenuada)
        serra = SerraFourierAtenuada(lambda n: 1.0, a=0.8, L=2.0, V_0=1.0)
        x = np.linspace(0.0, 2.0, 9)
        np.testing.assert_allclose(serra.forca_orginial(x), serra.forca_original(x))
        np.testing.assert_allclose(
            serra.forca_fourrier_calc(x, parada="N_stop", N_stop=3),
            serra.forca_fourier_calc(x, parada="N_stop", N_stop=3),
        )

    def test_simulacao_fokker_planck_motor_preserva_massa(self):
        resultado = simular_fokker_planck(
            tau_star=0.1,
            a_star=0.8,
            V0_star=0.01,
            sigma_star=0.02,
            x_min_star=-5.0,
            x_max_star=5.0,
            dx_star=0.1,
            passos_por_meia_fase=2,
            n_ciclos=1,
            n_modos=3,
            guardar_a_cada_meias_fases=1,
            avisar_bordas=False,
        )
        self.assertTrue(np.allclose(resultado["massas"], 1.0, atol=1e-10))

    def test_sinal_de_drift_para_derivada_de_potencial_negativa(self):
        dinamica = langevin(
            dt=0.01,
            tau_resposta=1.0,
            g=0.0,
            N_pontos=4,
            vderivada=lambda x: -np.ones_like(x),
            funcao_resposta=lambda passo: 1.0,
        )
        _, medias, _ = dinamica.resolver_ate_n_estatisticas(N=10, x0=0.0)
        self.assertGreater(medias[-1], 0.0)


if __name__ == "__main__":
    unittest.main()
