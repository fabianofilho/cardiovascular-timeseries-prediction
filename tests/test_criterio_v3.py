"""Teste para janelas sobrepostas e correcao de Holm."""
import numpy as np
import pytest
from scipy import stats

from cv_timeseries.uncertainty import ewc_teste, holm


def test_ewc_contra_conta_direta():
    x = np.array([[1.0], [3.0], [2.0], [6.0]])
    c = np.sqrt(2 / 4) * np.cos(np.pi * (np.arange(4) + 0.5) / 4)
    t = 3.0 / np.sqrt((c @ x[:, 0]) ** 2 / 4)
    assert ewc_teste(x, 1)["p"][0] == pytest.approx(2 * stats.t.sf(t, 1))


def test_ewc_segura_o_erro_com_janelas_sobrepostas():
    z = np.random.default_rng(2).standard_normal((108, 20_000))
    x = np.stack([z[i:i + 6].mean(axis=0) for i in range(103)])
    assert (ewc_teste(x)["p"] < 0.05).mean() < 0.07


def test_ewc_recusa_serie_constante_e_nu_invalido():
    for x, nu in ((np.ones((55, 1)), 6), (np.random.default_rng(1).standard_normal((55, 1)), 55)):
        with pytest.raises(ValueError):
            ewc_teste(x, nu)


def test_holm_contra_conta_a_mao():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])
