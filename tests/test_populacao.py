"""Conferencia do CSV de denominadores da v2 (scripts/v2_confere_populacao.py)."""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from v2_confere_populacao import CSV, confere  # noqa: E402


def _df():
    return pd.read_csv(RAIZ / CSV)


def test_csv_versionado_passa_na_conferencia():
    df = _df()
    assert len(df) == 27 * 14 * 2 * 4
    assert confere(df) == []


def test_conferencia_acusa_lacuna_e_soma_errada():
    df = _df()
    sem_linha = df.drop(df.index[0])
    assert any("faltando" in e for e in confere(sem_linha))
    soma_errada = df.copy()
    soma_errada.loc[soma_errada["faixa"] == "80+", "populacao"] += 1
    assert any("soma das faixas" in e for e in confere(soma_errada))
