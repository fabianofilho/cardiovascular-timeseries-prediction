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


# Lógica de agregação de v2_baixa_populacao.py, com DBF falso (sem download).
import pytest  # noqa: E402

import v2_baixa_populacao as baixa  # noqa: E402


def test_faixa_limites():
    assert [baixa.faixa(i) for i in (0, 59, 60, 79, 80)] == ["<60", "<60", "60-79", "60-79", "80+"]


def test_saida_segue_intervalo():
    assert baixa.saida(2010, 2023).name == "populacao_uf_ano_sexo_faixa_2010_2023.csv"
    assert baixa.saida(2015, 2016).name == "populacao_uf_ano_sexo_faixa_2015_2016.csv"


def _registros(ano=2020):
    regs = []
    for mun, pop in (("350010", 10), ("355030", 100), ("330455", 7)):
        for sexo in ("1", "2"):
            for idade in range(81):
                regs.append({"ANO": ano, "COD_MUN": mun, "SEXO": sexo,
                             "IDADE": f"{idade:03d}", "POP": pop})
    return regs


def test_agrega_soma_por_uf_sexo_faixa(monkeypatch, tmp_path):
    monkeypatch.setattr(baixa, "DBF", lambda _p: _registros())
    out = baixa.agrega(tmp_path / "x.dbf", 2020)
    v = out.set_index(["uf", "sexo", "faixa"])["populacao"]
    # SP: dois municipios (10 + 100) por idade; RJ: um (7)
    assert v[("SP", "F", "<60")] == 110 * 60
    assert v[("SP", "F", "60-79")] == 110 * 20
    assert v[("SP", "M", "80+")] == 110
    assert v[("SP", "M", "total")] == 110 * 81
    assert v[("RJ", "F", "total")] == 7 * 81
    assert set(out["cod_uf"]) == {33, 35}
    assert len(out) == 2 * 2 * 4


def test_agrega_recusa_ano_errado(monkeypatch, tmp_path):
    monkeypatch.setattr(baixa, "DBF", lambda _p: _registros(2019))
    with pytest.raises(ValueError, match="ANO"):
        baixa.agrega(tmp_path / "x.dbf", 2020)
