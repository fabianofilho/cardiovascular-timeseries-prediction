"""Painel do SIM da v2 (scripts/v2_painel_sim.py), com dados falsos, sem download."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import v2_painel_sim as ps  # noqa: E402


def test_causa_por_faixa_de_cid():
    assert ps.causa("I219") == "isquemica"
    assert ps.causa("I20") == "isquemica"
    assert ps.causa("I259") == "isquemica"
    assert ps.causa("I640") == "cerebrovascular"
    assert ps.causa("I509") == "insuf_cardiaca"
    assert ps.causa("I10") == "hipertensiva"
    assert ps.causa("I150") == "hipertensiva"
    for fora in ("I26", "I499", "I51", "I16", "I70", "J189", "R99", "", "nan"):
        assert ps.causa(fora) is None, fora


def test_idade_do_sim():
    assert ps.idade_anos("459") == 59
    assert ps.idade_anos("460") == 60
    assert ps.idade_anos("479") == 79
    assert ps.idade_anos("480") == 80
    assert ps.idade_anos("502") == 102
    assert ps.idade_anos("215") == 0
    assert ps.idade_anos("011") == 0
    for ign in ("999", "", None, "4X0"):
        assert np.isnan(ps.idade_anos(ign))
    assert [ps.faixa(a) for a in (0, 59, 60, 79, 80, 102)] == ["<60", "<60", "60-79", "60-79", "80+", "80+"]
    assert ps.faixa(np.nan) is None


def _dbc_falso(ano=2020):
    return pd.DataFrame({
        "CAUSABAS": ["I219", "I64", "I509", "I10", "J189", "I219", "I219", "I219"],
        "DTOBITO": [f"1501{ano}", f"2002{ano}", f"0103{ano}", f"3112{ano}", f"0101{ano}",
                    "xx", f"0101{ano - 1}", f"1001{ano}"],
        "SEXO": ["1", "2", "0", "1", "2", "1", "1", "2"],
        "IDADE": ["455", "481", "470", "999", "430", "460", "460", "520"],
    })


def test_reduz_filtra_causa_data_e_conta():
    red, c = ps.reduz(_dbc_falso(), "SP", 2020)
    assert c == {"linhas_arquivo": 8, "obitos_4causas": 7, "data_invalida": 1, "ano_diferente": 1,
                 "sexo_ignorado": 1, "idade_ignorada": 1}
    assert list(red["causa"]) == ["isquemica", "cerebrovascular", "insuf_cardiaca", "hipertensiva", "isquemica"]
    assert list(red["mes"]) == [1, 2, 3, 12, 1]
    assert list(red["faixa"].fillna("?")) == ["<60", "80+", "60-79", "?", "80+"]


def _pop(ufs=("SP",), anos=(2020,)):
    linhas = []
    for uf in ufs:
        for ano in anos:
            for s, base in (("M", 1000), ("F", 1100)):
                partes = {"<60": base * 8, "60-79": base, "80+": base // 10}
                for f, v in partes.items():
                    linhas.append((ano, 35, uf, s, f, v))
                linhas.append((ano, 35, uf, s, "total", sum(partes.values())))
    return pd.DataFrame(linhas, columns=["ano", "cod_uf", "uf", "sexo", "faixa", "populacao"])


def test_denominadores_somam_sexos():
    d = ps.denominadores(_pop()).set_index("estrato")["populacao"]
    assert d["sexo_M"] == 9100 and d["sexo_F"] == 10010
    assert d["total"] == 19110
    assert d["faixa_<60"] == 16800 and d["faixa_60-79"] == 2100 and d["faixa_80+"] == 210
    assert d["faixa_<60"] + d["faixa_60-79"] + d["faixa_80+"] == d["total"]


def test_painel_grade_completa_zeros_e_taxa():
    red, _ = ps.reduz(_dbc_falso(), "SP", 2020)
    painel = ps.monta_painel(red, _pop(), ufs=["SP"], anos=[2020])
    assert len(painel) == 4 * 6 * 12
    assert ps.confere_painel(painel, ufs=["SP"], anos=[2020]) == []
    v = painel.set_index(["causa", "estrato", "date"])
    assert v.loc[("isquemica", "total", "2020-01-01"), "obitos"] == 2
    assert v.loc[("isquemica", "sexo_M", "2020-01-01"), "obitos"] == 1
    assert v.loc[("isquemica", "faixa_80+", "2020-01-01"), "obitos"] == 1
    assert v.loc[("isquemica", "total", "2020-02-01"), "obitos"] == 0
    # sexo ignorado (IC) entra no total e na faixa, nao no sexo
    assert v.loc[("insuf_cardiaca", "total", "2020-03-01"), "obitos"] == 1
    assert v.loc[("insuf_cardiaca", "sexo_M", "2020-03-01"), "obitos"] == 0
    assert v.loc[("insuf_cardiaca", "sexo_F", "2020-03-01"), "obitos"] == 0
    assert v.loc[("insuf_cardiaca", "faixa_60-79", "2020-03-01"), "obitos"] == 1
    # idade ignorada (hipertensiva) entra no total e no sexo, nao na faixa
    assert v.loc[("hipertensiva", "sexo_M", "2020-12-01"), "obitos"] == 1
    assert v.loc[("hipertensiva", ["faixa_<60", "faixa_60-79", "faixa_80+"], "2020-12-01"), "obitos"].sum() == 0
    t = v.loc[("isquemica", "total", "2020-01-01")]
    assert t["populacao"] == 19110
    assert t["taxa_100mil"] == pytest.approx(2 / 19110 * 1e5, rel=1e-6)


def test_confere_painel_acusa_lacuna_e_soma():
    red, _ = ps.reduz(_dbc_falso(), "SP", 2020)
    painel = ps.monta_painel(red, _pop(), ufs=["SP"], anos=[2020])
    assert any("linhas" in e for e in ps.confere_painel(painel.iloc[1:], ufs=["SP"], anos=[2020]))
    ruim = painel.copy()
    ruim.loc[(ruim["estrato"] == "sexo_M") & (ruim["causa"] == "isquemica"), "obitos"] += 5
    assert any("M + F" in e for e in ps.confere_painel(ruim, ufs=["SP"], anos=[2020]))


def test_manifesto_incompleto_e_detectado():
    m = {f"{u}-{a}": {"ok": True} for u in ps.UFS for a in ps.ANOS}
    assert ps.manifesto_faltando(m) == []
    m["RR-2011"] = {"ok": False, "erro": "timed out"}
    del m["AC-2023"]
    assert ps.manifesto_faltando(m) == ["AC-2023", "RR-2011"]


def test_painel_versionado_passa_na_conferencia():
    caminho = RAIZ / ps.SAIDA
    if not caminho.exists():
        pytest.skip("painel ainda nao gerado")
    painel = pd.read_csv(caminho)
    assert painel.groupby(["uf", "causa", "estrato"]).ngroups == 27 * 4 * 6
    assert ps.confere_painel(painel) == []
