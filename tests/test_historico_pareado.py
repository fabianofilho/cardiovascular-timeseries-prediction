"""Testes da comparacao pareada de historico curto contra longo (Tabela 3 do paper_abc)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))

import compara_historico as ch  # noqa: E402

GRAVADO = json.loads(ch.SAIDA.read_text(encoding="utf-8"))


def _curta():
    return pd.read_csv(ch.CURTA, parse_dates=["date"])


def _pares():
    return ch.pareia(ch.reconstroi_janelas(_curta()), pd.read_csv(ch.LONGA, parse_dates=["date"]))


def test_o_pareamento_usa_as_mesmas_186_previsoes():
    c, n = _pares()
    chave = ["model", "origem", "horizon"]
    assert c[chave].to_numpy().tolist() == n[chave].to_numpy().tolist()
    assert (c.groupby("model").size() == 186).all()
    assert c.groupby("model").origem.nunique().eq(31).all()


def test_a_reconstrucao_acerta_o_horizonte_onde_ele_e_conhecido():
    """Controle: na rodada longa o horizonte esta gravado; sem as colunas, tem que voltar igual."""
    longa = pd.read_csv(ch.LONGA, parse_dates=["date"])
    refeita = ch.reconstroi_janelas(longa.drop(columns=["window", "horizon", "train_end"]))
    assert (refeita.horizon.to_numpy() == longa.horizon.to_numpy()).all()


@pytest.mark.parametrize("estrago", [
    lambda d: d.drop(index=d.index[3]),                       # previsao faltando
    lambda d: d.drop(index=d.index[6:12]),                    # janela inteira faltando
    lambda d: d.sort_values(["model", "date"]).reset_index(drop=True),  # ordem perdida
])
def test_ordem_inesperada_falha(estrago):
    with pytest.raises(ValueError):
        ch.reconstroi_janelas(estrago(_curta()))


def test_o_json_versionado_reproduz():
    novo = ch.compara(*_pares())
    for m, d in GRAVADO["modelos"].items():
        for k in ("smape_curta", "smape_longa", "ganho", "ic_low", "ic_high", "p_boot"):
            assert novo[m][k] == pytest.approx(d[k], abs=1e-9), (m, k)
        assert (novo[m]["dm_sig"], novo[m]["veredito"]) == (d["dm_sig"], d["veredito"])


def test_o_texto_do_abc_diz_o_que_o_json_diz():
    r = GRAVADO["modelos"]
    g, p = [d["ganho"] for d in r.values()], [d["p_boot"] for d in r.values()]
    faixa = f"{min(g):.2f} to {max(g):.2f}"
    ms = " ".join((RAIZ / "paper_abc/manuscript.tex").read_text(encoding="utf-8").split())
    carta = " ".join((RAIZ / "paper_abc/cover_letter_abc.tex").read_text(encoding="utf-8").split())
    assert ms.count(faixa) == 2 and carta.count(faixa) == 1
    assert f"from {min(p):.3f} to {max(p):.3f})" in ms
    assert f"{r['timesfm']['ganho']:.2f} points higher with 24 to 54 months" in ms
    assert [m for m, d in r.items() if d["ic_low"] <= 0] == ["prophet"]
    assert all(d["veredito"] != "established" for d in r.values())
    for texto in (ms, carta):
        for velho in ("1.23 to 1.71", "ten times", "insensitive"):
            assert velho not in texto
