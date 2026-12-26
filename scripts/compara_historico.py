#!/usr/bin/env python3
"""Historico curto contra longo, pareado previsao a previsao (Tabela 3 do paper_abc).

A Tabela 3 original comparava as 186 previsoes da rodada 2019-2023 com as 201 da rodada
2010-2023 que caem nos mesmos meses-alvo. As 15 a mais vem de origens que a rodada curta nao
tem. Aqui entram so os pares com a mesma origem e o mesmo horizonte, com IC95% por bootstrap
de janelas inteiras e Diebold-Mariano por horizonte, as mesmas funcoes das outras tabelas.

O CSV da rodada curta nao grava janela nem horizonte. `run_backtest`, no commit que o criou
(0a95a51), grava cada janela inteira, em ordem de data, e pula inteira a janela que falha:
a posicao dentro de cada bloco de 6 linhas e o horizonte. `reconstroi_janelas` confere isso.

    PYTHONPATH=src python scripts/compara_historico.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_paper_assets import B, RES, SEED, TOP3, bootstrap_janelas, dm_test, ic, matriz, smape_vec

CURTA = RES / "benchmark_sim_real_sp_2019_2023_predictions.csv"
LONGA = RES / "benchmark_sim_real_sp_2010_2023_predictions.csv"
SAIDA = RES / "revisao" / "historico_pareado.json"
INICIO_CURTA = pd.Timestamp("2019-01-01")
H = 6


def meses(data: pd.Series) -> pd.Series:
    return data.dt.year * 12 + data.dt.month


def reconstroi_janelas(df: pd.DataFrame, h: int = H) -> pd.DataFrame:
    """Acrescenta horizonte e origem ao CSV antigo, e falha se a ordem nao for a esperada."""
    df = df.copy()
    pos = df.groupby("model").cumcount()
    df["horizon"] = pos % h + 1
    df["origem"] = meses(df.date) - df.horizon
    for modelo, g in df.groupby("model"):
        if len(g) % h:
            raise ValueError(f"{modelo}: {len(g)} linhas nao formam janelas de {h}")
        origens = g.origem.to_numpy().reshape(-1, h)
        if not (origens == origens[:, :1]).all():
            raise ValueError(f"{modelo}: datas nao consecutivas dentro de uma janela")
        if not (np.diff(origens[:, 0]) == 1).all():
            raise ValueError(f"{modelo}: origens nao avancam de um em um mes")
    return df


def pareia(curta: pd.DataFrame, longa: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """As duas rodadas nas mesmas chaves (modelo, origem, horizonte), na mesma ordem."""
    chave = ["model", "origem", "horizon"]
    longa = longa.assign(origem=meses(longa.date) - longa.horizon)
    c = curta[curta.model.isin(TOP3)].assign(window=lambda d: d.origem).sort_values(chave)
    n = longa.merge(c[chave], on=chave).assign(window=lambda d: d.origem).sort_values(chave)
    if len(n) != len(c):
        raise ValueError(f"pareamento incompleto: {len(c)} curtas, {len(n)} longas")
    if not np.allclose(c.y_true.to_numpy(), n.y_true.to_numpy()):
        raise ValueError("y_true difere entre as rodadas")
    return c, n


def compara(c: pd.DataFrame, n: pd.DataFrame) -> dict:
    sm_c, sm_n, ae_c, ae_n = {}, {}, {}, {}
    for m in TOP3:
        for df, sm, ae in ((c, sm_c, ae_c), (n, sm_n, ae_n)):
            yt, yp = matriz(df, m)
            sm[m], ae[m] = smape_vec(yt, yp), np.abs(yp - yt)
    nw = len(sm_c[TOP3[0]])
    boot_c, boot_n = bootstrap_janelas(sm_c, nw), bootstrap_janelas(sm_n, nw)
    saida = {}
    for m in TOP3:
        bd = boot_c[m] - boot_n[m]
        lo, hi = ic(bd)
        ps = [dm_test(ae_c[m][:, h] - ae_n[m][:, h], h + 1)[1] for h in range(H)]
        nsig = int(np.sum(np.array(ps) < 0.05))
        saida[m] = {
            "smape_curta": float(sm_c[m].mean()), "smape_longa": float(sm_n[m].mean()),
            "ganho": float(sm_c[m].mean() - sm_n[m].mean()), "ic_low": lo, "ic_high": hi,
            "p_boot": float(min(2 * min((bd >= 0).mean(), (bd <= 0).mean()), 1.0)),
            "dm_p": ps, "dm_sig": nsig,
            "veredito": ("established" if lo > 0 and nsig >= 3
                         else "suggestive" if lo > 0 else "not distinguishable"),
            "n": int(sm_c[m].size), "n_janelas": nw,
        }
    return saida


def main() -> int:
    curta = reconstroi_janelas(pd.read_csv(CURTA, parse_dates=["date"]))
    longa = pd.read_csv(LONGA, parse_dates=["date"])
    c, n = pareia(curta, longa)
    treino = c.origem - (INICIO_CURTA.year * 12 + INICIO_CURTA.month) + 1
    meta = {
        "gerado_por": "scripts/compara_historico.py", "B": B, "seed": SEED,
        "treino_curta": [int(treino.min()), int(treino.max())],
        "treino_longa": [int(treino.min()) + 108, int(treino.max()) + 108],
        "alvo": [str(c.date.min().date()), str(c.date.max().date())],
    }
    r = compara(c, n)
    SAIDA.write_text(json.dumps({"_meta": meta, "modelos": r}, indent=2) + "\n", encoding="utf-8")
    print(meta)
    for m, d in r.items():
        print(f"{m:8s} {d['smape_curta']:.2f} {d['smape_longa']:.2f} ganho {d['ganho']:.2f} "
              f"[{d['ic_low']:.3f}, {d['ic_high']:.3f}] p={d['p_boot']:.4f} DM {d['dm_sig']}/6 "
              f"{d['veredito']} n={d['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
