#!/usr/bin/env python3
"""Falsos positivos da regra antiga e da nova com cinco modelos de mesma acuracia.

Erro de cada modelo = parte comum do mes + parte do modelo no mes (as duas AR(1)) + ruido. O mes
de teste e o mesmo em janelas vizinhas, entao ha dependencia mesmo com autocorrelacao zero. Toda
diferenca apontada e falsa. Grava results/revisao/simulacao_criterio.json.

    PYTHONPATH=src python scripts/simula_criterio.py
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

from cv_timeseries.uncertainty import ewc_teste, holm, sortear_janelas

SAIDA = Path(__file__).resolve().parents[1] / "results/revisao/simulacao_criterio.json"
H, SEED, B, REPS, NIVEL = 6, 20260817, 5_000, 2_000, 7_000.0
# janelas, modelos, nu: os pares dos cinco modelos e a comparacao de historico (tres contrastes)
CENARIOS = [(103, 5, 6), (31, 3, 3)]


def ar1(rng, phi: float, k: int, n: int) -> np.ndarray:
    x = rng.standard_normal((k, n))
    z = x.copy()
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + np.sqrt(1 - phi**2) * z[:, t]
    return x


def dm_significativos(d: np.ndarray) -> np.ndarray:
    n, conta = len(d), np.zeros(d.shape[2], int)
    for h in range(1, H + 1):
        x = d[:, h - 1]
        c = x - x.mean(axis=0)
        var = (c**2).sum(axis=0) / n + sum(2 * (c[k:] * c[:-k]).sum(axis=0) / n for k in range(1, h))
        with np.errstate(invalid="ignore"):
            t = x.mean(axis=0) / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
            conta += np.where(var > 0, 2 * stats.t.sf(np.abs(t), n - 1) < 0.05, False)
    return conta


def roda(args) -> dict:
    n, k, nu, phi = args
    rng = np.random.default_rng([SEED, n, int(phi * 100)])
    pares = np.array(list(combinations(range(k), 2)))
    mes = np.arange(n)[:, None] + np.arange(H)
    idx = sortear_janelas(n, B, SEED)
    w = np.zeros((B, n))
    np.add.at(w, (np.arange(B)[:, None], idx), 1.0 / n)
    antiga = nova = ic_solto = 0
    for _ in range(REPS):
        e = 300 * (ar1(rng, phi, 1, n + H - 1)[:, mes] + ar1(rng, phi, k, n + H - 1)[:, mes]
                   + 0.5 * rng.standard_normal((k, n, H)))
        ae = np.abs(e)
        sm = 200 * ae / (2 * NIVEL + e)
        da, ds = ((m[pares[:, 0]] - m[pares[:, 1]]).transpose(1, 2, 0) for m in (ae, sm))
        lo, hi = np.percentile(w @ ds.mean(axis=1), [2.5, 97.5], axis=0)
        fora = (lo > 0) | (hi < 0)
        ic_solto += fora.mean()
        antiga += bool((fora & (dm_significativos(da) >= 3)).any())
        a, s = ewc_teste(da.mean(axis=1), nu), ewc_teste(ds.mean(axis=1), nu)
        nova += bool(((holm(np.maximum(a["p"], s["p"])) < 0.05) & (np.sign(a["media"]) == np.sign(s["media"]))).any())
    return {"janelas": n, "modelos": k, "nu": nu, "autocorrelacao": phi, "replicas": REPS,
            "ic_bootstrap_exclui_zero_por_par": ic_solto / REPS, "antiga_ao_menos_uma": antiga / REPS,
            "nova_ao_menos_uma": nova / REPS}


def main() -> None:
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(roda, [(*c, phi) for c in CENARIOS for phi in (0.0, 0.5, 0.8)]))
    SAIDA.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    for r in res:
        print(r)


if __name__ == "__main__":
    main()
