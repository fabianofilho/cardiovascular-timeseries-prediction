#!/usr/bin/env python3
"""Comparacoes do artigo com teste para janelas sobrepostas (EWC) e correcao de Holm.

Le as previsoes ja gravadas e nao reajusta modelo nenhum. Grava results/revisao/criterio_v3.json,
com a regra antiga (bootstrap de janelas soltas e Diebold-Mariano) ao lado da nova, e as tabelas e
figuras da versao da Annals em paper_annals/. Rodar da raiz:

    PYTHONPATH=src:scripts python scripts/criterio_v3.py
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import compara_historico as ch
from analisa_covid import RECORTES
from build_paper_assets import ROOT
from cv_timeseries.uncertainty import (
    bootstrap_metrica, dm_test, ewc_teste, holm, ic_percentil, p_bicaudal, sortear_janelas,
)

RES, ANNALS, ABC = ROOT / "results", ROOT / "paper_annals", ROOT / "paper_abc/tables"
B, SEED, H, ALPHA = 10_000, 20260817, 6, 0.05
MODELOS = ["prophet", "sarima", "timesfm", "catboost", "xgboost"]
NOME = {"prophet": "Prophet", "sarima": "SARIMA", "timesfm": "TimesFM", "catboost": "CatBoost",
        "xgboost": "XGBoost", "snaive": "Seasonal naive", "snaive_drift": "Seasonal naive + drift",
        "naive": "Naive", "tabpfn": "TabPFN"}
VARIANTES = {"base": "Lags only (as reported)", "roll": "+ rolling window statistics",
             "cal": "+ Fourier calendar terms", "diff12": "Seasonal differencing",
             "full": "Differencing + windows + calendar", "direct": "As above, direct multi-step"}


def carrega(caminho) -> dict[str, dict]:
    df = caminho if isinstance(caminho, pd.DataFrame) else pd.read_csv(RES / caminho, parse_dates=["date"])
    saida = {}
    for m, g in df.groupby("model"):
        g = g.sort_values(["window", "horizon"])
        n = g.window.nunique()
        if len(g) != n * H:
            raise ValueError(f"{m}: {len(g)} previsoes nao formam {n} janelas de {H}")
        y, f = (g[c].to_numpy().reshape(n, H) for c in ("y_true", "y_pred"))
        ae = np.abs(f - y)
        saida[m] = {"y": y, "data": g.date.to_numpy().reshape(n, H), "ae": ae,
                    "sm": 200.0 * ae / (np.abs(y) + np.abs(f))}
    return saida


def familia(pares: list[tuple[str, dict, dict]], nu: int = 6) -> dict[str, dict]:
    """Regra nova na familia inteira, com a antiga ao lado. Diferenca = primeiro menos segundo."""
    for nome, a, b in pares:
        if not (np.allclose(a["y"], b["y"]) and (a["data"] == b["data"]).all()):
            raise ValueError(f"{nome}: janelas diferentes")
    dif = {k: np.column_stack([(a[k] - b[k]).mean(axis=1) for _, a, b in pares]) for k in ("sm", "ae")}
    s, m = ewc_teste(dif["sm"], nu), ewc_teste(dif["ae"], nu)
    p_h, p_s, p_m = holm(np.maximum(s["p"], m["p"])), holm(s["p"]), holm(m["p"])
    idx = sortear_janelas(len(dif["sm"]), B, SEED)
    saida = {}
    for i, (nome, a, b) in enumerate(pares):
        mesmo = np.sign(s["media"][i]) == np.sign(m["media"][i])
        so_uma = (p_s[i] < ALPHA) != (p_m[i] < ALPHA) or (max(p_s[i], p_m[i]) < ALPHA and not mesmo)
        boot = bootstrap_metrica(a["sm"], idx) - bootstrap_metrica(b["sm"], idx)
        lo, hi = ic_percentil(boot)
        n_dm = sum(dm_test(a["ae"][:, h] - b["ae"][:, h], h + 1)[1] < ALPHA for h in range(H))
        saida[nome] = {
            "dif": float(s["media"][i]), "low": float(s["low"][i]), "high": float(s["high"][i]),
            "p_smape": float(s["p"][i]), "p_mae": float(m["p"][i]), "p_holm": float(p_h[i]),
            "veredito": "established" if p_h[i] < ALPHA and mesmo else "discordant" if so_uma else "not established",
            "antiga": {"low": lo, "high": hi, "p_boot": p_bicaudal(boot), "dm_sig": int(n_dm),
                       "atendida": bool((lo > 0 or hi < 0) and n_dm >= 3)}}
    return saida


def calcula() -> dict:
    X = {m: v for m, v in carrega("benchmark_sim_real_sp_2010_2023_predictions.csv").items() if m in MODELOS}
    N = carrega("benchmark_baselines_2010_2023_predictions.csv")
    S = carrega("benchmark_slide60_2010_2023_predictions.csv")
    T = {**carrega("benchmark_exog_temp_climatology_predictions.csv"), **carrega("revisao/prophet_exog_predictions.csv")}
    V, P = carrega("revisao/variants_predictions.csv"), carrega("revisao/tabpfn_predictions.csv")["tabpfn"]
    curta, longa = ch.pareia(ch.reconstroi_janelas(pd.read_csv(ch.CURTA, parse_dates=["date"])),
                             pd.read_csv(ch.LONGA, parse_dates=["date"]))
    C, L = carrega(curta), carrega(longa)
    nivel = {}
    for m, d in {**X, **N}.items():
        r = ewc_teste(d["sm"].mean(axis=1)[:, None])
        nivel[m] = {"smape": float(r["media"][0]), "low": float(r["low"][0]), "high": float(r["high"][0])}
    covid = {}
    for nome, faixa in RECORTES.items():
        fica = np.ones(len(X["prophet"]["y"]), bool)
        if faixa:
            ini, fim = (pd.Timestamp(f"{f}-01") for f in faixa)
            fica = ~((X["prophet"]["data"] >= ini) & (X["prophet"]["data"] <= fim)).any(axis=1)
        sub = {m: {k: v[fica] for k, v in X[m].items()} for m in MODELOS[:3]}
        covid[nome] = {"janelas": int(fica.sum()), "pares": familia(
            [(f"{a}_{b}", sub[a], sub[b]) for a, b in combinations(MODELOS[:3], 2)])}
    return {
        "_meta": {"regra": "EWC (nu cossenos), p do par = maior entre sMAPE e MAE, Holm por familia, mesmo sinal",
                  "nu": 6, "nu_historico": 3, "alpha": ALPHA, "bootstrap_antigo": {"B": B, "seed": SEED}},
        "nivel": nivel,
        "modelos": familia([(f"{a}_{b}", X[a], X[b]) for a, b in combinations(MODELOS, 2)]),
        "contra_snaive": familia([(m, X[m], N["snaive"]) for m in MODELOS]),
        "historico": familia([(m, C[m], L[m]) for m in ch.TOP3], nu=3),
        "janela60": familia([(m, X[m], S[f"{m}_slide60"]) for m in MODELOS]),
        "temperatura": familia([(m, X[m], T[f"{m}_temp"]) for m in MODELOS if m != "timesfm"]),
        "variantes": familia([(v, V[f"catboost_{v}"], N["snaive"]) for v in VARIANTES]),
        "tabpfn": familia([(m, P, {**X, **N}[m]) for m in ("snaive", "snaive_drift", "catboost", "xgboost")]),
        "covid": covid}


# --------------------------------------------------------------------------- tabelas
def num(x: float, casas: int = 3, sinal: bool = True) -> str:
    return f"{x:+.{casas}f}" if sinal else f"{x:.{casas}f}"


def pv(x: float) -> str:
    return "$<0.001$" if x < 0.001 else f"{x:.3f}"


def ic(r: dict, casas: int = 3) -> str:
    return f"$[{num(r['low'], casas)}, {num(r['high'], casas)}]$"


NOTA = ("95\\% CI and $p$ from a $t$ test for dependent forecasts (equal-weighted cosine estimator, {nu} degrees of "
        "freedom). Holm $p$: larger of the $p$ values for sMAPE and MAE, adjusted for the {n} comparisons of the table{x}.")


def reescreve(nome: str, linhas: dict[str, str], cab: tuple[str, str] | None, nota: tuple[str, str],
              colunas: tuple[str, str] | None = None, siglas: tuple[str, str] = (" DM: Diebold-Mariano test;", "")) -> None:
    """Troca as linhas do tabular do ABC, o cabecalho e a nota. Falha se algo nao for achado."""
    tex = (ABC / f"{nome}.tex").read_text(encoding="utf-8")

    def troca(de: str, para: str) -> None:
        nonlocal tex
        if tex.count(de) != 1:
            raise ValueError(f"{nome}: {tex.count(de)} ocorrencias de {de[:60]!r}")
        tex = tex.replace(de, para)

    for rotulo, nova in linhas.items():
        achadas = [ln for ln in tex.splitlines() if ln.startswith(rotulo + " &")]
        if len(achadas) != 1:
            raise ValueError(f"{nome}: linha {rotulo!r} aparece {len(achadas)} vezes")
        troca(achadas[0], nova)
    for par in (cab, nota, colunas, siglas if siglas[0] in tex else None):
        if par:
            troca(*par)
    tex = re.sub(r"^% gerado por.*", "% gerado por scripts/criterio_v3.py -- nao editar a mao", tex)
    (ANNALS / "tables" / f"{nome}.tex").write_text(tex, encoding="utf-8")


def celulas(nome: str, rotulo: str) -> list[str]:
    ln = next(x for x in (ABC / f"{nome}.tex").read_text(encoding="utf-8").splitlines() if x.startswith(rotulo + " &"))
    return [c.strip().rstrip("\\").strip() for c in ln.split("&")]


def tabelas(d: dict) -> None:
    (ANNALS / "tables").mkdir(exist_ok=True)
    lin = {}
    for m, r in d["nivel"].items():
        c = celulas("tab1_desempenho", NOME[m])
        c[4], c[5] = f"$[{r['low']:.2f}, {r['high']:.2f}]$", f"{r['high'] - r['low']:.2f}"
        lin[NOME[m]] = " & ".join(c) + " \\\\"
    reescreve("tab1_desempenho", lin, None, (
        "95\\% CI, percentile bootstrap over whole windows; Width, its span in pp.",
        "95\\% CI, from a standard error for dependent forecasts (equal-weighted cosine estimator, 6 degrees of freedom); Width, its span in pp."))

    fim = "Holm $p$ \\\\"
    lin = {}
    for a, b in combinations(MODELOS[:3], 2):
        r, rot = d["modelos"][f"{a}_{b}"], f"{NOME[a]} $-$ {NOME[b]}"
        lin[rot] = f"{rot} & ${num(r['dif'])}$ & {ic(r)} & {pv(r['p_smape'])} & {pv(r['p_holm'])} \\\\"
    reescreve("tab2_pares", lin, ("$p$ (bootstrap) & DM cells $p<0.05$ \\\\", "$p$ & " + fim), (
        "Differences computed within each bootstrap replicate on the same windows. DM column: horizons with $p<0.05$ out of six.",
        NOTA.format(nu=6, n="10", x="").replace("comparisons of the table", "pairs of the five models")))

    lin = {}
    for m, r in d["historico"].items():
        c = celulas("tab3_serie", NOME[m])
        lin[NOME[m]] = f"{NOME[m]} & {c[1]} & {c[2]} & {c[3]} & {ic(r)} & {pv(r['p_smape'])} & {pv(r['p_holm'])} \\\\"
    reescreve("tab3_serie", lin, ("DM cells $p<0.05$ \\\\", fim), (
        "Same origins and horizons (31 windows); bootstrap paired by window.",
        "Same origins and horizons (31 windows). " + NOTA.format(nu=3, n="three", x="")))

    lin = {}
    for m, r in d["janela60"].items():
        c = celulas("tab4_janela", NOME[m])
        lin[NOME[m]] = f"{NOME[m]} & {c[1]} & {c[2]} & {c[3]} & {ic(r)} & {pv(r['p_smape'])} & {pv(r['p_holm'])} \\\\"
    reescreve("tab4_janela", lin, ("DM cells $p<0.05$ \\\\", fim), (
        "Bootstrap paired by window.", NOTA.format(nu=6, n="five", x="")))

    lin = {}
    for m, r in d["temperatura"].items():
        c = celulas("tab5_temperatura", NOME[m])
        lin[NOME[m]] = f"{NOME[m]} & {c[1]} & {c[2]} & {c[3]} & {ic(r)} & {pv(r['p_holm'])} & {c[6]} \\\\"
    reescreve("tab5_temperatura", lin, ("DM cells $p<0.05$ & Ceiling", "Holm $p$ & Ceiling"), (
        "Gain is positive when temperature reduces error.",
        "Gain is positive when temperature reduces error. " + NOTA.format(nu=6, n="four", x="").replace("95\\% CI and $p$", "95\\% CI")))

    lin = {}
    for v, r in d["variantes"].items():
        c = celulas("s1_variantes", VARIANTES[v])
        lin[VARIANTES[v]] = " & ".join([*c[:5], ic(r, 2), pv(r["p_holm"])]) + " \\\\"
    reescreve("s1_variantes", lin, ("95\\% CI of $\\Delta$ & DM \\\\", "95\\% CI of $\\Delta$ & " + fim), (
        "with a paired bootstrap 95\\% CI. DM column: horizons with $p<0.05$ out of six.",
        "with a 95\\% CI. " + NOTA.format(nu=6, n="six", x="").replace("95\\% CI and $p$", "95\\% CI")))

    lin = {}
    for rot, k in (("Full test period", "completo"), ("Excluding 2020-03 to 2021-12", "sem_covid_agudo"),
                   ("Excluding 2020-01 to 2022-12", "sem_covid_amplo")):
        pares, c = d["covid"][k]["pares"], celulas("s3_covid", rot)
        if int(c[1]) != d["covid"][k]["janelas"]:
            raise ValueError(f"covid {k}: {c[1]} janelas na tabela, {d['covid'][k]['janelas']} aqui")
        n = sum(r["veredito"] == "established" for r in pares.values())
        lin[rot] = " & ".join([*c[:5], f"{n} of 3", pv(min(r["p_smape"] for r in pares.values()))]) + " \\\\"
    reescreve("s3_covid", lin, ("Pairs separated & Worst DM", "Pairs separated & Lowest $p$"), (
        "Pairs separated: paired comparisons among the three whose interval excludes zero and whose DM test reaches "
        "$p<0.05$ in at least three horizons. Worst DM: the largest count of significant horizons in any pair.",
        "Pairs separated: paired comparisons among the three that meet the rule for an established difference. Lowest $p$: "
        "smallest unadjusted $p$ for sMAPE among the three pairs. After exclusion, the remaining windows were treated as consecutive."))

    # as duas regras lado a lado
    corpo = []
    for titulo, k, rot in (("Between models", "modelos", lambda n: " $-$ ".join(NOME[x] for x in n.split("_"))),
                           ("Against the seasonal naive", "contra_snaive", lambda n: NOME[n]),
                           ("Short $-$ long history (31 windows)", "historico", lambda n: NOME[n]),
                           ("Expanding $-$ last 60 months", "janela60", lambda n: NOME[n]),
                           ("Without $-$ with temperature", "temperatura", lambda n: NOME[n])):
        corpo.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{titulo}}}}} \\\\")
        for n, r in d[k].items():
            a = r["antiga"]
            corpo.append(f"{rot(n)} & ${num(r['dif'])}$ & {ic(a)} & {a['dm_sig']} of 6 & {'yes' if a['atendida'] else 'no'} & "
                         f"{ic(r)} & {pv(r['p_holm'])} \\\\")
    novas = sum(r["veredito"] == "established" for k in ("modelos", "contra_snaive", "historico", "janela60", "temperatura") for r in d[k].values())
    (ANNALS / "tables/s5_regras.tex").write_text(
        "% gerado por scripts/criterio_v3.py -- nao editar a mao\n\\begin{table}[htbp]\n\\centering\n\\footnotesize\n"
        "\\setlength{\\tabcolsep}{3pt}\n\\caption{Paired differences in sMAPE under the initial and the revised decision rules.}\n"
        "\\label{tab:regras}\n\\begin{tabular}{lrcccc" + "r}\n\\toprule\n& & \\multicolumn{3}{c}{Initial rule} & \\multicolumn{2}{c}{Revised rule} \\\\\n"
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-7}\nComparison & Difference (pp) & 95\\% CI & DM cells $p<0.05$ & Met & 95\\% CI & Holm $p$ \\\\\n\\midrule\n"
        + "\n".join(corpo) + "\n\\bottomrule\n\\end{tabular}\n\n\\vspace{0.5em}\n\\begin{minipage}{\\textwidth}\n\\footnotesize\n"
        "Initial rule: percentile bootstrap of whole windows drawn independently, with the interval excluding zero and the DM test below 0.05 in at least "
        "three of six horizons. Revised rule: $t$ test with the equal-weighted cosine estimator (6 degrees of freedom; 3 for the 31 windows), largest $p$ of sMAPE "
        f"and MAE, Holm adjustment within each block. {'No comparison meets' if not novas else f'{novas} comparisons meet'} the revised rule. "
        "CI: confidence interval; DM: Diebold-Mariano test; MAE: mean absolute error; pp: percentage points; sMAPE: symmetric mean absolute percentage error.\\\\\n"
        "Source: Mortality Information System (SIM/DATASUS), S\\~ao Paulo state, 2010 to 2023.\n\\end{minipage}\n\\end{table}\n", encoding="utf-8")


def rasteriza(nome: str) -> None:
    """PNG de 300 dpi ao lado do .tex, para o Word."""
    cores = "\n".join(re.findall(r"^\\definecolor.*", (ROOT / "paper/preamble.tex").read_text(encoding="utf-8"), re.M))
    corpo = (ANNALS / f"figures/{nome}.tex").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "f.tex").write_text(
            "\\documentclass[11pt,border=2pt]{standalone}\n\\usepackage[T1]{fontenc}\n\\usepackage{mathptmx,amssymb,xcolor,pgfplots}\n"
            f"\\pgfplotsset{{compat=1.18}}\n{cores}\n\\begin{{document}}\n{corpo}\n\\end{{document}}\n", encoding="utf-8")
        subprocess.run(["tectonic", "-X", "compile", "f.tex"], cwd=tmp, check=True, capture_output=True)
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", "f.pdf", str(ANNALS / f"figures/{nome}")], cwd=tmp, check=True)


def figuras(d: dict) -> None:
    (ANNALS / "figures").mkdir(exist_ok=True)
    largura = np.mean([d["nivel"][m]["high"] - d["nivel"][m]["low"] for m in MODELOS[:3]])
    for nome, dados, modelos, ajustes in (
        ("fig2_smape_ic", d["nivel"], MODELOS, [("mean interval width: 1.07 pp", f"mean interval width: {largura:.2f} pp")]),
        ("fig6_temperatura", d["temperatura"], [m for m in MODELOS if m != "timesfm"], [])):
        tex = (ROOT / f"paper/figures/{nome}.tex").read_text(encoding="utf-8")
        for m in modelos:
            r = dados[m]
            tex, n = re.subn(rf"(draw=c{m}, line width=2\.0pt, mark=none\] coordinates \{{\()[-\d.]+(,\d\) \()[-\d.]+",
                             lambda g: f"{g[1]}{r['low']:.4f}{g[2]}{r['high']:.4f}", tex)
            if n != 1:
                raise ValueError(f"{nome}: intervalo de {m} trocado {n} vezes")
        for de, para in ajustes:
            if tex.count(de) != 1:
                raise ValueError(f"{nome}: {de!r}")
            tex = tex.replace(de, para)
        lo, hi = min(dados[m]["low"] for m in modelos), max(dados[m]["high"] for m in modelos)
        passo = 0.5 if nome.startswith("fig2") else 0.2
        x0, x1 = np.floor(lo / passo) * passo, np.ceil(hi / passo) * passo
        marcas = ",".join(f"{v:.1f}" for v in np.arange(x0, x1 + passo / 2, passo) + 0.0)
        tex = re.sub(r"xmin=[-\d.]+, xmax=[-\d.]+", f"xmin={x0:.2f}, xmax={x1:.2f}", tex)
        tex = re.sub(r"xtick=\{[^}]*\}", f"xtick={{{marcas}}}", tex)
        tex = tex.replace("scripts/build_paper_assets.py", "scripts/criterio_v3.py")
        (ANNALS / f"figures/{nome}.tex").write_text(tex, encoding="utf-8")
        rasteriza(nome)


def main() -> None:
    d = calcula()
    (RES / "revisao/criterio_v3.json").write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    tabelas(d)
    figuras(d)
    for k in ("modelos", "contra_snaive", "historico", "janela60", "temperatura", "variantes", "tabpfn"):
        print(k)
        for n, r in d[k].items():
            print(f"  {n:18} {r['dif']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}] p {r['p_smape']:.4f} holm {r['p_holm']:.4f} "
                  f"{r['veredito']} | antiga [{r['antiga']['low']:+.3f}, {r['antiga']['high']:+.3f}] {r['antiga']['dm_sig']}/6 {r['antiga']['atendida']}")
    print({m: (round(r["smape"], 2), round(r["low"], 2), round(r["high"], 2)) for m, r in d["nivel"].items()})
    print({k: (v["janelas"], [(round(r["p_smape"], 3), r["veredito"]) for r in v["pares"].values()]) for k, v in d["covid"].items()})


if __name__ == "__main__":
    main()
