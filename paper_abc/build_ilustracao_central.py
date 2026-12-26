"""Gera a Ilustracao Central do ABC Cardiol a partir dos numeros ja verificados.

Le paper/verified_numbers.json e a serie mensal agregada; nenhum resultado e digitado aqui.
Rodar da raiz: python paper_abc/build_ilustracao_central.py
Saida: paper_abc/figures/ilustracao_central.png (600 dpi) e .pdf (vetorial).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as Caminho

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "paper_abc" / "figures"
TINTA, CINZA, CLARO, FUNDO = "#1F2933", "#5B6770", "#D5DBE0", "#F5F7F9"
VINHO = "#8C1D2F"
COR = {"prophet": "#0072B2", "sarima": "#D55E00", "timesfm": "#009E73"}
NOME = {"prophet": "Prophet", "sarima": "SARIMA", "timesfm": "TimesFM"}


def textos(v: dict) -> dict:
    """Todo texto com numero que aparece na figura, derivado do JSON."""
    t1, t4, cal, d = v["tabela1"], v["tabela4"], v["calibracao"], v["dados"]
    return {
        "serie": f"{d['registros_cv']:,} deaths over {d['n_meses']} months",
        "smape": {m: f"{t1[m]['smape']:.2f}%" for m in COR},
        "janela": {m: (f"{t4[m]['expanding']:.2f}%", f"{t4[m]['deslizante']:.2f}%")
                   for m in ("sarima", "timesfm")},
        "dentro": {m: round(20 * cal[m]["picp"]) for m in ("sarima", "prophet")},
        "cobertura": {m: f"{100 * cal[m]['picp']:.1f}%" for m in ("sarima", "prophet")},
    }


def coracao(ax):
    """Coracao com um tracado, como sinal do contexto clinico."""
    c4, m, f = Caminho.CURVE4, Caminho.MOVETO, Caminho.CLOSEPOLY
    pts = [(0, -1), (-.35, -.62), (-1.1, -.15), (-1.1, .42), (-1.1, .95), (-.35, 1.1), (0, .5),
           (.35, 1.1), (1.1, .95), (1.1, .42), (1.1, -.15), (.35, -.62), (0, -1), (0, -1)]
    ax.add_patch(PathPatch(Caminho(pts, [m] + [c4] * 12 + [f]), fc=VINHO, ec="none"))
    ax.plot([-.78, -.35, -.2, -.02, .16, .3, .78], [.1, .1, .38, -.42, .62, .1, .1],
            color="white", lw=1.8, solid_joinstyle="round", solid_capstyle="round")
    ax.set(xlim=(-1.2, 1.2), ylim=(-1.15, 1.15), aspect="equal")
    ax.axis("off")


def main() -> None:
    v = json.loads((RAIZ / "paper/verified_numbers.json").read_text(encoding="utf-8"))
    t = textos(v)
    serie = pd.read_csv(RAIZ / "results/series/serie_eventos_sp_sim_real_2010_2023.csv")
    datas, valores = pd.to_datetime(serie.iloc[:, 0]), serie.iloc[:, 1]
    assert len(serie) == v["dados"]["n_meses"] and valores.sum() == v["dados"]["registros_cv"]

    plt.rcParams.update({"font.family": "sans-serif", "text.color": TINTA,
                         "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]})
    fig = plt.figure(figsize=(10, 7), facecolor="white")
    fig.text(.5, .955, "Forecasting monthly cardiovascular deaths in S\u00e3o Paulo state, Brazil",
             ha="center", va="center", size=17, weight="bold")

    coracao(fig.add_axes([.035, .715, .13, .19]))
    ax = fig.add_axes([.20, .745, .765, .125])
    ax.plot(datas, valores, color=VINHO, lw=1.6)
    ax.set_xlim(datas.iloc[0], datas.iloc[-1])
    ax.set_yticks([6000, 8000], ["6,000", "8,000"])
    ax.set_xticks(pd.to_datetime([f"{a}-01-01" for a in range(2010, 2024, 2)]),
                  range(2010, 2024, 2))
    ax.tick_params(length=0, labelsize=10, labelcolor=CINZA)
    ax.grid(axis="y", color=CLARO, lw=.7)
    ax.spines[:].set_visible(False)
    fig.text(.20, .892, f"Deaths per month: {t['serie']}", size=11.5, va="center")

    xs, larg = (.03, .35, .67), .30
    titulos = ("Three models,\nno detectable difference", "With only five years,\nSARIMA lost accuracy*",
               "95% intervals\nwere too narrow")
    for x, tit in zip(xs, titulos):
        fig.add_artist(FancyBboxPatch((x, .155), larg, .515, boxstyle="round,pad=0,rounding_size=.012",
                                      fc=FUNDO, ec="none", transform=fig.transFigure, zorder=-1))
        fig.text(x + larg / 2, .617, tit, ha="center", va="center", size=14, weight="bold",
                 linespacing=1.2)

    # 1. erro com IC95%
    ax = fig.add_axes([.125, .245, .185, .30], facecolor="none")
    for y, m in zip((2, 1, 0), COR):
        r = v["tabela1"][m]
        ax.plot([r["ic_low"], r["ic_high"]], [y, y], color=COR[m], lw=3, solid_capstyle="round")
        ax.plot(r["smape"], y, "o", ms=11, color=COR[m], mec=FUNDO, mew=1.5)
        ax.text(r["smape"], y + .24, t["smape"][m], ha="center", va="bottom", size=11.5)
    ax.set(xlim=(4, 5.6), ylim=(-.5, 2.7))
    ax.set_yticks([2, 1, 0], [NOME[m] for m in COR], size=11.5)
    ax.set_xticks([4, 4.5, 5, 5.5], ["4%", "4.5%", "5%", "5.5%"], size=10, color=CINZA)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=CLARO, lw=.7)
    ax.spines[:].set_visible(False)
    fig.text(xs[0] + larg / 2, .172, "Forecast error (sMAPE), 95% CI", ha="center", size=10.5, color=CINZA)

    # 2. historico completo contra os ultimos cinco anos
    ax = fig.add_axes([.435, .245, .15, .30], facecolor="none")
    for m in ("sarima", "timesfm"):
        r = v["tabela4"][m]
        ax.plot([0, 1], [r["expanding"], r["deslizante"]], "-o", color=COR[m], lw=2.5, ms=10,
                mec=FUNDO, mew=1.5, clip_on=False)
    s, f = v["tabela4"]["sarima"], v["tabela4"]["timesfm"]
    ax.text(1, s["deslizante"] + .07, "SARIMA", ha="center", va="bottom", size=11.5)
    ax.text(1.1, s["deslizante"], t["janela"]["sarima"][1], va="center", size=11.5)
    ax.text(1, f["deslizante"] - .07, "TimesFM", ha="center", va="top", size=11.5)
    ax.text(1.1, f["deslizante"], t["janela"]["timesfm"][1], va="center", size=11.5)
    # os dois pontos quase coincidem: rotulos a esquerda, na ordem dos valores
    meio = (s["expanding"] + f["expanding"]) / 2
    for lado, m in zip((-1, 1), sorted(("sarima", "timesfm"),
                                       key=lambda m: v["tabela4"][m]["expanding"])):
        ax.text(-.1, meio + lado * .055, t["janela"][m][0], ha="right", va="center", size=11.5)
    ax.set(xlim=(-.15, 1.15), ylim=(4.4, 5.75))
    ax.set_xticks([0, 1], ["Full\nhistory", "Last\n5 years"], size=10.5)
    ax.set_yticks([])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.text(xs[1] + larg / 2, .172, "Forecast error (sMAPE)", ha="center", size=10.5, color=CINZA)

    # 3. de cada 20 meses, quantos cairam dentro do intervalo de 95%
    ax = fig.add_axes([.69, .235, .26, .315], facecolor="none")
    linhas = [("Expected", 19, "95%", CINZA)] + [
        (NOME[m], t["dentro"][m], t["cobertura"][m], COR[m]) for m in ("sarima", "prophet")]
    for i, (nome, n, pct, cor) in enumerate(linhas):
        topo = 9.6 - 3.8 * i
        ax.text(0, topo + .3, nome, size=11.5, va="bottom")
        ax.text(10, topo + .3, pct, size=11.5, va="bottom", ha="right")
        for k in range(20):
            cheio = k < n
            ax.add_patch(Rectangle((k % 10 + .08, topo - 1 - (k // 10)), .84, .84,
                                   fc=cor if cheio else "white", ec=cor, lw=1))
    ax.set(xlim=(-.1, 10.1), ylim=(-.1, 11.2))
    ax.axis("off")
    fig.text(xs[2] + larg / 2, .172, "Months inside the interval, out of 20", ha="center",
             size=10.5, color=CINZA)

    fig.add_artist(FancyBboxPatch((.03, .068), .94, .062, boxstyle="round,pad=0,rounding_size=.012",
                                  fc=TINTA, ec="none", transform=fig.transFigure))
    fig.text(.5, .099, "With SARIMA, keep more than five years of data. Recalibrate intervals before use.",
             ha="center", va="center", size=13, weight="bold", color="white")
    p = v["tabela4"]["prophet"]
    fig.text(.03, .030, f"*Prophet: {p['expanding']:.2f}% to {p['deslizante']:.2f}%, suggestive evidence only. "
             "CI: confidence interval; SARIMA: seasonal autoregressive integrated moving average;\n"
             "sMAPE: symmetric mean absolute percentage error. Source: SIM/DATASUS, 2010 to 2023.",
             size=8.5, color=CINZA, va="center", linespacing=1.35)

    SAIDA.mkdir(exist_ok=True)
    fig.savefig(SAIDA / "ilustracao_central.png", dpi=600)
    fig.savefig(SAIDA / "ilustracao_central.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
