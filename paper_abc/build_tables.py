"""Monta as tabelas da v1b a partir das tabelas geradas da v1.

O miolo numerico (o bloco tabular) sai de paper/tables, gerado por
scripts/build_paper_assets.py, e nao e tocado aqui alem de cortar linhas e trocar rotulos de
coluna. So a legenda e a nota de rodape sao reescritas. A excecao e a Tabela 3 (tab3_serie),
que sai de results/revisao/historico_pareado.json, gerado por scripts/compara_historico.py:
a versao da v1 comparava 186 previsoes com 201, sem intervalo. Rodar de dentro de paper_abc/:

    python build_tables.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ORIGEM = Path("../paper/tables")
DESTINO = Path("tables")
HISTORICO = Path("../results/revisao/historico_pareado.json")

TABELAS = {
    # destino: (origem, label, caption, nota, linhas a cortar, trocas no cabecalho)
    "tab1_desempenho": (
        "tab1_desempenho", "tab:desempenho",
        "Accuracy of five forecasting models and three naive references for monthly "
        "cardiovascular deaths in S\\~ao Paulo state, 618 out-of-sample forecasts from 103 "
        "rolling origin windows with a 6-month horizon.",
        "MAE and RMSE in deaths per month. MASE is scaled by the in-sample one-step MAE of the seasonal naive method, so the benchmark is the seasonal naive row (1.148), not 1. Bold, best among the five models. 95\\% CI, percentile bootstrap over whole windows; Width, its span in pp.",
        [], {},
    ),
    "tab2_pares": (
        "tab2_pares", "tab:pares",
        "Paired differences in sMAPE among the three most accurate models. A positive "
        "difference means the first model has the larger error.",
        "Differences computed within each bootstrap replicate on the same windows. DM column: horizons with $p<0.05$ out of six.",
        [], {},
    ),
    "tab3_serie": (
        "tab3_serie", "tab:serie",
        "sMAPE of the same 186 forecasts per model with short and long training history, "
        "January 2021 to December 2023.",
        "Same origins and horizons (31 windows); bootstrap paired by window.",
        [], {},
    ),
    "tab4_janela": (
        "tab4_janela", "tab:janela",
        "sMAPE with an expanding training window and with a window limited to the most "
        "recent 60 months, on identical test origins. A negative difference means the "
        "expanding window is more accurate.",
        "Expanding window: 60 to 162 training months; sliding window: the last 60. Bootstrap paired by window.",
        ["enriched"], {"& 0.000 &": "& $<0.001$ &"},
    ),
    "tab5_temperatura": (
        "tab5_temperatura", "tab:temperatura",
        "sMAPE with and without monthly minimum temperature as a covariate. TimesFM has no "
        "covariate interface in the version used and is not included.",
        "With temp.: month-of-year mean temperature up to each window's training end. Ceiling: observed future temperature, an upper bound no real forecast can reach. Gain is positive when temperature reduces error.",
        [], {},
    ),
    "tab6_calibracao": (
        "tab6_calibracao", "tab:calibracao",
        "Empirical coverage and interval score of the nominal 95\\% prediction intervals of "
        "SARIMA and Prophet, by forecast horizon, over the 103 windows.",
        "Coverage, fraction of observations inside the interval (target 0.950). MPIW in deaths per month. Interval score\\citep{gneiting2007}: width plus a penalty proportional to each miss; lower is better.",
        [], {},
    ),
    # Suplemento
    "s1_variantes": (
        "tab7_variantes", "tab:variantes",
        "Feature engineering variants for the two gradient boosting models, under the "
        "protocol of Table~\\ref{tab:desempenho}. The last two columns compare each CatBoost "
        "variant with the seasonal naive method.",
        "$\\Delta$, CatBoost minus seasonal naive sMAPE, with a paired bootstrap 95\\% CI. DM "
        "column: horizons with $p<0.05$ out of six. Direct multi-step fits one model per horizon.",
        [], {},
    ),
    "s2_optuna": (
        "revisao_tab_optuna", "tab:optuna",
        "Bayesian hyperparameter search for the two gradient boosting models.",
        "Training-only: 40 trials with the search restricted to the first 60 months, so no "
        "test window enters it. Test-exposed: 60 trials allowed to score on the test windows, "
        "an upper bound that a real procedure cannot reach. Gain is positive when the search "
        "improved on the untuned configuration of Table~\\ref{tab:desempenho}.",
        [], {"Honest": "Training-only", "Leaked": "Test-exposed"},
    ),
    "s3_covid": (
        "tab8_covid", "tab:covid",
        "sMAPE of the three most accurate models with and without the COVID-19 period in the "
        "test set.",
        "Windows whose test months overlap the excluded range are dropped whole, so the "
        "pairing is kept; no model is refitted. Pairs separated: paired comparisons among the "
        "three whose interval excludes zero and whose DM test reaches $p<0.05$ in at least "
        "three horizons. Worst DM: the largest count of significant horizons in any pair.",
        [], {},
    ),
    "s4_temp_calendario": (
        "revisao_tab_temp_diffcal", "tab:tempdiffcal",
        "Temperature gain for the boosting models with and without explicit calendar terms "
        "and seasonal differencing.",
        "Gain in percentage points, positive when temperature reduces error. The lags-only "
        "rows reproduce Table~\\ref{tab:temperatura}.",
        [], {},
    ),
}


# Normas do ABC: título acima, notas, siglas em ordem alfabética e fonte abaixo da tabela.
SIGLAS = {
    "CI": "confidence interval", "DM": "Diebold-Mariano test", "MAE": "mean absolute error",
    "MASE": "mean absolute scaled error", "MPIW": "mean prediction interval width",
    "pp": "percentage points", "RMSE": "root mean squared error",
    "sMAPE": "symmetric mean absolute percentage error", "temp.": "temperature",
}
USA = {
    "tab1_desempenho": ["CI", "MAE", "MASE", "RMSE", "sMAPE"],
    "tab2_pares": ["CI", "DM", "pp", "sMAPE"],
    "tab3_serie": ["CI", "DM", "pp", "sMAPE"],
    "tab4_janela": ["CI", "DM", "pp", "sMAPE"],
    "tab5_temperatura": ["CI", "DM", "pp", "sMAPE", "temp."],
    "tab6_calibracao": ["MPIW"],
    "s1_variantes": ["CI", "DM", "MASE", "sMAPE"],
    "s2_optuna": ["pp", "sMAPE"],
    "s3_covid": ["DM", "sMAPE"],
    "s4_temp_calendario": ["pp", "temp."],
}
FONTE = "Source: Mortality Information System (SIM/DATASUS), S\\~ao Paulo state, 2010 to 2023."
FONTE_TEMP = ("Source: Mortality Information System (SIM/DATASUS) and National Institute of "
              "Meteorology, S\\~ao Paulo, 2010 to 2023.")


def rodape(destino: str, nota: str) -> str:
    siglas = sorted(USA[destino], key=str.lower)
    lista = "; ".join(f"{s}: {SIGLAS[s]}" for s in siglas)
    fonte = FONTE_TEMP if "temp" in destino else FONTE
    return f"{nota} {lista}.\\\\\n{fonte}"


def tabular(texto: str) -> tuple[str, str]:
    """Devolve o bloco tabular e o \\setlength de tabcolsep, se houver."""
    bloco = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", texto, re.S).group(0)
    sep = re.search(r"\\setlength\{\\tabcolsep\}\{[^}]*\}", texto)
    return bloco, sep.group(0) if sep else ""


def bloco_historico() -> str:
    """Tabular da Tabela 3, da comparacao pareada nas mesmas origens e horizontes."""
    d = json.loads(HISTORICO.read_text(encoding="utf-8"))
    (c0, c1), (l0, l1) = d["_meta"]["treino_curta"], d["_meta"]["treino_longa"]
    rotulo = {"prophet": "Prophet", "sarima": "SARIMA", "timesfm": "TimesFM"}
    linhas = [
        f"{rotulo[m]} & {r['smape_curta']:.2f} & {r['smape_longa']:.2f} & {r['ganho']:.2f} & "
        f"$[{r['ic_low']:+.3f}, {r['ic_high']:+.3f}]$ & {r['p_boot']:.3f} & {r['dm_sig']} of 6 \\\\"
        for m, r in d["modelos"].items()
    ]
    return "\n".join([
        "\\begin{tabular}{lrrrcrc}", "\\toprule",
        f"Model & {c0}--{c1} months & {l0}--{l1} months & Gain (pp) & 95\\% CI & $p$ & "
        "DM cells $p<0.05$ \\\\",
        "\\midrule", *linhas, "\\bottomrule", "\\end{tabular}",
    ])


def cortar(bloco: str, termos: list[str]) -> str:
    linhas = bloco.splitlines()
    fica = [ln for ln in linhas if not any(t in ln for t in termos)]
    # um \midrule que ficou colado no \bottomrule depois do corte sai junto
    saida = []
    for i, ln in enumerate(fica):
        prox = fica[i + 1].strip() if i + 1 < len(fica) else ""
        if ln.strip() == "\\midrule" and prox == "\\bottomrule":
            continue
        saida.append(ln)
    return "\n".join(saida)


def main() -> None:
    DESTINO.mkdir(exist_ok=True)
    for destino, (origem, label, caption, nota, corte, trocas) in TABELAS.items():
        bruto = (ORIGEM / f"{origem}.tex").read_text(encoding="utf-8")
        bloco, sep = tabular(bruto)
        fonte = f"paper/tables/{origem}.tex"
        if destino == "tab3_serie":
            bloco, fonte = bloco_historico(), "results/revisao/historico_pareado.json"
        if corte:
            bloco = cortar(bloco, corte)
        for velho, novo in trocas.items():
            bloco = bloco.replace(velho, novo)
        saida = (
            f"% gerado por paper_v1b/build_tables.py a partir de {fonte}"
            " -- nao editar a mao\n"
            "\\begin{table}[htbp]\n\\centering\n\\small\n"
            + (sep + "\n" if sep else "")
            + f"\\caption{{{caption}}}\n\\label{{{label}}}\n{bloco}\n\n"
            "\\vspace{0.5em}\n\\begin{minipage}{\\textwidth}\n\\footnotesize\n"
            f"{rodape(destino, nota)}\n\\end{{minipage}}\n\\end{{table}}\n"
        )
        (DESTINO / f"{destino}.tex").write_text(saida, encoding="utf-8")
        print(f"{destino}.tex <- {fonte}")


if __name__ == "__main__":
    main()
