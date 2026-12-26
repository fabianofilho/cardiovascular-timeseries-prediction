"""Números, tabelas e referências cruzadas da versão da Annals of Epidemiology."""
import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ABC = (RAIZ / "paper_abc/manuscript.tex").read_text(encoding="utf-8")
MS = (RAIZ / "paper_annals/manuscript.tex").read_text(encoding="utf-8")
SUPL = (RAIZ / "paper_annals/supplement.tex").read_text(encoding="utf-8")
CARTA = (RAIZ / "paper_annals/cover_letter.tex").read_text(encoding="utf-8")


def linhas(nome: str) -> dict[str, list[str]]:
    """Linhas de uma tabela gerada, por modelo, com as celulas sem marcacao."""
    tex = (RAIZ / f"paper_abc/tables/{nome}.tex").read_text(encoding="utf-8")
    saida = {}
    for ln in tex.splitlines():
        if ln.count("&") >= 3 and not ln.startswith("&"):
            c = [re.sub(r"\\textbf\{([^}]*)\}|[$\[\]]", r"\1", x).strip(" \\") for x in ln.split("&")]
            saida[c[0]] = c[1:]
    return saida


def test_numeros_dos_resultados_sao_os_das_tabelas():
    """O texto passou a repetir valores das tabelas: se elas mudarem, a frase tem de mudar junto."""
    ms = " ".join(MS.replace("\\%", "%").replace("{,}", "").replace("$", "").split())
    t1, t2, t3, t4, t6 = map(linhas, ("tab1_desempenho", "tab2_pares", "tab3_serie", "tab4_janela",
                                      "tab6_calibracao"))
    for m in ("Prophet", "SARIMA", "TimesFM"):
        lo, hi = t1[m][3].split(", ")
        assert f"{t1[m][2]}% (95% CI, {lo}% to {hi}%)" in ms, m
        assert f"{t3[m][2]} percentage points; p = {t3[m][4]}" in ms, m
    assert f"lowest MAE ({t1['Prophet'][0]} deaths per month) and MASE ({t1['Prophet'][5]})" in ms
    assert f"lowest RMSE ({t1['SARIMA'][1]} deaths per month)" in ms
    dif = sorted(v[0].lstrip("-+") for v in t2.values() if "0." in v[0])
    assert f"ranged from {dif[0]} to {dif[-1]} percentage points" in ms
    assert f"first ({t3['TimesFM'][0]}%) and Prophet ranked last ({t3['Prophet'][0]}%)" in ms
    for m in ("SARIMA", "Prophet"):
        assert f"by {t4[m][2].lstrip('-')} percentage points (from {t4[m][0]}% to {t4[m][1]}%" in ms, m
    for m in ("TimesFM", "CatBoost", "XGBoost"):
        assert f"{t4[m][2]} percentage points; p = {t4[m][4]}" in ms, m
    s, p = t6["SARIMA, coverage"], t6["Prophet, coverage"]
    assert f"from {p[0]} at 1 month to {p[5]} at 6 months (reaching {min(p[:6])} at 5 months)" in ms
    assert p[4] == min(p[:6])
    assert (f"between {min(s[:6])} and {max(s[:6])} across horizons ({s[0]} at 1 month and {s[5]} at "
            "6 months)") in ms


def test_tabela_e_citada_antes_de_aparecer():
    corpo = MS[MS.index(r"\section*{Introduction}"):]
    tabelas = re.findall(r"\\input\{\.\./paper_abc/tables/(\w+)\}", corpo)
    assert len(tabelas) == 5
    for nome in tabelas:
        rotulo = re.search(r"\\label\{([^}]+)\}",
                           (RAIZ / f"paper_abc/tables/{nome}.tex").read_text("utf-8"))[1]
        assert corpo.index(f"\\ref{{{rotulo}}}") < corpo.index(f"tables/{nome}}}"), nome


def test_o_que_o_record_cita_no_suplementar_esta_la():
    supl = " ".join(SUPL.split())
    for trecho in ("invalid date", "Ill-defined causes", "not stratified by age, sex or cause subgroup"):
        assert trecho in supl


def test_todo_ref_tem_label_e_nada_sumiu_na_mudanca_para_o_suplementar():
    def expandir(t):
        return re.sub(r"\\input\{\.\./paper_abc/(tables/\w+)\}",
                      lambda m: (RAIZ / f"paper_abc/{m[1]}.tex").read_text(encoding="utf-8"), t)
    ms, supl = expandir(MS), expandir(SUPL)
    labels = re.findall(r"\\label\{([^}]+)\}", ms + supl)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"\\ref\{([^}]+)\}", ms + supl)) <= set(labels)
    for r in ("fig:smape", "tab:temperatura"):
        assert f"\\label{{{r}}}" in supl and f"\\label{{{r}}}" not in ms
    assert ms.count(r"\begin{table}") + ms.count(r"\begin{figure}") == 6


def test_resumo_e_carta_usam_os_numeros_gravados():
    r = json.loads((RAIZ / "results/revisao/historico_pareado.json").read_text("utf-8"))["modelos"]
    g, p = [d["ganho"] for d in r.values()], [d["p_boot"] for d in r.values()]
    faixa = f"{min(g):.2f} to {max(g):.2f}"
    resumo = MS[MS.index(r"\section*{Abstract}"):MS.index("Keywords")]
    assert faixa in resumo and faixa in " ".join(CARTA.split())
    assert f"from {min(p):.3f} to {max(p):.3f}" in resumo
    for n in ("4.70", "4.83", "84.5", "77.2"):
        assert n in resumo and n in CARTA and n in ABC
    assert "0.171 to 0.768" in resumo and "0.171 to 0.768" in ABC


def test_nenhum_marcador_aberto_no_manuscrito():
    assert not re.search(r"\\(aberto|missing)\{", MS + SUPL)
