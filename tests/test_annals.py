"""Números, tabelas e referências cruzadas da versão da Annals of Epidemiology."""
import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ABC = (RAIZ / "paper_abc/manuscript.tex").read_text(encoding="utf-8")
MS = (RAIZ / "paper_annals/manuscript.tex").read_text(encoding="utf-8")
SUPL = (RAIZ / "paper_annals/supplement.tex").read_text(encoding="utf-8")
CARTA = (RAIZ / "paper_annals/cover_letter.tex").read_text(encoding="utf-8")


def tabela(nome: str) -> str:
    """A tabela que o manuscrito usa: a da Annals, se houver, ou a do ABC."""
    p = RAIZ / f"paper_annals/tables/{nome}.tex"
    return (p if p.exists() else RAIZ / f"paper_abc/tables/{nome}.tex").read_text(encoding="utf-8")


def linhas(nome: str) -> dict[str, list[str]]:
    """Linhas de uma tabela gerada, por modelo, com as celulas sem marcacao."""
    tex = tabela(nome)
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
        assert f"{m} ({t3[m][2]} percentage points; p = {t3[m][4]})" in ms, m
    assert f"lowest MAE ({t1['Prophet'][0]} deaths per month) and MASE ({t1['Prophet'][5]})" in ms
    assert f"lowest RMSE ({t1['SARIMA'][1]} deaths per month)" in ms
    dif = sorted(v[0].lstrip("-+") for v in t2.values() if "0." in v[0])
    assert f"ranged from {dif[0]} to {dif[-1]} percentage points" in ms
    assert f"first ({t3['TimesFM'][0]}%) and Prophet ranked last ({t3['Prophet'][0]}%)" in ms
    assert f"p = {t4['SARIMA'][4]}; adjusted p = {t4['SARIMA'][5]}" in ms and f"p = {t4['Prophet'][4]}); neither" in ms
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
    tabelas = re.findall(r"\\input\{(?:\.\./paper_abc/)?tables/(\w+)\}", corpo)
    assert len(tabelas) == 5
    for nome in tabelas:
        rotulo = re.search(r"\\label\{([^}]+)\}", tabela(nome))[1]
        assert corpo.index(f"\\ref{{{rotulo}}}") < corpo.index(f"tables/{nome}}}"), nome


def test_o_que_o_record_cita_no_suplementar_esta_la():
    supl = " ".join(SUPL.split())
    for trecho in ("invalid date", "Ill-defined causes", "not stratified by age, sex or cause subgroup"):
        assert trecho in supl


def test_todo_ref_tem_label_e_nada_sumiu_na_mudanca_para_o_suplementar():
    def expandir(t):
        return re.sub(r"\\input\{(?:\.\./paper_abc/)?tables/(\w+)\}", lambda m: tabela(m[1]), t)
    ms, supl = expandir(MS), expandir(SUPL)
    labels = re.findall(r"\\label\{([^}]+)\}", ms + supl)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"\\ref\{([^}]+)\}", ms + supl)) <= set(labels)
    for r in ("fig:smape", "tab:temperatura"):
        assert f"\\label{{{r}}}" in supl and f"\\label{{{r}}}" not in ms
    assert ms.count(r"\begin{table}") + ms.count(r"\begin{figure}") == 6


V3 = json.loads((RAIZ / "results/revisao/criterio_v3.json").read_text("utf-8"))
PRINCIPAIS = [r for k in ("modelos", "contra_snaive", "historico", "janela60", "temperatura") for r in V3[k].values()]
LISO = " ".join((MS + SUPL).replace("$", "").replace("\\%", "%").split())


def test_resumo_e_carta_usam_os_numeros_gravados():
    h = V3["historico"].values()
    faixa = f"{min(r['dif'] for r in h):.2f} to {max(r['dif'] for r in h):.2f}"
    resumo = " ".join(MS[MS.index(r"\section*{Abstract}"):MS.index("Keywords")].replace("$", "").split())
    assert faixa in resumo and faixa in " ".join(CARTA.split())
    assert f"(p from {min(r['p_smape'] for r in h):.3f} to {max(r['p_smape'] for r in h):.3f})" in resumo
    assert f"smallest adjusted p={min(r['p_holm'] for r in V3['modelos'].values()):.3f}" in resumo
    assert f"adjusted p={V3['janela60']['sarima']['p_holm']:.3f}" in resumo
    for n in ("4.70", "4.83", "6.59", "6.88", "84.5", "77.2"):
        assert n in resumo and n in CARTA


def test_o_texto_so_diz_que_nada_foi_estabelecido_se_nada_foi():
    assert not any(r["veredito"] == "established" for r in PRINCIPAIS)
    assert not any(r["veredito"] == "established" for k in ("variantes", "tabpfn") for r in V3[k].values())
    assert not any(r["veredito"] == "established" for c in V3["covid"].values() for r in c["pares"].values())
    assert sum(r["antiga"]["atendida"] for r in PRINCIPAIS) == 11
    assert "eleven" in LISO and "eleven" in CARTA


def test_numeros_da_regra_nova_no_texto():
    m, s, t = V3["modelos"], V3["contra_snaive"], V3["tabpfn"]
    top = [m[k] for k in ("prophet_sarima", "prophet_timesfm", "sarima_timesfm")]
    boost = [r for k, r in m.items() if r not in top and k != "catboost_xgboost"]
    assert f"unadjusted p from {min(r['p_smape'] for r in top):.3f} to {max(r['p_smape'] for r in top):.3f}" in LISO
    assert f"adjusted p from {min(r['p_holm'] for r in boost):.3f} to {max(r['p_holm'] for r in boost):.3f}" in LISO
    assert sum(r["high"] < 0 for r in boost) == 5 and len(boost) == 6
    tres = [s[k] for k in ("prophet", "sarima", "timesfm")]
    assert all(r["high"] < 0 for r in tres)
    assert f"adjusted p from {min(r['p_holm'] for r in tres):.3f} to {max(r['p_holm'] for r in tres):.3f}" in LISO
    larg = [V3["nivel"][k]["high"] - V3["nivel"][k]["low"] for k in ("prophet", "sarima", "timesfm")]
    assert f"confidence intervals was {sum(larg) / 3:.2f} percentage points" in LISO
    assert LISO.count(f"95% CI, {t['snaive']['low']:.3f} to {t['snaive']['high']:+.3f}") == 2
    assert f"0.33 points ({t['snaive_drift']['low']:.3f} to {t['snaive_drift']['high']:+.3f})" in LISO
    assert (f"adjusted p of {t['snaive']['p_holm']:.3f} against each naive method, {t['catboost']['p_holm']:.3f} against "
            f"CatBoost and {t['xgboost']['p_holm']:.3f} against XGBoost") in LISO
    v = V3["variantes"]["direct"]
    assert f"[{v['low']:.2f}, {v['high']:+.2f}]" in LISO
    assert [k for k, r in V3["temperatura"].items() if r["low"] > 0 or r["high"] < 0] == ["xgboost"]


def test_simulacao_citada_e_a_gravada():
    sim = json.loads((RAIZ / "results/revisao/simulacao_criterio.json").read_text("utf-8"))

    def faixa(n, k):
        x = [r[k] for r in sim if r["janelas"] == n]
        return f"{100 * min(x):.0f}% to {100 * max(x):.0f}%"
    assert LISO.count(f"in {faixa(103, 'antiga_ao_menos_uma')} of runs, against {faixa(103, 'nova_ao_menos_uma')} for the revised rule") == 2
    assert f"excluded zero in {faixa(103, 'ic_bootstrap_exclui_zero_por_par')} of cases" in LISO
    assert f"the proportions were {faixa(31, 'antiga_ao_menos_uma')} and {faixa(31, 'nova_ao_menos_uma')}" in LISO


def test_nenhum_marcador_aberto_no_manuscrito():
    assert not re.search(r"\\(aberto|missing)\{", MS + SUPL)
