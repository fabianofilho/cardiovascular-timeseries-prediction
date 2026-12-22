"""A versão da Annals of Epidemiology diz o mesmo que a do ABC, fora o que a revista pede."""
import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ABC = (RAIZ / "paper_abc/manuscript.tex").read_text(encoding="utf-8")
MS = (RAIZ / "paper_annals/manuscript.tex").read_text(encoding="utf-8")
SUPL = (RAIZ / "paper_annals/supplement.tex").read_text(encoding="utf-8")
CARTA = (RAIZ / "paper_annals/cover_letter.tex").read_text(encoding="utf-8")

SO_NA_ANNALS = {
    "Death records are consolidated with a delay, so a forecast issued in March would rest on "
    "preliminary counts.",
}


def frases(tex: str) -> set[str]:
    corpo = tex[tex.index(r"\section{Introduction}"):]
    corpo = re.split(r"\\section\*\{CRediT|\\bibliographystyle", corpo)[0]
    corpo = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}|\\input\{[^}]*\}", " ", corpo, flags=re.S)
    corpo = corpo.replace("Supplementary Figure~\\ref{fig:smape}", "Figure~\\ref{fig:smape}")
    corpo = corpo.replace("Supplementary Table~\\ref{tab:temperatura}", "Table~\\ref{tab:temperatura}")
    corpo = corpo.replace("are public (see Data availability)", "are in the study repository")
    return {" ".join(f.split()) for f in re.split(r"(?<=[.?])\s+", corpo) if f.strip()}


def test_o_corpo_so_difere_do_abc_na_limitacao_do_sim_e_na_revisao_de_linguagem():
    """Desfazendo as trocas registradas, sobra o texto do ABC mais a frase do SIM."""
    pares = json.loads((RAIZ / "paper_annals/revisao_linguagem.json").read_text("utf-8"))
    tex = MS
    for secao, antes, depois in pares["manuscript.tex"]:
        tex, n = re.subn(r"\s+".join(map(re.escape, depois.split())), lambda _: antes, tex)
        assert n == 1, depois
    assert frases(tex) - frases(ABC) == SO_NA_ANNALS
    assert frases(ABC) - frases(tex) == set()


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
