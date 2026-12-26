"""Gera os .docx da submissão à Annals of Epidemiology em ../build_annals/.

Rodar de dentro de paper_annals/:  python build_docx.py

Reaproveita o pré-processamento de paper_abc/build_docx.py e as tabelas de tables/ (criterio_v3.py) e de paper_abc/tables.
Muda o que a Annals pede: revisão não cega, referência entre colchetes, 3.000 palavras no texto,
resumo de 200, 6 tabelas e figuras e highlights de 85 caracteres. Sai com erro se passar.
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("abc", "../paper_abc/build_docx.py")
abc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abc)

SAIDA = Path("../build_annals")
LIMITES = {"texto": 3000, "resumo": 200, "tabelas e figuras": 6, "maior highlight": 85}

def ler(nome: str) -> str:
    """Lê o .tex com as tabelas já dentro, porque o pré-processamento do ABC só acha tables/."""
    tex = Path(nome).read_text(encoding="utf-8")
    tex = re.sub(r"\\input\{figures/(\w+)\}", r"\\includegraphics[width=\\textwidth]{figures/\1.png}", tex)
    return re.sub(r"\\input\{(\.\./paper_abc/tables/\w+)\}",
                  lambda m: Path(m.group(1) + ".tex").read_text(encoding="utf-8"), tex)

def pandoc(tex: str, nome: str, extra: list[str] | None = None) -> None:
    src = SAIDA / f"_{nome}.tex"
    src.write_text(tex, encoding="utf-8")
    r = subprocess.run(
        ["pandoc", str(src), "-o", str(SAIDA / f"{nome}.docx"), "--from=latex", "--citeproc",
         "--bibliography=../paper_abc/refs/references.bib", "--csl=refs/vancouver-brackets.csl",
         "--resource-path=.:..:../paper", *(extra or [])],
        capture_output=True, text=True, check=False)
    if r.returncode or r.stderr.strip():
        raise SystemExit(f"pandoc em {nome}: {r.stderr.strip()[:2000]}")
    abc.limpar_tipografia(SAIDA / f"{nome}.docx")

def rotular(tex: str, prefixo: str = "") -> str:
    """Escreve "Table 1." na legenda: o pandoc descarta a numeracao automatica do LaTeX, e o Word
    ia para os coautores com as legendas sem numero. No suplementar numera tambem as secoes."""
    for env, nome in (("table", "Table"), ("figure", "Figure")):
        conta = iter(range(1, 100))
        tex = re.sub(rf"\\begin\{{{env}\}}.*?\\caption\{{",
                     lambda m: f"{m.group(0)}\\textbf{{{nome} {prefixo}{next(conta)}.}} ", tex, flags=re.S)
    if prefixo:
        conta = iter(range(1, 100))
        tex = re.sub(r"\\section\{", lambda m: f"{m.group(0)}{prefixo}{next(conta)}. ", tex)
    return tex


def texto(no) -> str:
    if isinstance(no, list):
        return "".join(map(texto, no))
    if not isinstance(no, dict):
        return ""
    if no["t"] == "Str":
        return no["c"]
    if no["t"] in ("Space", "SoftBreak", "LineBreak"):
        return " "
    if no["t"] in ("Math", "Code"):
        return no["c"][1]
    return texto(no.get("c", []))

def medir(docx: Path) -> dict[str, int]:
    """Conta no .docx: texto da Introdução às Conclusões, sem títulos, tabelas, legendas e notas de tabela
    (a nota é o parágrafo que termina com a fonte dos dados)."""
    blocos = json.loads(subprocess.run(["pandoc", str(docx), "-t", "json"],
                                       capture_output=True, text=True, check=True).stdout)["blocks"]
    secao, conta = "", {"texto": 0, "resumo": 0}
    for b in blocos:
        if b["t"] == "Header":
            if b["c"][0] == 1:
                secao = texto(b["c"][2])
            continue
        nota = "Source: Mortality Information System" in texto(b)
        palavras = len(texto(b).split()) if b["t"] in ("Para", "BlockQuote") and not nota else 0
        if secao == "Abstract":
            if re.match(r"(Purpose|Methods|Results|Conclusions):", texto(b)):
                conta["resumo"] += palavras
        elif re.search(r"(Introduction|Methods|Results|Discussion|Conclusions?)$", secao):
            conta["texto"] += palavras
    _, tabelas, figuras = abc.contar(docx)
    itens = [x[2:] for x in Path("highlights.txt").read_text(encoding="utf-8").splitlines()
             if x.startswith("- ")]
    return {**conta, "tabelas e figuras": tabelas + figuras, "maior highlight": max(map(len, itens))}

def main() -> int:
    SAIDA.mkdir(exist_ok=True)
    principal, supl = ler("manuscript.tex").replace("\\input{supplement}", ""), ler("supplement.tex")
    n_p, n_s = abc.numerar(principal), abc.numerar(supl, "S")
    pandoc(rotular(abc.resolver_refs_externas(abc.preprocessar(principal), n_s)), "manuscript",
           ["--metadata=reference-section-title:References"])
    pandoc(rotular(abc.resolver_refs_externas(abc.preprocessar(supl), {**n_p, **n_s}), "S"), "supplement")
    pandoc(abc.preprocessar(ler("cover_letter.tex")), "cover_letter")
    shutil.copy("highlights.txt", SAIDA / "highlights.txt")
    subprocess.run(["pandoc", "--from=markdown-smart", "checklist_record.md", "-o",
                    str(SAIDA / "checklist_record.docx")], check=True)
    abc.limpar_tipografia(SAIDA / "checklist_record.docx")
    medidas = medir(SAIDA / "manuscript.docx")
    for k, v in medidas.items():
        print(f"{k}: {v} (limite {LIMITES[k]})")
    ok = all(0 < v <= LIMITES[k] for k, v in medidas.items())
    print("dentro dos limites" if ok else "ACIMA DO LIMITE")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
