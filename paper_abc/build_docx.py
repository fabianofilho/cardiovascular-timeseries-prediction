"""Gera os .docx da submissao ao ABC Cardiol (pandoc, citeproc, figuras em PNG).

Rodar de dentro de paper_abc/:

    python build_docx.py   -> em ../build_abc/: manuscript_abc.docx (anônimo), supplement_abc.docx,
                              title_page_abc.docx e cover_letter_abc.docx

Diferencas em relacao ao gerador da v1b:
- referencias em Vancouver com numero sobrescrito (refs/vancouver-superscript.csl, NLM Citing
  Medicine, ate 6 autores e "et al."; e o estilo-pai do ABC no repositorio CSL);
- manuscrito e suplementar em arquivos separados, como o ABC pede;
- manuscrito anônimo (ramo BLIND do .tex): autores e agradecimentos vão na página de título;
- conta palavras do manuscrito mais a página de título e itens visuais contra os limites do
  Artigo Original (5.000 palavras contando tudo, 8 tabelas e figuras somadas), escreve o total
  na página de título e sai com erro se passar;
- troca travessão, meia-risca, aspas e apóstrofo tipográficos por hífen e aspas retas nos .docx.

O .tex passa por um pre-processamento antes do pandoc: tira o preambulo, fica com o ramo cego,
troca as figuras pgfplots pelo PNG gerado junto e transforma \\aberto e \\missing em texto
marcado, para o coautor ver o buraco no Word.
"""
from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from pathlib import Path

SAIDA = Path("../build_abc")
CSL = "refs/vancouver-superscript.csl"
LIMITE_PALAVRAS = 5000
LIMITE_VISUAIS = 8


def preprocessar(tex: str) -> str:
    tex = tex.replace("\\input{../paper/preamble}", "")
    # o ABC revisa às cegas: \ifdefined\BLIND A \else B \fi -> A ; \ifdefined\BLIND A \fi -> A
    tex = re.sub(r"\\ifdefined\\BLIND(.*?)\\else(.*?)\\fi", r"\1", tex, flags=re.S)
    tex = re.sub(r"\\ifdefined\\BLIND(.*?)\\fi", r"\1", tex, flags=re.S)
    tex = re.sub(r"\\input\{\.\./paper/figures/(\w+)\}",
                 r"\\includegraphics[width=\\textwidth]{../paper/figures/\1.png}", tex)
    tex = re.sub(r"\\(aberto|missing)\{([^}]*)\}", r"\\textbf{[OPEN: \2]}", tex)
    tex = re.sub(r"\\input\{(tables/\w+)\}",
                 lambda m: Path(m.group(1) + ".tex").read_text(encoding="utf-8"), tex)
    return tex


def numerar(tex: str, prefixo: str = "") -> dict[str, str]:
    """Numero de cada tabela e figura pela ordem no .tex (S1, S2... no suplementar)."""
    tex = preprocessar(tex)
    tex = re.sub(r"\\input\{\.\./paper/figures/(\w+)\}",
                 lambda m: Path(f"../paper/figures/{m.group(1)}.tex").read_text(encoding="utf-8"),
                 tex)
    numeros: dict[str, str] = {}
    for env in ("table", "figure"):
        blocos = re.findall(rf"\\begin\{{{env}\}}(.*?)\\end\{{{env}\}}", tex, flags=re.S)
        for i, bloco in enumerate(blocos, 1):
            for rotulo in re.findall(r"\\label\{([^}]+)\}", bloco):
                numeros[rotulo] = f"{prefixo}{i}"
    for i, rotulo in enumerate(re.findall(r"\\section\{[^}]*\}\\label\{([^}]+)\}", tex), 1):
        numeros[rotulo] = f"{prefixo}{i}"
    return numeros


def resolver_refs_externas(tex: str, numeros: dict[str, str]) -> str:
    """Troca \\ref de rotulos do outro arquivo pelo numero, ja que o pandoc nao os ve."""
    return re.sub(r"\\ref\{([^}]+)\}",
                  lambda m: numeros.get(m.group(1), m.group(0)), tex)


def pandoc(src: Path, out: Path, extra: list[str] | None = None) -> int:
    cmd = ["pandoc", str(src), "-o", str(out), "--from=latex", "--citeproc",
           "--bibliography=refs/references.bib", f"--csl={CSL}",
           "--resource-path=.:..:../paper", *(extra or [])]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stderr.strip():
        print(r.stderr.strip()[:2000])
    return r.returncode


TIPOGRAFIA = {"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'",
              "\u201c": '"', "\u201d": '"', "\u2026": "..."}


def limpar_tipografia(docx: Path) -> None:
    """Hífen e aspas retas no lugar dos tipográficos que o pandoc e o CSL põem (faixas de
    página, I00-I99, apóstrofos). Hífen nas páginas é também o padrão NLM."""
    tmp = docx.with_suffix(".tmp")
    with zipfile.ZipFile(docx) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            dados = zin.read(item.filename)
            if item.filename.startswith("word/") and item.filename.endswith(".xml"):
                txt = dados.decode("utf-8")
                for de, para in TIPOGRAFIA.items():
                    txt = txt.replace(de, para)
                dados = txt.encode("utf-8")
            zout.writestr(item, dados)
    tmp.replace(docx)


def contar(docx: Path) -> tuple[int, int, int]:
    """Palavras de tudo o que o Word mostra (titulo, autores, texto, legendas, tabelas,
    referencias). --standalone faz o pandoc incluir o bloco de titulo, que ele le como metadado."""
    txt = subprocess.run(["pandoc", str(docx), "-t", "plain", "--wrap=none", "--standalone"],
                         capture_output=True, text=True, check=True).stdout
    palavras = len(re.findall(r"\S+", txt))
    xml = subprocess.run(["unzip", "-p", str(docx), "word/document.xml"],
                         capture_output=True, text=True, check=True).stdout
    return palavras, xml.count("<w:tbl>"), xml.count("<pic:pic")


def main() -> int:
    SAIDA.mkdir(exist_ok=True)
    principal = Path("manuscript.tex").read_text(encoding="utf-8")
    principal = principal.replace("\\input{supplement}", "")
    supl = Path("supplement.tex").read_text(encoding="utf-8")

    # cada arquivo cita tabelas e figuras do outro: resolve esses \ref pelo numero; no
    # suplementar resolve tambem os proprios, porque o pandoc numeraria 1, 2... sem o S
    num_principal = numerar(principal)
    num_supl = numerar(supl, "S")
    src_m = SAIDA / "_manuscript_src.tex"
    src_m.write_text(resolver_refs_externas(preprocessar(principal), num_supl), encoding="utf-8")
    src_s = SAIDA / "_supplement_src.tex"
    src_s.write_text(resolver_refs_externas(preprocessar(supl), {**num_principal, **num_supl}), encoding="utf-8")

    rc = pandoc(src_m, SAIDA / "manuscript_abc.docx", ["--number-sections"])
    rc |= pandoc(src_s, SAIDA / "supplement_abc.docx")
    src_c = SAIDA / "_cover_letter_src.tex"
    src_c.write_text(preprocessar(Path("cover_letter_abc.tex").read_text(encoding="utf-8")),
                     encoding="utf-8")
    rc |= pandoc(src_c, SAIDA / "cover_letter_abc.docx")

    # a página de título conta no limite e leva o total: gera com um número provisório do
    # mesmo tamanho, conta, e gera de novo com o total
    titulo = preprocessar(Path("title_page_abc.tex").read_text(encoding="utf-8"))
    src_t = SAIDA / "_title_page_src.tex"
    src_t.write_text(titulo.replace("PALAVRASTOTAL", "0000"), encoding="utf-8")
    rc |= pandoc(src_t, SAIDA / "title_page_abc.docx")
    if rc:
        print("pandoc falhou")
        return rc

    palavras_m, tabelas, figuras = contar(SAIDA / "manuscript_abc.docx")
    palavras_t, _, _ = contar(SAIDA / "title_page_abc.docx")
    palavras = palavras_m + palavras_t
    src_t.write_text(titulo.replace("PALAVRASTOTAL", f"{palavras:,}"), encoding="utf-8")
    pandoc(src_t, SAIDA / "title_page_abc.docx")
    # checklist RECORD: arquivo à parte, fora da contagem de palavras
    subprocess.run(["pandoc", "checklist_record_abc.md", "-o",
                    str(SAIDA / "checklist_record_abc.docx")], check=True)
    for nome in ("manuscript_abc", "supplement_abc", "title_page_abc", "cover_letter_abc",
                 "checklist_record_abc"):
        limpar_tipografia(SAIDA / f"{nome}.docx")

    visuais = tabelas + figuras
    print(f"manuscript_abc.docx {palavras_m} + title_page_abc.docx {palavras_t} = {palavras} "
          f"palavras (limite {LIMITE_PALAVRAS}), "
          f"{tabelas} tabelas + {figuras} figuras = {visuais} (limite {LIMITE_VISUAIS})")
    ok = palavras <= LIMITE_PALAVRAS and visuais <= LIMITE_VISUAIS
    print("dentro dos limites" if ok else "ACIMA DO LIMITE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
