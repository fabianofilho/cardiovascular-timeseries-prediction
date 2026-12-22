"""Confere o CSV de populacao por UF, ano, sexo e faixa (saida de v2_baixa_populacao.py).

Checagens: 27 UFs x 14 anos (2010-2023) x 2 sexos, cada combinacao com as faixas <60, 60-79,
80+ e total, sem lacuna nem duplicata; populacao inteira e positiva; soma das tres faixas
igual ao total em cada UF, ano e sexo (e portanto em cada UF e ano).

Uso: python scripts/v2_confere_populacao.py [caminho.csv]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

CSV = Path("results/series/populacao_uf_ano_sexo_faixa_2010_2023.csv")
UFS = set("AC AL AM AP BA CE DF ES GO MA MG MS MT PA PB PE PI PR RJ RN RO RR RS SC SE SP TO".split())
ANOS = set(range(2010, 2024))
SEXOS = {"M", "F"}
FAIXAS = ["<60", "60-79", "80+"]


def confere(df: pd.DataFrame) -> list[str]:
    erros = []
    if set(df["uf"]) != UFS:
        erros.append(f"UFs: faltam {UFS - set(df['uf'])}, sobram {set(df['uf']) - UFS}")
    if set(df["ano"]) != ANOS:
        erros.append(f"anos: faltam {ANOS - set(df['ano'])}, sobram {set(df['ano']) - ANOS}")
    if set(df["sexo"]) != SEXOS:
        erros.append(f"sexos: {set(df['sexo'])}")
    if set(df["faixa"]) != set(FAIXAS) | {"total"}:
        erros.append(f"faixas: {set(df['faixa'])}")
    if df["populacao"].isna().any() or (df["populacao"] <= 0).any():
        erros.append("populacao vazia ou nao positiva")
    chaves = ["uf", "ano", "sexo", "faixa"]
    dup = df.duplicated(chaves).sum()
    if dup:
        erros.append(f"{dup} linhas duplicadas")
    esperado = pd.MultiIndex.from_product([sorted(UFS), sorted(ANOS), sorted(SEXOS), FAIXAS + ["total"]], names=chaves)
    faltam = esperado.difference(df.set_index(chaves).index)
    if len(faltam):
        erros.append(f"{len(faltam)} combinacoes faltando, ex. {list(faltam[:3])}")

    largo = df.pivot_table(index=["uf", "ano", "sexo"], columns="faixa", values="populacao", aggfunc="sum")
    dif = largo[FAIXAS].sum(axis=1) - largo["total"]
    if (dif != 0).any():
        erros.append(f"soma das faixas difere do total em {(dif != 0).sum()} UF x ano x sexo")
    por_uf_ano = largo.groupby(["uf", "ano"]).sum()
    if (por_uf_ano[FAIXAS].sum(axis=1) != por_uf_ano["total"]).any():
        erros.append("soma das faixas difere do total em alguma UF x ano")
    return erros


def main() -> int:
    caminho = Path(sys.argv[1]) if len(sys.argv) > 1 else CSV
    df = pd.read_csv(caminho)
    n_comb = df[["uf", "ano", "sexo"]].drop_duplicates().shape[0]
    print(f"{caminho}: {len(df)} linhas; {df['uf'].nunique()} UFs x {df['ano'].nunique()} anos x "
          f"{df['sexo'].nunique()} sexos = {n_comb} combinacoes, {df['faixa'].nunique()} faixas cada")
    erros = confere(df)
    for e in erros:
        print(f"[FALHA] {e}")
    if erros:
        return 1
    print("[OK] sem lacuna, sem duplicata; soma de <60, 60-79 e 80+ igual ao total em todas as UF x ano x sexo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
