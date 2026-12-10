"""Baixa as estimativas POPSVS (DataSUS/IBGE) e agrega por UF, ano, sexo e faixa etaria (v2, LAB-300).

Fonte: ftp.datasus.gov.br/dissemin/publicos/IBGE/POPSVS/POPSBRaa.zip, um DBF por ano com
populacao por municipio, sexo (1 masculino, 2 feminino) e idade simples (000 a 079, 080 = 80+).
Grava so o agregado em results/series/ e apaga o ZIP e o DBF de cada ano depois de agregar.

Faixas da v2 (docs/plano_v2_escopo_ampliado.md): <60, 60-79, 80+ e total.

Uso: python scripts/v2_baixa_populacao.py [--years 2010-2023] [--manter-brutos]
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from dbfread import DBF

URL = "ftp://ftp.datasus.gov.br/dissemin/publicos/IBGE/POPSVS/POPSBR{aa}.zip"
RAW = Path("data/raw/popsvs")
SAIDA_DIR = Path("results/series")


def saida(ini: int, fim: int) -> Path:
    """Nome do CSV segue o intervalo pedido, para --years diferente nao sobrescrever o versionado."""
    return SAIDA_DIR / f"populacao_uf_ano_sexo_faixa_{ini}_{fim}.csv"

COD_UF = {
    11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO",
    21: "MA", 22: "PI", 23: "CE", 24: "RN", 25: "PB", 26: "PE", 27: "AL", 28: "SE", 29: "BA",
    31: "MG", 32: "ES", 33: "RJ", 35: "SP", 41: "PR", 42: "SC", 43: "RS",
    50: "MS", 51: "MT", 52: "GO", 53: "DF",
}
SEXO = {"1": "M", "2": "F"}


def faixa(idade: int) -> str:
    if idade < 60:
        return "<60"
    if idade < 80:
        return "60-79"
    return "80+"


def baixa(ano: int) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    zp = RAW / f"POPSBR{ano % 100:02d}.zip"
    if not zp.exists():
        urllib.request.urlretrieve(URL.format(aa=f"{ano % 100:02d}"), zp)
    with zipfile.ZipFile(zp) as z:
        nomes = [n for n in z.namelist() if n.lower().endswith(".dbf")]
        if len(nomes) != 1:
            raise ValueError(f"{zp.name}: esperava 1 DBF, achei {nomes}")
        z.extract(nomes[0], RAW)
    return RAW / nomes[0]


def agrega(dbf: Path, ano: int) -> pd.DataFrame:
    df = pd.DataFrame(iter(DBF(dbf)))
    anos = set(df["ANO"].astype(int))
    if anos != {ano}:
        raise ValueError(f"{dbf.name}: ANO {anos}, esperado {ano}")
    idade = df["IDADE"].astype(int)
    if idade.min() != 0 or idade.max() != 80:
        raise ValueError(f"{dbf.name}: IDADE de {idade.min()} a {idade.max()}, esperado 0 a 80")
    if set(df["SEXO"]) != set(SEXO):
        raise ValueError(f"{dbf.name}: SEXO {set(df['SEXO'])}")
    cod = df["COD_MUN"].str[:2].astype(int)
    if not set(cod) <= set(COD_UF):
        raise ValueError(f"{dbf.name}: codigos de UF fora da tabela: {set(cod) - set(COD_UF)}")
    base = pd.DataFrame({
        "cod_uf": cod, "uf": cod.map(COD_UF), "ano": ano,
        "sexo": df["SEXO"].map(SEXO), "faixa": idade.map(faixa), "populacao": df["POP"].astype("int64"),
    })
    chaves = ["cod_uf", "uf", "ano", "sexo"]
    por_faixa = base.groupby(chaves + ["faixa"], as_index=False)["populacao"].sum()
    total = base.groupby(chaves, as_index=False)["populacao"].sum().assign(faixa="total")
    print(f"[OK] {ano}: {len(df)} linhas, populacao {base['populacao'].sum():,}")
    return pd.concat([por_faixa, total], ignore_index=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--years", default="2010-2023", help="intervalo, ex. 2010-2023")
    p.add_argument("--manter-brutos", action="store_true", help="nao apaga ZIP e DBF")
    args = p.parse_args()
    ini, fim = (int(x) for x in args.years.split("-"))

    partes = []
    for ano in range(ini, fim + 1):
        dbf = baixa(ano)
        partes.append(agrega(dbf, ano))
        if not args.manter_brutos:
            dbf.unlink()
            (RAW / f"POPSBR{ano % 100:02d}.zip").unlink()

    out = pd.concat(partes, ignore_index=True)
    ordem = {"<60": 0, "60-79": 1, "80+": 2, "total": 3}
    out = out.sort_values(["ano", "cod_uf", "sexo", "faixa"], key=lambda s: s.map(ordem) if s.name == "faixa" else s)
    out = out[["ano", "cod_uf", "uf", "sexo", "faixa", "populacao"]]
    destino = saida(ini, fim)
    destino.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(destino, index=False)
    print(f"{len(out)} linhas em {destino}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
