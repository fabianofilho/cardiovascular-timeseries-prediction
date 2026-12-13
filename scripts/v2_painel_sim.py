"""Painel mensal do SIM da v2: 27 UFs x 4 causas x 6 estratos, 2010-2023, contagem e taxa.

Passo 3 de docs/plano_v2_escopo_ampliado.md (LAB-300). Le os DBC de data/raw/cache baixados
por scripts/v2_baixa_sim_ufs.py e so roda com o manifesto completo (378 de 378 UF x ano
decodificados): painel parcial nao sai. Denominador: POPSVS de
results/series/populacao_uf_ano_sexo_faixa_2010_2023.csv (decisao do PR 46).

Causas (CAUSABAS, tres primeiros caracteres): isquemica I20-I25, cerebrovascular I60-I69,
insuficiencia cardiaca I50, hipertensiva I10-I15. Estratos: total, sexo (M, F) e faixa
etaria (<60, 60-79, 80+, ambos os sexos). Obito com sexo ignorado entra no total e na
faixa; com idade ignorada entra no total e no sexo. A taxa e mensal: obitos do mes por
100 mil habitantes da populacao do ano (sem anualizar).

Saidas:
- results/series/painel_sim_uf_causa_estrato_2010_2023.csv (agregado, versionado)
- results/series/painel_sim_metadata_2010_2023.json (contagens de controle)
- data/processed/v2_sim_obitos_4causas.csv.gz (uma linha por obito, so uf, ano, mes,
  causabas, causa, sexo e faixa; fora do git) para a validacao por serie

Uso: python scripts/v2_painel_sim.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_baixa_sim_ufs import CACHE, MANIFESTO, UFS  # noqa: E402

ANOS = list(range(2010, 2024))
POP_CSV = Path("results/series/populacao_uf_ano_sexo_faixa_2010_2023.csv")
SAIDA = Path("results/series/painel_sim_uf_causa_estrato_2010_2023.csv")
META = Path("results/series/painel_sim_metadata_2010_2023.json")
REDUZIDO = Path("data/processed/v2_sim_obitos_4causas.csv.gz")

CAUSAS = {
    "isquemica": ("I20", "I25"),
    "cerebrovascular": ("I60", "I69"),
    "insuf_cardiaca": ("I50", "I50"),
    "hipertensiva": ("I10", "I15"),
}
FAIXAS = ["<60", "60-79", "80+"]
ESTRATOS = ["total", "sexo_M", "sexo_F"] + [f"faixa_{f}" for f in FAIXAS]


def causa(cid: str) -> str | None:
    c = str(cid).strip().upper()[:3]
    for nome, (ini, fim) in CAUSAS.items():
        if ini <= c <= fim and len(c) == 3:
            return nome
    return None


def idade_anos(codigo) -> float:
    """IDADE do SIM: 1o digito e a unidade (0 minuto, 1 hora, 2 dia, 3 mes, 4 ano,
    5 = 100 anos ou mais), os dois seguintes o valor. Outro digito (9) e ignorado."""
    s = str(codigo).strip()
    if len(s) != 3 or not s.isdigit():
        return np.nan
    unidade, valor = s[0], int(s[1:])
    if unidade in "0123":
        return 0.0
    if unidade == "4":
        return float(valor)
    if unidade == "5":
        return 100.0 + valor
    return np.nan


def faixa(anos: float) -> str | None:
    if pd.isna(anos):
        return None
    return "<60" if anos < 60 else ("60-79" if anos < 80 else "80+")


def sexo(codigo) -> str | None:
    return {"1": "M", "2": "F"}.get(str(codigo).strip())


def reduz(df: pd.DataFrame, uf: str, ano: int) -> tuple[pd.DataFrame, dict]:
    """Uma linha por obito das 4 causas, com mes, sexo e faixa; devolve tambem o controle."""
    w = pd.DataFrame({"causabas": df["CAUSABAS"].astype(str).str.strip().str.upper()})
    w["causa"] = w["causabas"].map(causa)
    w = w.assign(dtobito=df["DTOBITO"].astype(str).str.strip(), idade=df["IDADE"], sexo_cod=df["SEXO"])
    w = w[w["causa"].notna()]
    data = pd.to_datetime(w["dtobito"], format="%d%m%Y", errors="coerce")
    controle = {
        "linhas_arquivo": int(len(df)),
        "obitos_4causas": int(len(w)),
        "data_invalida": int(data.isna().sum()),
        "ano_diferente": int((data.notna() & (data.dt.year != ano)).sum()),
    }
    ok = data.notna() & (data.dt.year == ano)
    w, data = w[ok], data[ok]
    out = pd.DataFrame({
        "uf": uf, "ano": ano, "mes": data.dt.month.astype(int),
        "causabas": w["causabas"], "causa": w["causa"],
        "sexo": w["sexo_cod"].map(sexo), "faixa": w["idade"].map(idade_anos).map(faixa),
    })
    controle["sexo_ignorado"] = int(out["sexo"].isna().sum())
    controle["idade_ignorada"] = int(out["faixa"].isna().sum())
    return out.reset_index(drop=True), controle


def denominadores(pop: pd.DataFrame) -> pd.DataFrame:
    """POPSVS por UF, ano e estrato do painel (ambos os sexos = M + F)."""
    tot = pop[pop["faixa"] == "total"]
    partes = [
        tot.groupby(["uf", "ano"], as_index=False)["populacao"].sum().assign(estrato="total"),
        tot.assign(estrato="sexo_" + tot["sexo"])[["uf", "ano", "populacao", "estrato"]],
    ]
    fx = pop[pop["faixa"].isin(FAIXAS)]
    fx = fx.groupby(["uf", "ano", "faixa"], as_index=False)["populacao"].sum()
    partes.append(fx.assign(estrato="faixa_" + fx["faixa"])[["uf", "ano", "populacao", "estrato"]])
    return pd.concat(partes, ignore_index=True)[["uf", "ano", "estrato", "populacao"]]


def marca_estratos(obitos: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por obito e estrato a que ele pertence (total sempre; sexo e faixa se conhecidos)."""
    partes = [obitos.assign(estrato="total")]
    s = obitos[obitos["sexo"].notna()]
    partes.append(s.assign(estrato="sexo_" + s["sexo"]))
    f = obitos[obitos["faixa"].notna()]
    partes.append(f.assign(estrato="faixa_" + f["faixa"]))
    return pd.concat(partes, ignore_index=True)


def monta_painel(obitos: pd.DataFrame, pop: pd.DataFrame, ufs=UFS, anos=ANOS) -> pd.DataFrame:
    cont = (marca_estratos(obitos).groupby(["uf", "causa", "estrato", "ano", "mes"])
            .size().rename("obitos"))
    grade = pd.MultiIndex.from_product(
        [list(ufs), list(CAUSAS), ESTRATOS, list(anos), range(1, 13)],
        names=["uf", "causa", "estrato", "ano", "mes"])
    painel = cont.reindex(grade, fill_value=0).reset_index()
    painel = painel.merge(denominadores(pop), on=["uf", "ano", "estrato"], how="left", validate="many_to_one")
    painel["date"] = pd.to_datetime(dict(year=painel["ano"], month=painel["mes"], day=1)).dt.strftime("%Y-%m-%d")
    painel["taxa_100mil"] = (painel["obitos"] / painel["populacao"] * 1e5).round(6)
    return painel[["uf", "causa", "estrato", "date", "obitos", "populacao", "taxa_100mil"]]


def confere_painel(painel: pd.DataFrame, ufs=UFS, anos=ANOS) -> list[str]:
    erros = []
    n = len(ufs) * len(CAUSAS) * len(ESTRATOS) * len(anos) * 12
    if len(painel) != n:
        erros.append(f"{len(painel)} linhas, esperado {n}")
    chaves = ["uf", "causa", "estrato", "date"]
    if painel.duplicated(chaves).any():
        erros.append("linhas duplicadas")
    if painel["populacao"].isna().any() or (painel["populacao"] <= 0).any():
        erros.append("populacao ausente ou nao positiva")
    if painel[["obitos", "taxa_100mil"]].isna().any().any() or (painel["obitos"] < 0).any():
        erros.append("obitos ou taxa ausente ou negativa")
    w = painel.pivot_table(index=["uf", "causa", "date"], columns="estrato", values="obitos")
    if (w["sexo_M"] + w["sexo_F"] > w["total"]).any():
        erros.append("M + F maior que o total")
    if (w[[f"faixa_{f}" for f in FAIXAS]].sum(axis=1) > w["total"]).any():
        erros.append("soma das faixas maior que o total")
    return erros


def manifesto_faltando(manifesto: dict, ufs=UFS, anos=ANOS) -> list[str]:
    return [f"{u}-{a}" for u in ufs for a in anos if not manifesto.get(f"{u}-{a}", {}).get("ok")]


def main() -> int:
    from extract_sim_real import decode_dbc

    manifesto = json.loads(MANIFESTO.read_text()) if MANIFESTO.exists() else {}
    faltando = manifesto_faltando(manifesto)
    if faltando:
        print(f"[ERRO] manifesto incompleto, painel nao gerado. Faltam {len(faltando)}: {faltando}")
        return 1

    partes, controle = [], {}
    for uf in UFS:
        for ano in ANOS:
            df = decode_dbc(CACHE / f"DO{uf}{ano}.dbc")
            if len(df) != manifesto[f"{uf}-{ano}"]["linhas"]:
                print(f"[ERRO] {uf}-{ano}: {len(df)} linhas, manifesto diz {manifesto[f'{uf}-{ano}']['linhas']}")
                return 1
            red, controle[f"{uf}-{ano}"] = reduz(df, uf, ano)
            partes.append(red)
    obitos = pd.concat(partes, ignore_index=True)
    REDUZIDO.parent.mkdir(parents=True, exist_ok=True)
    obitos.to_csv(REDUZIDO, index=False)

    painel = monta_painel(obitos, pd.read_csv(POP_CSV))
    erros = confere_painel(painel)
    if erros:
        print(f"[ERRO] conferencia do painel: {erros}")
        return 1
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    painel.to_csv(SAIDA, index=False)

    soma = {k: sum(c[k] for c in controle.values()) for k in next(iter(controle.values()))}
    meta = {
        "source": "SIM", "synthetic": False, "gerado_utc": datetime.now(timezone.utc).isoformat(),
        "anos": [ANOS[0], ANOS[-1]], "ufs": len(UFS), "causas": {k: f"{a}-{b}" for k, (a, b) in CAUSAS.items()},
        "estratos": ESTRATOS, "denominador": str(POP_CSV), "series": int(painel.groupby(["uf", "causa", "estrato"]).ngroups),
        "linhas_painel": int(len(painel)), "controle_total": soma,
        "obitos_por_causa": obitos["causa"].value_counts().sort_index().to_dict(),
        "controle_por_uf_ano": controle,
    }
    META.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(f"[OK] {meta['series']} series, {len(painel)} linhas em {SAIDA}; controle {soma}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
