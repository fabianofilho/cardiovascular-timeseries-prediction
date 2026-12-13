"""Roda scripts/validate_real_dataset.py em cada serie do painel do SIM e consolida o resultado.

Para cada serie (UF x causa x estrato) monta em data/processed/v2_validacao/ (fora do git)
o CSV bruto com o CAUSABAS dos obitos daquela serie, a serie mensal de contagem (date,
value) e chama o validador como subprocesso, sem mudar nada nele. O consolidado vai para
results/painel_sim_validacao_2010_2023.json: quantas passaram e, para as que nao passaram,
quais checagens falharam e em que meses.

Uso: python scripts/v2_valida_painel.py [--workers 12]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_painel_sim import META, REDUZIDO, SAIDA, marca_estratos  # noqa: E402

PASTA = Path("data/processed/v2_validacao")
CONSOLIDADO = Path("results/painel_sim_validacao_2010_2023.json")
VALIDADOR = Path(__file__).resolve().parent / "validate_real_dataset.py"


def valida(chave: tuple[str, str, str], raw: Path, serie: Path) -> dict:
    rel = PASTA / "relatorios" / f"{'_'.join(chave)}.json"
    rel.parent.mkdir(parents=True, exist_ok=True)
    rel.unlink(missing_ok=True)
    proc = subprocess.run(
        [sys.executable, str(VALIDADOR), "--raw-csv", str(raw), "--series-csv", str(serie),
         "--meta-json", str(META), "--min-series-points", "168", "--expected-cid-prefix", "I",
         "--report-output", str(rel)],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "src"},
    )
    if not rel.exists():
        return {"uf": chave[0], "causa": chave[1], "estrato": chave[2], "passed": False,
                "falhas": ["validador nao gerou relatorio"], "stderr": proc.stderr[-500:]}
    r = json.loads(rel.read_text())
    return {"uf": chave[0], "causa": chave[1], "estrato": chave[2], "passed": r["passed"] and proc.returncode == 0,
            "falhas": [k for k, v in r["checks"].items() if not v],
            "meses_zerados": r["series_detail"].get("periodos_zerados", [])}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()

    painel = pd.read_csv(SAIDA)
    obitos = marca_estratos(pd.read_csv(REDUZIDO))
    por_serie = {k: g["causabas"] for k, g in obitos.groupby(["uf", "causa", "estrato"])}
    PASTA.mkdir(parents=True, exist_ok=True)

    tarefas = []
    for chave, g in painel.groupby(["uf", "causa", "estrato"]):
        nome = "_".join(chave)
        raw, serie = PASTA / f"{nome}_raw.csv", PASTA / f"{nome}_serie.csv"
        por_serie.get(chave, pd.Series(dtype=str)).rename("CAUSABAS").to_frame().to_csv(raw, index=False)
        g[["date", "obitos"]].rename(columns={"obitos": "value"}).to_csv(serie, index=False)
        tarefas.append((chave, raw, serie))

    with ThreadPoolExecutor(args.workers) as ex:
        resultados = list(ex.map(lambda t: valida(*t), tarefas))

    reprovadas = [r for r in resultados if not r["passed"]]
    contagem_falhas: dict[str, int] = {}
    for r in reprovadas:
        for f in r["falhas"]:
            contagem_falhas[f] = contagem_falhas.get(f, 0) + 1
    out = {
        "validador": "scripts/validate_real_dataset.py (sem alteracao), --min-series-points 168",
        "series": len(resultados), "aprovadas": len(resultados) - len(reprovadas),
        "reprovadas": len(reprovadas), "falhas_por_checagem": contagem_falhas,
        "detalhe_reprovadas": sorted(reprovadas, key=lambda r: (r["uf"], r["causa"], r["estrato"])),
    }
    CONSOLIDADO.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{out['aprovadas']} de {out['series']} series aprovadas; falhas por checagem: {contagem_falhas or 'nenhuma'}")
    return 0 if not reprovadas else 1


if __name__ == "__main__":
    sys.exit(main())
