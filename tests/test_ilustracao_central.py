"""A Ilustracao Central mostra os mesmos numeros do manuscrito do ABC."""
import importlib.util
import json
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
pytest.importorskip("matplotlib")
spec = importlib.util.spec_from_file_location(
    "ilustracao", RAIZ / "paper_abc/build_ilustracao_central.py")
ilustracao = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ilustracao)


def test_numeros_da_figura_estao_no_manuscrito():
    v = json.loads((RAIZ / "paper/verified_numbers.json").read_text(encoding="utf-8"))
    t = ilustracao.textos(v)
    ms = (RAIZ / "paper_abc/manuscript.tex").read_text(encoding="utf-8")
    ms = " ".join(ms.replace("{,}", ",").replace("\\%", "%").split())
    tab4 = (RAIZ / "paper_abc/tables/tab4_janela.tex").read_text(encoding="utf-8")
    assert "sMAPE of {prophet}, {sarima} and {timesfm}".format(**t["smape"]) in ms
    assert "SARIMA intervals covered {sarima} of".format(**t["cobertura"]) in ms
    assert t["cobertura"]["prophet"] in ms
    assert t["dentro"] == {"sarima": 17, "prophet": 15}
    assert "about seventeen times with SARIMA and fifteen with Prophet" in ms
    assert t["serie"].split()[0] in ms
    for m, nome in (("sarima", "SARIMA"), ("timesfm", "TimesFM")):
        cheio, curto = (x.rstrip("%") for x in t["janela"][m])
        assert f"{nome} & {cheio} & {curto} &" in tab4
