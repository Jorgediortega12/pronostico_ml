"""Banda de incertidumbre (`api/services/forecast_intervalos.py`, tabla `api/models/intervalos.json`)."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from api.services import forecast_intervalos as fi
from training.common import intervalos as gen


def _fechas(start="2026-01-31", n=12):
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, periods=n, freq="ME")]


@pytest.mark.parametrize("mid", [1, 2, 3, 4])
def test_forma_y_alineacion(mid):
    f = _fechas()
    r = fi.build_intervalo(mid, f, [700.0] * 12)
    assert r["nivel"] == 0.25 and isinstance(r["metodo"], str) and isinstance(r["aviso"], str)
    for k in ("horizonte", "rel_inferior", "rel_superior"):
        assert len(r[k]) == len(f)
    assert r["horizonte"] == list(range(1, 13))
    assert all(a < 0 < b for a, b in zip(r["rel_inferior"], r["rel_superior"]))


@pytest.mark.parametrize("mid", [1, 2, 3, 4])
def test_ensancha_con_el_horizonte(mid):
    r = fi.build_intervalo(mid, _fechas(n=30), [1.0] * 30)
    w = [b - a for a, b in zip(r["rel_inferior"], r["rel_superior"])]
    assert all(w[i] <= w[i + 1] + 1e-12 for i in range(len(w) - 1))
    assert w[-1] > w[0]


def test_null_donde_no_hay_pronostico():
    r = fi.build_intervalo(1, _fechas(n=4), [1.0, None, float("nan"), 2.0])
    assert r["rel_inferior"][1] is None and r["rel_superior"][2] is None and r["horizonte"][1] is None
    assert r["rel_inferior"][0] is not None and r["horizonte"][3] == 4


def test_se_muestra_tambien_con_demanda_real():
    # la banda depende solo del pronóstico: no hay lógica que la quite en meses con real
    r = fi.build_intervalo(4, _fechas(n=3), [5.0, 5.0, 5.0])
    assert all(x is not None for x in r["rel_inferior"])


def test_tramo_sin_muestra_hereda_vecino_y_lo_marca():
    tabla = copy.deepcopy(fi._tabla())
    m = tabla["modelos"]["1"]
    m["tramos"][3].update(n=3, heredado_de=7, rel_inferior=m["tramos"][2]["rel_inferior"],
                          rel_superior=m["tramos"][2]["rel_superior"])
    r = fi.build_intervalo(1, _fechas(n=14), [1.0] * 14, tabla=tabla)
    assert r["rel_inferior"][13] == r["rel_inferior"][8]
    assert "hereda" in r["aviso"] and "Muestra insuficiente" in r["metodo"]


def test_generador_hereda_tramo_con_poca_muestra(tmp_path):
    d = pd.read_csv(gen.ROOT / gen.FUENTES[1][1])
    d = d[(d["modelo"] == "rf_v2") & (d["h"] <= 12)]  # sin h >= 13
    (tmp_path / "docs/work/02_rfxgb").mkdir(parents=True)
    d.to_csv(tmp_path / gen.FUENTES[1][1], index=False)
    r = gen.calcular_modelo(1, root=tmp_path)
    t = r["tramos"][3]
    assert t["n"] == 0 and t["heredado_de"] == 7
    assert t["rel_inferior"] == r["tramos"][2]["rel_inferior"]


def test_bandas_no_degeneradas_y_json_versionado_consistente():
    t = fi._tabla()
    assert t["nivel"] == 0.25 and set(t["modelos"]) == {"1", "2", "3", "4"}
    for m in t["modelos"].values():
        assert m["n_total"] >= 500
        for tr in m["tramos"]:
            assert tr["rel_inferior"] < 0 < tr["rel_superior"] and tr["n"] >= 30


def test_flag_off_no_devuelve_nada(monkeypatch):
    monkeypatch.setenv("FORECAST_INTERVALOS", "off")
    assert fi.build_intervalo(1, _fechas(), [1.0] * 12) is None


def test_modelo_no_aplicable_o_vacio():
    assert fi.build_intervalo(7, _fechas(), [1.0] * 12) is None
    assert fi.build_intervalo(1, [], []) is None
    assert fi.build_intervalo(1, _fechas(n=2), [None, None]) is None


def test_sin_nan_json_estricto():
    r = fi.build_intervalo(2, _fechas(n=5), [1.0, np.nan, 2.0, None, 3.0])
    json.dumps(r, allow_nan=False)
