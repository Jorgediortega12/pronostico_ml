"""CLIMA_NIVEL_VENTANA: deteccion de quiebre de nivel dentro de la ventana (solo id 4)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from api.services import forecast_nivel_ventana as nv
from api.services.forecast_enso import json_safe


def _df(n=12, step_from=None, step=0.0, real_until=None, noise=0.0, start="2026-01-01", seed=0, **over):
    rng = np.random.default_rng(seed)
    fechas = pd.date_range(start, periods=n, freq="MS")
    pred = np.full(n, 100.0)
    r = rng.normal(0, noise, n) if noise else np.zeros(n)
    if step_from is not None:
        r = r + np.where(np.arange(n) >= step_from, step, 0.0)
    real = pred * np.exp(r)
    if real_until is not None:
        real[real_until:] = np.nan
    d = pd.DataFrame({"fecha": fechas, "prediccion_cruda": pred, "prediccion": pred, "valor_real": real,
                      "post_division": False, "override_aplicado": False})
    for k, v in over.items():
        d[k] = v
    return d


def test_sin_escalon_es_identidad():
    f, info = nv.compute(_df(noise=0.005), 1.0)
    assert not info["activo"] and (f == 1.0).all() and info["aviso"] is None


def test_con_escalon_detecta_el_mes_y_corrige_observados_y_futuros():
    d = _df(n=14, step_from=4, step=0.08, real_until=10)  # real ene..oct, futuros nov-feb
    f, info = nv.compute(d, 1.0)
    assert info["activo"] and info["mes_quiebre"] == "2026-05"
    assert (f.iloc[:4] == 1.0).all()
    assert 1.05 < f.iloc[4] <= 1.08 + 1e-9
    assert np.allclose(f.iloc[4:10], f.iloc[4])             # observados: factor completo
    assert f.iloc[10] == pytest.approx(f.iloc[4])           # primer futuro: horizonte 1
    assert f.iloc[11] < f.iloc[10] and f.iloc[13] < f.iloc[12] and f.iloc[13] > 1.0  # amortiguado
    assert "re-anclaje" in info["aviso"] and "2026-05" in info["aviso"]


def test_factor_acotado_a_12_pct():
    f, info = nv.compute(_df(step_from=5, step=0.30), 1.0)
    assert info["activo"] and info["factor_acotado"]
    assert f.max() == pytest.approx(1.12, abs=1e-9)


def test_overrides_y_covid_excluidos():
    d = _df(step_from=5, step=0.08)
    d["override_aplicado"] = [False, True] + [False] * 10
    d.loc[1, "valor_real"] = 1e6  # dato absurdo en el mes con override: no debe contar
    f, info = nv.compute(d, 1.0)
    assert info["activo"] and info["meses_observados"] == 11 and f.iloc[1] == 1.0
    c = _df(n=12, start="2020-06-01", step_from=None)  # COVID jun-2020..feb-2021 se excluye
    _, info2 = nv.compute(c, 1.0)
    assert not info2["activo"] and info2["meses_observados"] == 3


def test_requisitos_minimos():
    _, i1 = nv.compute(_df(step_from=3, step=0.08, real_until=5), 1.0)       # 5 observados
    assert not i1["activo"] and "menos de 6" in i1["motivo"]
    _, i2 = nv.compute(_df(step_from=9, step=0.08, real_until=10), 1.0)      # 1 solo mes tras el escalon (< 3 por lado)
    assert not i2["activo"]
    _, i3 = nv.compute(_df(step_from=3, step=0.02), 1.0)                     # diferencia < 3 %
    assert not i3["activo"]


def test_sin_real_es_identidad():
    f, info = nv.compute(_df(real_until=0), 1.0)
    assert not info["activo"] and (f == 1.0).all()


def _con_division(n=12, step_from=None, step=0.0, post_from=8, real_post=None):
    d = _df(n=n, step_from=step_from, step=step)
    d.loc[post_from:, "post_division"] = True
    if real_post is not None:
        d.loc[post_from:, "valor_real"] = real_post
    return d


def test_division_coherente_no_bloquea_y_informa_campos():
    # % = 70 y real post-division = 70 % del pronostico, con escalon de demanda desde may (+8 %)
    d = _con_division(step_from=4, step=0.08)
    d.loc[8:, "valor_real"] = 100.0 * np.exp(0.08) * 0.7
    f, info = nv.compute(d, 0.7)
    assert info["activo"] and info["mes_quiebre"] == "2026-05"
    assert info["factor_division"] == 0.7 and info["primer_mes_post_division"] == "2026-09"
    assert "aviso_division" not in info or info["aviso_division"] is None


def test_division_descuadrada_100_con_real_en_escala_07_no_ajusta():
    d = _con_division(real_post=70.0)  # factor_division=1 pero el real post-division es 0,7 del pronostico
    f, info = nv.compute(d, 1.0)
    assert not info["activo"] and (f == 1.0).all()
    assert "descuadre" in info["motivo"] and info["aviso_division"]
    assert info["cociente_post_division"] == pytest.approx(0.7)
    assert info["factor_division"] == 1.0 and info["primer_mes_post_division"] == "2026-09"


def test_division_descuadrada_07_con_real_en_escala_completa_no_ajusta():
    d = _con_division(real_post=100.0)  # factor 0,7 pero el real post-division ya viene en escala completa
    f, info = nv.compute(d, 0.7)
    assert not info["activo"] and (f == 1.0).all() and info["aviso_division"]
    assert info["cociente_post_division"] == pytest.approx(1 / 0.7)


def test_falso_quiebre_sep_2026_simulado_no_se_ajusta():
    # ene-ago exactos al pronostico; sep-oct 2026 con real al 70 % y % configurado 100: parece un quiebre de -30 %
    d = _con_division(n=10, post_from=8, real_post=70.0)
    _, info = nv.compute(d, 1.0)
    assert not info["activo"] and info["aviso_division"]
    # misma situacion con el % bien configurado: sin residuo, tampoco hay quiebre
    _, info2 = nv.compute(d, 0.7)
    assert not info2["activo"] and info2.get("aviso_division") is None


def test_frontera_de_division_con_porcentaje_distinto_de_uno():
    d = _con_division(real_post=70.0 * 1.0)
    _, info = nv.compute(d, 0.5)  # q = 1,4: descuadre (se detecta antes que la guarda de frontera)
    assert not info["activo"] and info["aviso_division"]


def test_sin_meses_reales_sale_inactivo_con_campos_de_division():
    _, info = nv.compute(_df(real_until=0), 1.0)
    assert info["activo"] is False and "factor_division" in info and info["primer_mes_post_division"] is None


def test_json_sin_nan():
    _, info = nv.compute(_df(step_from=4, step=0.08, real_until=10, n=14), 1.0)
    json.dumps(json_safe(info), allow_nan=False)
    _, info2 = nv.compute(_df(real_until=0), 1.0)
    json.dumps(json_safe(info2), allow_nan=False)


def test_flag_y_ids(monkeypatch):
    monkeypatch.delenv("CLIMA_NIVEL_VENTANA", raising=False)
    assert nv.enabled(4) and not nv.enabled(1) and not nv.enabled(2) and not nv.enabled(3)
    for v in ("off", "0", "false"):
        monkeypatch.setenv("CLIMA_NIVEL_VENTANA", v)
        assert not nv.enabled(4)
