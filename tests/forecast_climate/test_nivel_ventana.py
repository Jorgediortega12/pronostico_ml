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


def test_escala_post_division_y_frontera():
    # real post-division = 70 % del pronostico: con factor_division 0.7 no hay residuo; con 1.0 parece un escalon
    d = _df(n=12)
    d.loc[8:, "post_division"] = True
    d.loc[8:, "valor_real"] = 70.0
    f, info = nv.compute(d, 0.7)
    assert not info["activo"] and (f == 1.0).all()
    _, info2 = nv.compute(d, 1.0)
    assert info2["activo"]  # con % = 100 no hay forma de distinguirlo de un cambio de demanda
    f3, info3 = nv.compute(d.copy(), 0.5)  # % de division distinto al de los datos: quiebre en la frontera, no se ajusta
    assert not info3["activo"] and ("frontera" in (info3["motivo"] or "") or "claro" in (info3["motivo"] or ""))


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
