"""Postprocesamiento ENSO para ids 1-3 (`api/services/forecast_enso.py`).

Pruebas puras (historia sintética) + integración con la BD local (se omite si no hay BD).
El total anual PUEDE cambiar: el factor se multiplica directo sobre cada mes con fase, sin renormalizar.
"""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pandas as pd
import pytest

from api.services import forecast_enso as fe

PHASES = ("NIÑO", "NIÑA", "NORMAL")
_ONI = {"NIÑO": 0.9, "NIÑA": -0.8, "NORMAL": -0.1}


def _hist(amplitude=0.03):
    """12 años completos (2010-2021) con fase cíclica por año: 2019 Niño, 2020 Niña, 2021 Normal.
    Cada mes pesa 1/12 * (1 + amplitude * dir): Niño > Normal > Niña, y base (2020-21) < Niño."""
    direccion = {"NIÑO": 1.0, "NIÑA": -1.0, "NORMAL": 0.0}
    rows = []
    for y in range(2010, 2022):
        fase = ("NIÑO", "NIÑA", "NORMAL")[(y - 2010) % 3]
        for m in range(1, 13):
            rows.append({"year": y, "month": m, "oni_actual": _ONI[fase],
                         "demand_percentage": (1 / 12) * (1 + amplitude * direccion[fase])})
    return pd.DataFrame(rows)


def _monthly(year=2027, value=100.0, start=1):
    fechas = pd.date_range(f"{year}-{start:02d}-01", f"{year}-12-01", freq="MS")
    return pd.DataFrame({"fecha": fechas, "prediccion": value})


def _apply(monthly, fases, model_id=1, hist=None, years=None, ytp=(2027,), **kw):
    years = {2026: 1000, 2027: int(monthly["prediccion"].sum())} if years is None else years
    return fe.apply_enso_adjustment(
        monthly, model_id, fases, _hist() if hist is None else hist,
        years=years, years_to_predict=list(ytp), **kw)


@pytest.mark.parametrize("fases", [None, {}])
def test_identidad_sin_fases(fases):
    m = _monthly()
    out, years, growth, info = _apply(m, fases)
    pd.testing.assert_frame_equal(out, m)
    assert info is None
    assert years == {2026: 1000, 2027: 1200}
    assert growth == {2027: pytest.approx(0.2)}


@pytest.mark.parametrize("mid", [1, 2])
def test_ids_1_2_aplican_por_defecto(mid):
    out, _, _, info = _apply(_monthly(), {"2027-03": "NIÑO"}, model_id=mid)
    assert info["activo"] and out.loc[2, "prediccion"] != 100.0


def test_id3_sarimax_apagado_por_defecto_y_con_interruptor(monkeypatch):
    monkeypatch.delenv("FORECAST_ENSO_POST_SARIMAX", raising=False)
    m = _monthly()
    out, years, growth, info = _apply(m, {"2027-03": "NIÑO"}, model_id=3)
    pd.testing.assert_frame_equal(out, m)
    assert info["activo"] is False and "FORECAST_ENSO_POST_SARIMAX" in info["motivo"]
    assert years == {2026: 1000, 2027: 1200} and growth == {2027: pytest.approx(0.2)}
    assert fe.enso_post_skip_reason(3) and fe.enso_post_skip_reason(1) is None
    monkeypatch.setenv("FORECAST_ENSO_POST_SARIMAX", "on")
    out, _, _, info = _apply(m, {"2027-03": "NIÑO"}, model_id=3)
    assert info["activo"] is True and out.loc[2, "prediccion"] != 100.0


def test_orden_nina_normal_nino_en_el_mismo_mes():
    vals = {}
    for fase in PHASES:
        out, _, _, info = _apply(_monthly(), {"2027-06": fase})
        vals[fase] = float(out.loc[5, "prediccion"])
        assert info["meses"][0]["fase"] == fase
    assert vals["NIÑA"] <= vals["NORMAL"] <= vals["NIÑO"]
    assert vals["NIÑO"] > 100.0  # Niño sube
    assert vals["NIÑA"] < 100.0  # Niña baja


def test_normal_es_neutra_y_nunca_mueve_el_mes():
    m = _monthly()
    out, years, _, info = _apply(m, {f"2027-{mes:02d}": "NORMAL" for mes in range(1, 13)})
    pd.testing.assert_frame_equal(out, m)
    assert years[2027] == 1200
    assert all(r["factor"] == 1.0 and r["efecto_pct"] == 0.0 and not r["tope_aplicado"] for r in info["meses"])
    assert info["total_anual"]["2027"]["delta_pct"] == 0.0


def test_total_anual_cambia_solo_por_los_meses_con_fase():
    m = _monthly()
    out, years, growth, info = _apply(m, {"2027-03": "NIÑO", "2027-07": "NIÑO"})
    cambiados = np.flatnonzero(~np.isclose(out["prediccion"], m["prediccion"]))
    assert list(cambiados) == [2, 6]
    assert (out.loc[[2, 6], "prediccion"] > 100.0).all()          # un mes Niño sube
    delta = float(out["prediccion"].sum() - m["prediccion"].sum())
    assert delta > 0                                               # y el total anual sube (no se renormaliza)
    assert years[2027] == int(1200 + delta)
    assert years[2026] == 1000
    ta = info["total_anual"]["2027"]
    assert ta["antes"] == 1200 and ta["despues"] == years[2027] and ta["delta_pct"] > 0
    assert growth[2027] == pytest.approx((years[2027] - 1000) / 1000)


def test_factor_igual_a_share_fase_sobre_base():
    from api.services.forecast import _isotonic_phase_month_shares
    h = _hist()
    base = fe.base_month_shares(h)
    iso = _isotonic_phase_month_shares(h, 5, base[5])
    _, _, _, info = _apply(_monthly(), {"2027-05": "NIÑO"}, hist=h)
    assert info["meses"][0]["factor_sin_tope"] == pytest.approx(iso["NIÑO"] / base[5], abs=1e-5)


def test_tope_por_mes():
    h = _hist(amplitude=0.5)  # diferencias enormes entre fases
    out, _, _, info = _apply(_monthly(), {"2027-02": "NIÑO", "2027-04": "NIÑA"}, hist=h)
    f = {r["fase"]: r for r in info["meses"]}
    assert f["NIÑO"]["factor"] == pytest.approx(1 + fe.ENSO_POST_MAX_REL_CHANGE) and f["NIÑO"]["tope_aplicado"]
    assert f["NIÑA"]["factor"] == pytest.approx(1 - fe.ENSO_POST_MAX_REL_CHANGE) and f["NIÑA"]["tope_aplicado"]
    assert (out["prediccion"] / 100.0 - 1).abs().max() <= fe.ENSO_POST_MAX_REL_CHANGE + 1e-9
    assert abs(f["NIÑO"]["factor_sin_tope"] - 1) > fe.ENSO_POST_MAX_REL_CHANGE


def test_id4_no_se_aplica_dos_veces():
    m = _monthly()
    out, years, _, info = _apply(m, {"2027-03": "NIÑO"}, model_id=4)
    pd.testing.assert_frame_equal(out, m)
    assert info is None and years[2027] == 1200


def test_mes_fuera_de_rango_o_invalido_se_ignora():
    m = _monthly(start=4)  # pronóstico abr-dic 2027
    out, years, _, info = _apply(
        m, {"2027-02": "NIÑO", "2031-01": "NIÑO", "2027-08": "NIÑO", "xx": "NIÑO", "2027-09": "FOO"},
        years={2026: 1000, 2027: 900}, adjust_from=pd.Timestamp("2027-04-01"))
    assert [r["mes"] for r in info["meses"]] == ["2027-08"]
    assert {r["mes"] for r in info["meses_ignorados"]} == {"2027-02", "2031-01", "xx", "2027-09"}
    assert np.isclose(out["prediccion"], 100.0).sum() == len(m) - 1
    assert years[2027] > 900


def test_adjust_from_protege_meses_previos():
    m = _monthly()
    out, _, _, info = _apply(m, {"2027-02": "NIÑO"}, adjust_from=pd.Timestamp("2027-03-01"))
    pd.testing.assert_frame_equal(out, m)
    assert info["activo"] is False and info["meses_ignorados"][0]["mes"] == "2027-02"


def test_interruptor_off(monkeypatch):
    monkeypatch.setenv("FORECAST_ENSO_POST", "off")
    m = _monthly()
    out, years, _, info = _apply(m, {"2027-03": "NIÑO"})
    pd.testing.assert_frame_equal(out, m)
    assert info["activo"] is False and "FORECAST_ENSO_POST" in info["motivo"] and years[2027] == 1200
    monkeypatch.setenv("FORECAST_ENSO_POST", "on")
    assert _apply(m, {"2027-03": "NIÑO"})[3]["activo"] is True


def test_historia_insuficiente_no_ajusta():
    m = _monthly()
    for h in (None, _hist().iloc[0:0]):
        out, _, _, info = _apply(m, {"2027-03": "NIÑO"}, hist=h) if h is not None else \
            fe.apply_enso_adjustment(m, 1, {"2027-03": "NIÑO"}, None)
        pd.testing.assert_frame_equal(out, m)
        assert info["activo"] is False


def test_nan_en_el_factor_no_contamina_la_prediccion(monkeypatch):
    from api.services import forecast
    nan = {"NIÑO": float("nan"), "NIÑA": float("nan"), "NORMAL": float("nan")}
    monkeypatch.setattr(forecast, "_isotonic_phase_month_shares", lambda hist, month, fallback: nan)
    m = _monthly()
    out, years, _, info = _apply(m, {"2027-03": "NIÑO", "2027-04": "NORMAL"})
    assert np.isfinite(out["prediccion"]).all()
    assert out.loc[2, "prediccion"] == 100.0 and years[2027] == 1200
    assert [r["mes"] for r in info["meses_ignorados"]] == ["2027-03"] and "no finito" in info["meses_ignorados"][0]["motivo"]
    assert [r["mes"] for r in info["meses"]] == ["2027-04"]  # NORMAL es neutra y no usa participaciones


def test_claves_duplicadas_del_mismo_mes_se_aplican_una_vez():
    m = _monthly()
    _, _, _, simple = _apply(m, {"2027-03": "NIÑO"})
    out, _, _, info = _apply(m, {"2027-3": "NIÑO", "2027-03": "NIÑO"})
    assert len(info["meses"]) == 1
    assert info["meses"][0]["factor"] == simple["meses"][0]["factor"]
    assert out.loc[2, "prediccion"] == pytest.approx(100.0 * simple["meses"][0]["factor"])
    assert [r["mes"] for r in info["meses_ignorados"]] == ["2027-3"]
    assert "duplicada" in info["meses_ignorados"][0]["motivo"]


def test_advertencias_validacion_y_total_sin_ajuste():
    for mid, codigos in ((1, {"no_mejora_error", "signo_difiere_id4", "ipc_total", "tope_error"}),
                         (2, {"no_mejora_error", "signo_difiere_id4", "ipc_total", "tope_error"})):
        _, _, _, info = _apply(_monthly(), {"2027-03": "NIÑO"}, model_id=mid)
        assert {a["codigo"] for a in info["advertencias"]} == codigos
        assert all(a["texto"] for a in info["advertencias"])
        assert info["validacion"]["mejora_demostrada"] is False
        assert info["validacion"]["backtest_mape_delta_pt"] == {"1": 0.075, "2": 0.284, "3": -0.363}
    _, years, _, info = _apply(_monthly(), {"2027-03": "NIÑO"})
    assert info["total_anual_sin_ajuste_enso"] == {"2027": 1200}
    assert info["total_anual"]["2027"]["antes"] == 1200 and years[2027] != 1200


def test_total_sin_ajuste_incluye_anios_sin_cambio():
    m = _monthly(2027)
    _, _, _, info = _apply(m, {"2028-03": "NIÑO"}, years={2026: 1000, 2027: 1200, 2028: 1300}, ytp=(2027, 2028))
    assert info["total_anual_sin_ajuste_enso"] == {"2027": 1200, "2028": 1300}
    assert info["total_anual"] == {} and info["activo"] is False


def test_info_serializable_a_json_con_tipos_numpy():
    years = {np.int64(2026): np.int64(1000), np.int64(2027): np.int64(1200)}
    _, years_out, growth, info = _apply(_monthly(), {"2027-03": "NIÑO"}, years=years)
    json.dumps(info)  # np.int64 / np.float64 en el resultado rompen la serialización de la respuesta
    assert type(info["total_anual"]["2027"]["antes"]) is int and type(info["total_anual"]["2027"]["despues"]) is int
    assert all(type(v) is int for v in info["total_anual_sin_ajuste_enso"].values())


def _id4_month_avg_share(frame, n_years_shape=2):
    """Réplica literal del cálculo de ``month_avg_share`` de ``predict_future_climate`` (id 4, forecast.py)."""
    hist_pct_monthly = frame[["year", "month", "demand_value"]].copy()
    hist_pct_monthly["yearly_total"] = hist_pct_monthly.groupby("year")["demand_value"].transform("sum")
    hist_pct_monthly["demand_percentage"] = hist_pct_monthly["demand_value"] / hist_pct_monthly["yearly_total"]
    counts = hist_pct_monthly.groupby("year")["month"].transform("count")
    full = hist_pct_monthly.loc[counts == 12]
    if full.empty:
        full = hist_pct_monthly
    years = sorted(full["year"].unique())
    recent = years[-n_years_shape:] if years else []
    shape_src = full[full["year"].isin(recent)] if recent else full
    out = {}
    for m in range(1, 13):
        serie = shape_src.loc[shape_src["month"] == m, "demand_percentage"]
        if len(serie) == 0:
            serie = hist_pct_monthly.loc[hist_pct_monthly["month"] == m, "demand_percentage"]
        out[m] = float(serie.mean()) if len(serie) else 1.0 / 12
    return out


def test_base_month_shares_coincide_con_month_avg_share_del_id4():
    from api.services import climate_history
    idx = pd.date_range("2012-01-01", "2023-06-01", freq="MS")
    rng = np.random.default_rng(7)
    serie = pd.Series(100.0 + np.arange(len(idx)) + rng.normal(0, 3, len(idx)), index=idx)
    frame = climate_history.climate_frame(serie)  # misma historia que ve el id 4
    esperado = _id4_month_avg_share(frame)
    obtenido = fe.base_month_shares(fe.build_enso_hist(serie))
    assert obtenido == pytest.approx(esperado, rel=1e-9)
    # y con años atípicos excluidos, como el id 4 (que los quita de hist_monthly antes de calcular)
    esperado_atip = _id4_month_avg_share(frame[~frame["year"].isin([2020, 2021])])
    obtenido_atip = fe.base_month_shares(fe.build_enso_hist(serie, atypical_years=[2020, 2021]))
    assert obtenido_atip == pytest.approx(esperado_atip, rel=1e-9)
    assert obtenido_atip != pytest.approx(esperado, rel=1e-9)


def test_build_enso_hist_excluye_anios_atipicos():
    idx = pd.date_range("2012-01-01", "2023-12-01", freq="MS")
    serie = pd.Series(np.linspace(100.0, 150.0, len(idx)), index=idx)
    h = fe.build_enso_hist(serie, atypical_years=[2020, 2021])
    assert not {2020, 2021} & set(h["year"].unique()) and 2022 in set(h["year"])
    assert fe.build_enso_hist(serie, atypical_years=list(range(2012, 2022)))["year"].empty  # < 3 años completos


def test_build_enso_hist_solo_anios_completos_y_cutoff():
    idx = pd.date_range("2012-01-01", "2023-06-01", freq="MS")
    serie = pd.Series(np.linspace(100.0, 150.0, len(idx)), index=idx)
    h = fe.build_enso_hist(serie)
    assert h["year"].max() == 2022 and h.groupby("year")["month"].count().eq(12).all()
    assert {"year", "month", "oni_actual", "demand_percentage"} <= set(h.columns)
    assert fe.build_enso_hist(serie, cutoff_year=2018)["year"].max() == 2018
    assert len(fe.build_enso_hist(serie, cutoff_year=2013)) == 0  # < 3 años completos


# ---------------------------------------------------------------- integración (BD local)

@pytest.fixture(scope="module")
def session_factory():
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    from training.common.config import database_url

    try:
        eng = create_engine(database_url())
        with eng.connect() as c:
            c.execute(text('SELECT 1 FROM "PRONOSTICO_demands" LIMIT 1'))
    except Exception as exc:
        pytest.skip(f"BD no disponible: {type(exc).__name__}")
    return sessionmaker(bind=eng)


def _predict(session_factory, **kw):
    from api.config.schemas import ForecastSchema
    from api.services.forecast import ForecastService

    db = session_factory()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return ForecastService().predict(ForecastSchema(user_id=1, session_id=1, **kw), db)
    finally:
        db.close()


@pytest.mark.integration_db
@pytest.mark.parametrize("mid", [1, 2, 3])
def test_servicio_ids_1_3_con_y_sin_fases(session_factory, mid, monkeypatch):
    monkeypatch.setenv("FORECAST_ENSO_POST_SARIMAX", "on")  # el id 3 está apagado por defecto
    kw = dict(id=mid, start_date="2027-01-01", end_date="2027-12-31")
    base = _predict(session_factory, **kw)
    vacio = _predict(session_factory, enso_phase_by_month={}, **kw)
    assert "ajuste_enso" not in base and "ajuste_enso" not in vacio
    assert base["monthly_predictions"]["valores_pronostico"] == vacio["monthly_predictions"]["valores_pronostico"]
    assert base["annual_predictions"] == vacio["annual_predictions"]

    r = _predict(session_factory, enso_phase_by_month={"2027-03": "NIÑO"}, **kw)
    assert "message" not in r, r.get("message")
    mes = r["ajuste_enso"]["meses"][0]
    b, a = base["monthly_predictions"]["valores_pronostico"], r["monthly_predictions"]["valores_pronostico"]
    assert mes["mes"] == "2027-03" and mes["efecto_pct"] != 0
    assert a[2] == pytest.approx(b[2] * mes["factor"], rel=1e-6)
    assert all(x == y for i, (x, y) in enumerate(zip(a, b)) if i != 2)
    assert abs(mes["factor"] - 1) <= fe.ENSO_POST_MAX_REL_CHANGE + 1e-9
    assert r["annual_predictions"][-1] == int(base["annual_predictions"][-1] + (a[2] - b[2]))


@pytest.mark.integration_db
def test_servicio_id3_apagado_por_defecto(session_factory, monkeypatch):
    monkeypatch.delenv("FORECAST_ENSO_POST_SARIMAX", raising=False)
    kw = dict(id=3, start_date="2027-01-01", end_date="2027-12-31")
    base = _predict(session_factory, **kw)
    r = _predict(session_factory, enso_phase_by_month={"2027-03": "NIÑO"}, **kw)
    assert r["ajuste_enso"]["activo"] is False and "FORECAST_ENSO_POST_SARIMAX" in r["ajuste_enso"]["motivo"]
    assert r["monthly_predictions"]["valores_pronostico"] == base["monthly_predictions"]["valores_pronostico"]
    assert r["annual_predictions"] == base["annual_predictions"]


@pytest.mark.integration_db
def test_servicio_id4_sin_ajuste_posterior(session_factory):
    r = _predict(session_factory, id=4, start_date="2027-01-01", end_date="2027-12-31",
                 enso_phase_by_month={"2027-03": "NIÑO"})
    assert "message" not in r, r.get("message")
    assert "ajuste_enso" not in r
