"""El modelo id=4 usa la demanda de la base de la petición (multiempresa), no la del CSV incluido.

Sin BD real: cada "empresa" es una base SQLite en memoria y se recorre ``ForecastService.predict``. Solo se
sustituye la lectura diaria cruda (la consulta real usa sintaxis de PostgreSQL); la limpieza es la real.
"""
from __future__ import annotations

import calendar
import contextlib
import io
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.dialects.sqlite.base import SQLiteCompiler
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.config.schemas import ForecastSchema
from api.other_models.demand import Demand, MonthlyDemand, TypeYear, YearlyDemand
from api.services import climate_history, forecast_history
from api.services.forecast import DemandPredictor, ForecastService

VERSIONES = ["v3", "v2"]


@pytest.fixture(scope="module")
def referencia() -> pd.Series:
    mensual, _ = climate_history.reference_datasets()
    return climate_history._monthly_series(mensual, "demand_value")


@pytest.fixture(autouse=True)
def _entorno(monkeypatch):
    monkeypatch.delenv("CLIMATE_MODEL_VERSION", raising=False)
    monkeypatch.delenv("LEVEL_ADAPT", raising=False)
    # SQLite no admite func.extract('YEAR'/'MONTH') en mayúsculas (PostgreSQL sí).
    monkeypatch.setattr(SQLiteCompiler, "extract_map",
                        {**SQLiteCompiler.extract_map, "YEAR": "%Y", "MONTH": "%m"})
    monkeypatch.setattr(forecast_history, "read_raw_daily_session", lambda db: pd.read_sql(
        text('SELECT id, date(fecha) AS fecha, total, total AS suma_horas, file_type '
             'FROM "PRONOSTICO_demands" ORDER BY fecha, id'),
        db.connection(), parse_dates=["fecha"]))


def _extendida(serie: pd.Series, meses: int) -> pd.Series:
    """Añade ``meses`` posteriores al final (mismo mes del año anterior +3 %)."""
    out = serie.copy()
    for _ in range(meses):
        t = out.index[-1] + pd.offsets.MonthBegin(1)
        out.loc[t] = out.loc[t - pd.DateOffset(years=1)] * 1.03
    return out


def _empresa(serie: pd.Series, fecha_limite: date | None = None):
    eng = create_engine("sqlite://", poolclass=StaticPool)
    for model in (Demand, MonthlyDemand, YearlyDemand, TypeYear):
        model.__table__.create(eng)
    db = sessionmaker(bind=eng)()
    for mes, valor in serie.items():
        dias = calendar.monthrange(mes.year, mes.month)[1]
        db.add_all(Demand(fecha=datetime(mes.year, mes.month, d), total=valor / dias, file_type="txf")
                   for d in range(1, dias + 1))
        db.add(MonthlyDemand(year=mes.year, month=mes.month, value=float(valor)))
    for year, total in serie.groupby(serie.index.year).sum().items():
        db.add(YearlyDemand(year=int(year), demand=float(total)))
    if fecha_limite is not None:
        db.execute(text("CREATE TABLE demand_split_config (id INTEGER, fecha_limite DATE, porcentaje REAL)"))
        db.execute(text("INSERT INTO demand_split_config VALUES (1, :f, 100)"), {"f": fecha_limite.isoformat()})
    db.commit()
    return db


def _predict(db, start="2027-01-01", end="2027-12-31", **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return ForecastService().predict(
            ForecastSchema(user_id=1, session_id=1, id=4, start_date=start, end_date=end, **kw), db)


def _directo(version, serie=None, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        p = DemandPredictor(model_path="api/models/climate_model/")
        if serie is not None:
            p.usar_historia(serie)
        return p.predict_future_climate(model_version=version, **kw)


def test_historia_igual_a_la_referencia_reproduce_los_datasets(referencia):
    mensual, anual = climate_history.climate_datasets(referencia)
    ref_m, ref_a = climate_history.reference_datasets()
    pd.testing.assert_frame_equal(mensual.drop(columns="oni_fuente"), ref_m.drop(columns="oni_fuente"),
                                  check_dtype=False, rtol=1e-12)
    pd.testing.assert_frame_equal(anual, ref_a, check_dtype=False, rtol=1e-12)


@pytest.mark.parametrize("version", VERSIONES)
@pytest.mark.parametrize("kw", [
    {"forecast_years": 2, "cutoff_year": 2026},
    {"forecast_years": 1, "cutoff_year": 2024},
    {"forecast_years": 1, "cutoff_year": 2026, "enso_phase_by_month": {"2027-03": "NIÑO"}},
])
def test_historia_igual_a_la_referencia_misma_salida(referencia, version, kw):
    """``usar_historia`` con la demanda de referencia = el comportamiento anterior (sin ``usar_historia``)."""
    annual_a, res_a = _directo(version, **kw)
    annual_b, res_b = _directo(version, referencia, **kw)
    np.testing.assert_allclose(annual_b, annual_a, rtol=1e-12)
    np.testing.assert_allclose(res_b["prediccion"], res_a["prediccion"], rtol=1e-12)


@pytest.mark.parametrize("version", VERSIONES)
def test_servicio_escala_con_la_historia_de_cada_empresa(referencia, version, monkeypatch):
    monkeypatch.setenv("CLIMATE_MODEL_VERSION", version)
    respuestas = {}
    for factor in (1.0, 0.7, 0.3):
        r = _predict(_empresa(referencia * factor, fecha_limite=date(2026, 8, 31)))
        assert "message" not in r, r.get("message")
        assert r["modelo"]["version"] == version
        respuestas[factor] = r
    base = np.array(respuestas[1.0]["monthly_predictions"]["valores_pronostico"])
    assert len(base) == 12
    # la empresa con la historia de referencia recibe lo mismo que la referencia
    _, esperado = _directo(version, forecast_years=1, cutoff_year=2026)
    np.testing.assert_allclose(base, esperado["prediccion"], rtol=1e-9)
    for factor in (0.7, 0.3):
        r = respuestas[factor]
        np.testing.assert_allclose(r["monthly_predictions"]["valores_pronostico"], base * factor, rtol=1e-9)
        assert r["annual_predictions"][-1] == pytest.approx(respuestas[1.0]["annual_predictions"][-1] * factor, rel=1e-7)
        # el año previo incompleto (2026) se estima con los reales de la empresa: mismo crecimiento
        assert r["growth"]["2027"] == pytest.approx(respuestas[1.0]["growth"]["2027"], abs=1e-6)


@pytest.mark.parametrize("version", VERSIONES)
def test_servicio_conserva_los_meses_posteriores_al_dataset(referencia, version, monkeypatch):
    """Empresa con datos hasta 2027-03 (división posterior): esos meses se usan (clima NaN, ONI completado)."""
    monkeypatch.setenv("CLIMATE_MODEL_VERSION", version)
    serie = _extendida(referencia, 7)
    mensual = climate_history.climate_frame(serie)
    assert len(mensual) == len(serie) and mensual["oni_actual"].notna().all()
    assert mensual.iloc[-7:]["temp_mean_mes"].isna().all()

    sin_corte = date(2030, 12, 31)  # sin tabla de división el corte sería la fecha de hoy
    r = _predict(_empresa(serie, sin_corte), start="2028-01-01", end="2028-12-31")
    assert "message" not in r, r.get("message")
    assert np.isfinite(r["monthly_predictions"]["valores_pronostico"]).all()

    if version == "v3":  # los meses de la empresa previos a start son el origen del pronóstico
        r = _predict(_empresa(serie, sin_corte), start="2027-04-01", end="2027-12-31")
        assert "message" not in r, r.get("message")
        _, res = _directo("v3", serie, forecast_years=1, cutoff_year=2026, start_month=4)
        np.testing.assert_allclose(res["prediccion"][:3], serie.loc["2027-01-01":"2027-03-01"], rtol=1e-12)
        np.testing.assert_allclose(r["monthly_predictions"]["valores_pronostico"], res["prediccion"][3:], rtol=1e-9)


def test_oni_posterior_al_dataset_se_proyecta_desde_el_ultimo_observado(referencia):
    from training.forecast_climate import features
    from training.forecast_climate.build_clean_dataset import load_oni_noaa

    noaa = load_oni_noaa()
    ultimo = noaa.iloc[-1]
    esperado = features.project_oni_future(noaa, 14)
    mensual = climate_history.climate_frame(_extendida(referencia, 7)).set_index(["year", "month"])["oni_actual"]
    for _, fila in esperado.iterrows():
        key = (int(fila["year"]), int(fila["month"]))
        if key > (2026, 8) and key in mensual.index:
            assert mensual.loc[key] == pytest.approx(fila["oni_proyectado"])
    assert (int(ultimo["year"]), int(ultimo["month"])) < (2026, 8)


def test_hueco_antiguo_no_rompe_v3(referencia):
    _, res = _directo("v3", referencia.drop(pd.Timestamp("2014-05-01")), forecast_years=1, cutoff_year=2026)
    assert len(res) == 12 and np.isfinite(res["prediccion"]).all()


@pytest.mark.parametrize("version", VERSIONES)
def test_sin_historia_utilizable_error_claro(referencia, version, monkeypatch):
    monkeypatch.setenv("CLIMATE_MODEL_VERSION", version)
    r = _predict(_empresa(referencia, fecha_limite=date(2000, 1, 31)))  # todo queda post-división
    assert r["status"] == "error" and "No hay historia de demanda utilizable" in r["message"]
    r = _predict(_empresa(referencia, fecha_limite=date(2012, 12, 31)))  # 24 meses: insuficiente
    assert r["status"] == "error" and "No hay histórico suficiente" in r["message"]
    with pytest.raises(ValueError, match="No hay historia de demanda utilizable"):
        climate_history.climate_datasets(referencia.iloc[:0])
