"""``GET /v1/mpm/convergence/``: horizontes 1..5, promedio móvil, cierre por corte, parcial, caché y validación."""

import calendar
import json
import math
import time
from datetime import date, datetime, timedelta

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.other_models.demand import Demand
from api.services import mpm as mpm_module
from api.services import mpm_performance as perf
from api.services.mpm_convergence import (
    CUT_DAYS, MPMConvergenceService, moving_average,
)

FIRST = date(2024, 1, 1)
LAST = date(2025, 6, 30)


def _demand(day: date) -> float:
    # Periódica de 7 días: el promedio móvil del mismo día de la semana es exacto.
    return 2.4e7 * {5: 0.92, 6: 0.85}.get(day.weekday(), 1.0) + (day.toordinal() % 7) * 1e4


def _days(first: date, last: date):
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def _month_days(cut: date):
    return _days(cut.replace(day=1), cut.replace(day=calendar.monthrange(cut.year, cut.month)[1]))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("MPM_CLIMATE_MODEL", raising=False)
    perf.clear_cache()
    yield
    perf.clear_cache()


@pytest.fixture
def db():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Demand.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    for index, day in enumerate(_days(FIRST, LAST)):
        session.add(Demand(id=index + 1, fecha=datetime.combine(day, datetime.min.time()),
                           total=_demand(day), file_type="txf"))
    session.commit()
    yield session
    session.close()


def _remove(db, day: date):
    db.query(Demand).filter(Demand.fecha == datetime.combine(day, datetime.min.time())).delete()
    db.commit()


@pytest.fixture
def engine(monkeypatch):
    """Pronóstico = demanda real * (1 + bias + slope * h), h = días desde el corte. Cuenta las llamadas."""
    state = {"bias": 0.1, "slope": 0.0, "calls": [], "delay": 0.0}

    def predict(self, search, db):
        state["calls"].append((search.last_date, search.id, search.type))
        if state["delay"]:
            time.sleep(state["delay"])
        cut = date.fromisoformat(search.last_date)
        prediction = [_demand(d) * (1 + state["bias"] + state["slope"] * (d.day - cut.day))
                      for d in _month_days(cut) if d > cut]
        return {"historic_demands": [], "prediction": prediction, "total_predictions": sum(prediction)}

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", predict)
    return state


# --- promedio móvil ----------------------------------------------------------------------------------------------

def test_moving_average_uses_same_weekday_up_to_the_cut():
    history = {d: float(d.toordinal()) for d in _days(date(2025, 4, 1), date(2025, 6, 30))}
    target, cut = date(2025, 6, 4), date(2025, 6, 1)  # miércoles; cortes en domingo
    got = moving_average(history, target, cut)
    # últimos 4 miércoles <= 1 de junio: 28 may, 21 may, 14 may, 7 may
    expected = sum(history[date(2025, 5, 28) - timedelta(days=7 * i)] for i in range(4)) / 4
    assert got == pytest.approx(expected)


def test_moving_average_crosses_month_and_far_targets_use_last_observed_weeks():
    history = {d: float(d.toordinal() % 11) for d in _days(date(2025, 4, 1), date(2025, 6, 30))}
    # Día 2 de junio con corte 1 de junio: lunes 26/5, 19/5, 12/5, 5/5 (cruza al mes anterior).
    got = moving_average(history, date(2025, 6, 2), date(2025, 6, 1))
    assert got == pytest.approx(sum(history[date(2025, 5, 26) - timedelta(days=7 * i)] for i in range(4)) / 4)
    # Objetivo lejano (30/6, lunes) con corte 15/6: últimos lunes <= 15/6 son 9/6, 2/6, 26/5, 19/5.
    far = moving_average(history, date(2025, 6, 30), date(2025, 6, 15))
    assert far == pytest.approx(sum(history[d] for d in (date(2025, 6, 9), date(2025, 6, 2),
                                                          date(2025, 5, 26), date(2025, 5, 19))) / 4)


def test_moving_average_missing_data_is_none():
    history = {d: 1.0 for d in _days(date(2025, 4, 1), date(2025, 6, 30))}
    del history[date(2025, 5, 12)]  # lunes
    assert moving_average(history, date(2025, 6, 2), date(2025, 6, 1)) is None
    assert moving_average(history, date(2025, 6, 3), date(2025, 6, 1)) == 1.0
    assert moving_average({}, date(2025, 6, 3), date(2025, 6, 1)) is None


# --- horizontes --------------------------------------------------------------------------------------------------

def _expected_horizon_n(year, month, h):
    days = calendar.monthrange(year, month)[1]
    return sum(1 for cut in CUT_DAYS if cut < days and cut + h <= days)


def test_horizon_aggregation_and_moving_average(db, engine):
    result = MPMConvergenceService().get_convergence(db, months=1)
    assert result["cut_days"] == list(CUT_DAYS) == list(range(1, 28, 2))
    assert [row["h"] for row in result["horizontes"]] == [1, 2, 3, 4, 5]
    for row in result["horizontes"]:
        assert set(row["metodos"]) == {"1", "2", "3", "4", "ma"}
        n = _expected_horizon_n(2025, 6, row["h"])
        for key in ("1", "2", "3", "4"):
            m = row["metodos"][key]
            assert m["mape"] == pytest.approx(10.0, abs=0.001) and m["mediana"] == pytest.approx(10.0, abs=0.001)
            assert m["sesgo_pct"] == pytest.approx(10.0, abs=0.001) and m["n"] == n
        ma = row["metodos"]["ma"]  # la demanda sintética es periódica: el promedio móvil es exacto
        assert ma["mape"] == pytest.approx(0.0, abs=0.001) and ma["n"] == n
    assert set(result["mejor_por_horizonte"]) == {"1", "2", "3", "4", "5"}
    assert all(best == "ma" for best in result["mejor_por_horizonte"].values())


def test_error_grows_with_the_horizon_and_best_follows_the_lowest_mape(db, engine):
    engine["bias"], engine["slope"] = 0.0, 0.02
    result = MPMConvergenceService().get_convergence(db, months=1)
    mape = [row["metodos"]["2"]["mape"] for row in result["horizontes"]]
    assert mape == pytest.approx([2.0, 4.0, 6.0, 8.0, 10.0], abs=0.001)
    assert mape == sorted(mape)


def test_best_per_horizon_picks_lowest_mean_mape_among_methods_and_ma():
    def month(h_values):
        return {"horizon": {key: {1: [(ape, ape)] for _ in [0]} for key, ape in h_values.items()}}

    rows, best = MPMConvergenceService._horizon_summary([month({"1": 5.0, "2": 3.0, "3": 4.0, "4": 6.0, "ma": 4.5})])
    assert best["1"] == "2" and best["2"] is None
    assert rows[0]["metodos"]["ma"] == {"mape": 4.5, "mediana": 4.5, "sesgo_pct": 4.5, "n": 1}
    _, best = MPMConvergenceService._horizon_summary([month({"1": 5.0, "2": 3.0, "ma": 1.0})])
    assert best["1"] == "ma"


def test_ape_ignores_days_without_real_demand(db, engine):
    db.query(Demand).filter(Demand.fecha == datetime(2025, 6, 10)).update({"total": 0.0})
    db.commit()
    result = MPMConvergenceService().get_convergence(db, months=1)
    # el día 10 (h=1 del corte 9, h=3 del corte 7, ...) no cuenta en ningún método ni en ma
    h1 = result["horizontes"][0]["metodos"]
    assert h1["1"]["n"] == _expected_horizon_n(2025, 6, 1) - 1
    assert h1["ma"]["n"] == _expected_horizon_n(2025, 6, 1) - 1


def test_missing_history_skips_ma_points_and_counts_them(db, engine):
    _remove(db, date(2025, 5, 26))  # lunes de mayo: afecta al promedio móvil de los lunes de junio con corte bajo
    result = MPMConvergenceService().get_convergence(db, months=1)
    h1 = result["horizontes"][0]["metodos"]
    assert h1["ma"]["n"] < h1["1"]["n"]
    by_cut = {row["cut_day"]: row["metodos"] for row in result["cierre_por_corte"]}
    assert "ma" not in by_cut[1] and "ma" in by_cut[27]
    assert all(key in by_cut[1] for key in ("1", "2", "3", "4"))


# --- cierre del mes ----------------------------------------------------------------------------------------------

def test_closing_error_shrinks_as_the_cut_advances(db, engine):
    result = MPMConvergenceService().get_convergence(db, months=1)
    days = _days(date(2025, 6, 1), date(2025, 6, 30))
    total = sum(_demand(d) for d in days)
    errors = []
    for row in result["cierre_por_corte"]:
        cut = row["cut_day"]
        expected = 100 * 0.1 * sum(_demand(d) for d in days if d.day > cut) / total
        metodos = row["metodos"]["3"]
        assert metodos["error_mediano_pct"] == pytest.approx(expected, abs=0.001)
        assert metodos["sesgo_mediano_pct"] == pytest.approx(expected, abs=0.001) and metodos["n_meses"] == 1
        assert row["metodos"]["ma"]["error_medio_pct"] == pytest.approx(0.0, abs=0.001)
        errors.append(metodos["error_mediano_pct"])
    assert errors == sorted(errors, reverse=True) and errors[0] > errors[-1]
    detail = result["months"][0]
    assert detail["month"] == "2025-06" and [c["cut_day"] for c in detail["cierre_por_corte"]] == list(CUT_DAYS)
    first = detail["cierre_por_corte"][0]["metodos"]["1"]
    assert first["total_estimado"] == pytest.approx(total + 0.1 * sum(_demand(d) for d in days if d.day > 1), abs=0.01)


def test_closing_aggregates_across_months_with_median_and_mean(db, engine):
    result = MPMConvergenceService().get_convergence(db, months=3)
    assert [m["month"] for m in result["months"]] == ["2025-04", "2025-05", "2025-06"]
    row = result["cierre_por_corte"][0]["metodos"]["1"]
    per_month = [m["cierre_por_corte"][0]["metodos"]["1"]["error_pct"] for m in result["months"]]
    assert row["n_meses"] == 3
    assert row["error_mediano_pct"] == pytest.approx(sorted(per_month)[1], abs=0.001)
    assert row["error_medio_pct"] == pytest.approx(sum(per_month) / 3, abs=0.001)


def _set_division(db, fecha_limite: str, porcentaje: float):
    db.execute(text("CREATE TABLE demand_split_config (id INTEGER PRIMARY KEY, fecha_limite TEXT, porcentaje REAL)"))
    db.execute(text("INSERT INTO demand_split_config (id, fecha_limite, porcentaje) VALUES (1, :f, :p)"),
               {"f": fecha_limite, "p": porcentaje})
    db.commit()


def test_months_after_the_market_division_are_flagged_and_excluded_from_the_clean_summary(db, engine):
    _set_division(db, "2025-04-30", 70.0)
    result = MPMConvergenceService().get_convergence(db, months=3)
    assert result["division_mercado"] == {"fecha_limite": "2025-04-30", "porcentaje": 70.0}
    flags = {m["month"]: m["afectado_por_division_mercado"] for m in result["months"]}
    assert flags == {"2025-04": False, "2025-05": True, "2025-06": True}
    assert result["meses_excluidos_sin_marcados"] == ["2025-05", "2025-06"]
    assert result["cierre_por_corte"][0]["metodos"]["1"]["n_meses"] == 3
    assert result["cierre_por_corte_sin_marcados"][0]["metodos"]["1"]["n_meses"] == 1
    # horizontes sin marcados: solo abril (los cortes 1..27 de un mes de 30 días)
    full_h, clean_h = result["horizontes"], result["horizontes_sin_marcados"]
    for h in range(5):
        assert clean_h[h]["h"] == full_h[h]["h"]
        assert clean_h[h]["metodos"]["1"]["n"] == _expected_horizon_n(2025, 4, h + 1)
        assert full_h[h]["metodos"]["1"]["n"] == sum(_expected_horizon_n(2025, m, h + 1) for m in (4, 5, 6))
    assert set(result["mejor_por_horizonte_sin_marcados"]) == {"1", "2", "3", "4", "5"}


def test_horizons_without_flagged_equal_the_full_ones_when_nothing_is_flagged(db, engine):
    result = MPMConvergenceService().get_convergence(db, months=2)
    assert result["horizontes_sin_marcados"] == result["horizontes"]
    assert result["mejor_por_horizonte_sin_marcados"] == result["mejor_por_horizonte"]


def test_all_months_flagged_gives_empty_horizons_without_breaking_json(db, engine):
    _set_division(db, "2024-12-31", 70.0)
    result = MPMConvergenceService().get_convergence(db, months=2)
    assert all(m["afectado_por_division_mercado"] for m in result["months"])
    assert [r["h"] for r in result["horizontes_sin_marcados"]] == [1, 2, 3, 4, 5]
    assert all(r["metodos"] == {} for r in result["horizontes_sin_marcados"])
    assert all(v is None for v in result["mejor_por_horizonte_sin_marcados"].values())
    assert result["horizontes"][0]["metodos"]["1"]["n"] > 0
    json.dumps(result, allow_nan=False)


# --- respuesta, parcial, caché, validación ----------------------------------------------------------------------

def test_response_contract_and_finite_json(db, engine):
    result = MPMConvergenceService().get_convergence(db, months=2)
    assert {"cut_days", "scenario", "avisos", "nota", "division_mercado", "horizontes", "cierre_por_corte", "months",
            "mejor_por_horizonte", "meses_omitidos", "metodos_omitidos", "meses_pendientes", "parcial",
            "tipo_validacion", "optimista"} <= set(result)
    codes = {a["codigo"] for a in result["avisos"]}
    assert {"temperatura_real_conocida", "nowcast_operativo_apagado", "promedio_movil_sin_modelo"} <= codes
    assert result["scenario"] == "soleado" and result["optimista"] is True and result["parcial"] is False
    assert result["metodos_omitidos"] == [] and result["meses_pendientes"] == []
    json.dumps(result, allow_nan=False)  # nada de NaN/inf


def test_scenarios_follow_performance_and_one_call_per_month_cut_method(db, engine):
    MPMConvergenceService().get_convergence(db, months=2)
    calls = engine["calls"]
    assert len(calls) == 2 * len(CUT_DAYS) * 4 and len(set(calls)) == len(calls)
    assert {(method, scenario) for _, method, scenario in calls} == {(1, 0), (2, 1), (3, 1), (4, 0)}


def test_february_is_measured_with_its_28_days(db, engine):
    for day in _days(date(2025, 3, 1), LAST):
        _remove(db, day)
    result = MPMConvergenceService().get_convergence(db, months=1)
    assert result["months"][0]["month"] == "2025-02"
    # h=5 solo existe con corte <= 23 en un mes de 28 días: 12 de los 14 cortes
    assert result["horizontes"][4]["metodos"]["1"]["n"] == 12 == _expected_horizon_n(2025, 2, 5)
    assert result["horizontes"][0]["metodos"]["1"]["n"] == len(CUT_DAYS)


def test_wrong_forecast_length_omits_the_method_with_a_reason(db, engine, monkeypatch):
    original = mpm_module.MPMService._predict_with_legacy_engine

    def short(self, search, db):
        out = original(self, search, db)
        if search.id == 4:
            out["prediction"] = out["prediction"][:-1]
        return out

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", short)
    result = MPMConvergenceService().get_convergence(db, months=1)
    assert [(o["method"], o["cut_days"]) for o in result["metodos_omitidos"]] == [(4, list(CUT_DAYS))]
    assert "esperados" in result["metodos_omitidos"][0]["motivo"]
    assert "4" not in result["horizontes"][0]["metodos"] and "1" in result["horizontes"][0]["metodos"]


def test_failed_method_and_non_finite_forecast_are_omitted(db, engine, monkeypatch):
    original = mpm_module.MPMService._predict_with_legacy_engine

    def flaky(self, search, db):
        if search.id == 3:
            raise RuntimeError("sin clima")
        out = original(self, search, db)
        if search.id == 2:
            out["prediction"][0] = float("nan")
        return out

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", flaky)
    result = MPMConvergenceService().get_convergence(db, months=1)
    assert {o["method"] for o in result["metodos_omitidos"]} == {2, 3}
    assert set(result["horizontes"][0]["metodos"]) == {"1", "4", "ma"}
    json.dumps(result, allow_nan=False)


def test_time_budget_gives_partial_result_and_resumes_from_the_cache(db, engine):
    engine["delay"] = 0.004
    service = MPMConvergenceService()
    partial = service.get_convergence(db, months=2, budget_seconds=0.05)
    assert partial["parcial"] is True and partial["meses_pendientes"] == ["2025-05", "2025-06"]
    assert partial["months"] == [] and all(not row["metodos"] for row in partial["horizontes"])
    done_calls = len(engine["calls"])
    assert 0 < done_calls < 2 * len(CUT_DAYS) * 4
    full = service.get_convergence(db, months=2, budget_seconds=None)
    assert full["parcial"] is False and full["meses_pendientes"] == []
    assert [m["month"] for m in full["months"]] == ["2025-05", "2025-06"]
    assert len(engine["calls"]) == 2 * len(CUT_DAYS) * 4  # lo ya calculado no se repitió


def test_pending_months_are_the_oldest_ones(db, engine):
    engine["delay"] = 0.003
    service = MPMConvergenceService()
    service.get_convergence(db, months=1, budget_seconds=None)  # junio queda en caché
    partial = service.get_convergence(db, months=3, budget_seconds=0.05)
    assert [m["month"] for m in partial["months"]] == ["2025-06"]
    assert partial["meses_pendientes"] == ["2025-04", "2025-05"] and partial["parcial"] is True


def test_cache_hit_does_not_recompute(db, engine):
    service = MPMConvergenceService()
    first = service.get_convergence(db, months=2)
    count = len(engine["calls"])
    second = service.get_convergence(db, months=2)
    assert len(engine["calls"]) == count and second == first
    service.get_convergence(db, months=3)  # solo el mes nuevo
    assert len(engine["calls"]) == count + len(CUT_DAYS) * 4


def test_cache_does_not_collide_with_performance(db, engine):
    perf.MPMPerformanceService().get_performance(db, months=1, cut_day=1)
    assert len(engine["calls"]) == 4
    MPMConvergenceService().get_convergence(db, months=1)
    assert len(engine["calls"]) == 4 + len(CUT_DAYS) * 4  # el vector de convergencia no reutiliza métricas de rendimiento
    perf.MPMPerformanceService().get_performance(db, months=1, cut_day=1)
    assert len(engine["calls"]) == 4 + len(CUT_DAYS) * 4  # y rendimiento sigue en caché


def test_cache_is_invalidated_by_artifact_env_and_real_demand(db, engine, monkeypatch):
    service = MPMConvergenceService()
    service.get_convergence(db, months=1)
    count = len(engine["calls"])
    monkeypatch.setattr(perf, "_artifact_fingerprint", lambda: (1, 2))
    import api.services.mpm_convergence as conv
    monkeypatch.setattr(conv, "_artifact_fingerprint", lambda: (1, 2))
    service.get_convergence(db, months=1)
    assert len(engine["calls"]) == 2 * count
    monkeypatch.setenv("MPM_OPERATIONAL_NOWCAST", "off")
    service.get_convergence(db, months=1)
    assert len(engine["calls"]) == 3 * count


def test_nothing_is_cached_when_the_tenant_is_unknown(db, engine, monkeypatch):
    import api.services.mpm_convergence as conv
    monkeypatch.setattr(conv, "tenant_id_from_bind", lambda session: None)
    service = MPMConvergenceService()
    service.get_convergence(db, months=1)
    service.get_convergence(db, months=1)
    assert len(engine["calls"]) == 2 * len(CUT_DAYS) * 4 and not perf._cache


@pytest.mark.parametrize("months", [0, 7, -1])
def test_service_rejects_out_of_range_months(db, months):
    with pytest.raises(ValueError):
        MPMConvergenceService().get_convergence(db, months=months)


def test_empty_database_returns_no_months():
    engine_ = create_engine("sqlite://")
    Demand.__table__.create(engine_)
    session = sessionmaker(bind=engine_)()
    result = MPMConvergenceService().get_convergence(session, months=3)
    assert result["months"] == [] and result["parcial"] is False
    assert all(not row["metodos"] for row in result["horizontes"])
    assert all(best is None for best in result["mejor_por_horizonte"].values())


@pytest.fixture
def client(db, engine):
    pytest.importorskip("httpx", reason="TestClient requiere httpx")
    from fastapi.testclient import TestClient
    from api.config.database import get_db
    from api.main import app
    from api.services.auth_service import get_current_user

    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_current_user] = lambda: "service"
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_endpoint_default_and_contract(client):
    response = client.get("/v1/mpm/convergence/")
    assert response.status_code == 200
    body = response.json()
    assert [m["month"] for m in body["months"]] == ["2025-04", "2025-05", "2025-06"]  # months por defecto: 3
    assert body["cut_days"][0] == 1 and math.isfinite(body["horizontes"][0]["metodos"]["1"]["mape"])


@pytest.mark.parametrize("query", ["months=0", "months=7", "months=abc"])
def test_endpoint_validation_422(client, query):
    assert client.get(f"/v1/mpm/convergence/?{query}").status_code == 422


def test_endpoint_requires_auth(db):
    pytest.importorskip("httpx", reason="TestClient requiere httpx")
    from fastapi.testclient import TestClient
    from api.main import app

    app.dependency_overrides.clear()
    assert TestClient(app).get("/v1/mpm/convergence/").status_code == 401
