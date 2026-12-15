"""``GET /v1/mpm/performance/``: métricas, meses incompletos, validación, caché y coincidencia con ``/predict``."""

import threading
import time
from datetime import date, datetime, timedelta

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.config.schemas import MPMPredictSchema
from api.other_models.demand import Demand
from api.services import mpm as mpm_module
from api.services import mpm_performance as perf
from api.services.mpm_performance import MPMPerformanceService, score

FIRST = date(2024, 1, 1)
LAST = date(2025, 6, 30)


def _demand(day: date) -> float:
    return 2.4e7 * {5: 0.92, 6: 0.85}.get(day.weekday(), 1.0) + (day.toordinal() % 7) * 1e4


def _days(first: date, last: date):
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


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
def fake_engine(monkeypatch):
    """Pronóstico fijo: +10 % sobre la demanda real de cada día posterior al corte; cuenta las llamadas."""
    calls = []

    def predict(self, search, db):
        calls.append((search.last_date, search.id, search.type))
        cut = date.fromisoformat(search.last_date)
        days = _days(cut.replace(day=1), (cut.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1))
        historic = [_demand(d) for d in days if d <= cut]
        prediction = [_demand(d) * 1.1 for d in days if d > cut]
        return {"historic_demands": historic, "prediction": prediction,
                "total_predictions": sum(historic) + sum(prediction)}

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", predict)
    return calls


def test_score_ignores_zero_real_days_and_rejects_unmeasurable_months():
    ok = score([110.0, 50.0], [100.0, 0.0], observed_total=800.0)
    assert ok is not None and ok["mape_diario"] == pytest.approx(10.0)
    assert score([10.0, 10.0], [0.0, 0.0], observed_total=0.0) is None
    assert score([float("nan")], [100.0], observed_total=800.0) is None


def test_score_matches_the_backtest_definition():
    result = score([110.0, 90.0], [100.0, 100.0], observed_total=800.0)
    # total real 1000, pronosticado 1000: sin error ni sesgo de total; MAPE diario 10 %.
    assert result["error_total_pct"] == pytest.approx(0.0)
    assert result["sesgo_pct"] == pytest.approx(0.0)
    assert result["mape_diario"] == pytest.approx(10.0)
    over = score([120.0, 110.0], [100.0, 100.0], observed_total=800.0)
    assert over["sesgo_pct"] == pytest.approx(3.0) and over["error_total_pct"] == pytest.approx(3.0)
    under = score([90.0, 90.0], [100.0, 100.0], observed_total=800.0)
    assert under["sesgo_pct"] == pytest.approx(-2.0) and under["error_total_pct"] == pytest.approx(2.0)


def test_metrics_and_response_shape(db, fake_engine):
    result = MPMPerformanceService().get_performance(db, months=3, cut_day=10)
    assert result["cut_day"] == 10 and result["scenario"] == "soleado"
    assert "no los pronósticos guardados" in result["nota"]
    assert result["tipo_validacion"] == "reconstruccion_con_modelo_actual" and result["optimista"] is True
    assert {a["codigo"] for a in result["avisos"]} == {
        "temperatura_real_conocida", "coeficientes_mismos_anios", "no_son_pronosticos_entregados",
        "nowcast_operativo_apagado", "mape_diario_demanda_positiva"}
    assert all(a["texto"] for a in result["avisos"])
    assert result["cifra_principal"] == "error_total_mediano"
    assert result["meses_pendientes"] == [] and result["parcial"] is False and result["metodos_omitidos"] == []
    assert [row["month"] for row in result["months"]] == ["2025-04", "2025-05", "2025-06"]
    june = result["months"][-1]
    days = _days(date(2025, 6, 1), date(2025, 6, 30))
    assert june["actual_total"] == pytest.approx(sum(_demand(d) for d in days), abs=0.01)
    assert set(june["methods"]) == {"1", "2", "3", "4"}
    after = sum(_demand(d) for d in days if d.day > 10)
    expected_bias = 100 * 0.1 * after / june["actual_total"]
    for metrics in june["methods"].values():
        assert metrics["sesgo_pct"] == pytest.approx(expected_bias, abs=0.001)
        assert metrics["error_total_pct"] == pytest.approx(expected_bias, abs=0.001)
        assert metrics["mape_diario"] == pytest.approx(10.0, abs=0.001)
        assert metrics["forecast_total"] == pytest.approx(june["actual_total"] * (1 + expected_bias / 100), rel=1e-6)
    assert set(result["summary"]) == {"1", "2", "3", "4"}
    assert all(row["afectado_por_division_mercado"] is False for row in result["months"])
    assert result["summary"]["2"]["meses"] == 3
    assert result["summary"]["2"]["mape_medio"] == pytest.approx(10.0, abs=0.001)
    assert result["summary"]["2"]["error_total_medio"] == pytest.approx(
        sum(row["methods"]["2"]["error_total_pct"] for row in result["months"]) / 3, abs=0.001)


def test_scenarios_follow_sphere(db, fake_engine):
    MPMPerformanceService().get_performance(db, months=1, cut_day=1)
    assert {(method, scenario) for _, method, scenario in fake_engine} == {(1, 0), (2, 1), (3, 1), (4, 0)}
    assert {cut for cut, _, _ in fake_engine} == {"2025-06-01"}


def test_incomplete_months_are_omitted(db, fake_engine):
    _remove(db, date(2025, 5, 17))  # hueco en mayo: demanda real incompleta
    result = MPMPerformanceService().get_performance(db, months=4, cut_day=1)
    assert [row["month"] for row in result["months"]] == ["2025-03", "2025-04", "2025-06"]


def test_current_partial_month_is_not_used_as_anchor(db, fake_engine):
    for day in _days(date(2025, 6, 20), LAST):  # junio llega solo hasta el 19
        _remove(db, day)
    result = MPMPerformanceService().get_performance(db, months=2, cut_day=1)
    assert [row["month"] for row in result["months"]] == ["2025-04", "2025-05"]


def test_month_without_demand_at_the_cut_is_omitted(db, fake_engine):
    _remove(db, date(2025, 6, 1))
    result = MPMPerformanceService().get_performance(db, months=2, cut_day=1)
    assert [row["month"] for row in result["months"]] == ["2025-05"]


def test_cut_without_days_to_forecast_is_omitted(db, fake_engine):
    # Febrero de 2025 tiene 28 días: con corte 28 no queda nada por pronosticar.
    result = MPMPerformanceService().get_performance(db, months=5, cut_day=28)
    assert "2025-02" not in [row["month"] for row in result["months"]]
    assert "2025-03" in [row["month"] for row in result["months"]]


def test_empty_database_returns_no_months():
    engine = create_engine("sqlite://")
    Demand.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    result = MPMPerformanceService().get_performance(session, months=6, cut_day=1)
    assert result["months"] == [] and result["summary"]["1"]["meses"] == 0
    assert result["summary"]["1"]["error_total_medio"] is None


def test_failed_method_is_left_out_not_fatal(db, monkeypatch, fake_engine):
    original = mpm_module.MPMService._predict_with_legacy_engine

    def flaky(self, search, db):
        if search.id == 3:
            raise Exception("sin clima")
        return original(self, search, db)

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", flaky)
    result = MPMPerformanceService().get_performance(db, months=1, cut_day=1)
    assert set(result["months"][0]["methods"]) == {"1", "2", "4"}
    assert result["summary"]["3"]["meses"] == 0


@pytest.mark.parametrize("months,cut_day", [(0, 1), (13, 1), (12, 0), (12, 29)])
def test_service_rejects_out_of_range(db, months, cut_day):
    with pytest.raises(ValueError):
        MPMPerformanceService().get_performance(db, months=months, cut_day=cut_day)


def test_cache_avoids_recomputing(db, fake_engine):
    service = MPMPerformanceService()
    first = service.get_performance(db, months=2, cut_day=5)
    assert len(fake_engine) == 8
    second = service.get_performance(db, months=2, cut_day=5)
    assert len(fake_engine) == 8 and second == first
    # Otro corte es otra entrada; un rango más largo solo calcula los meses nuevos.
    service.get_performance(db, months=2, cut_day=6)
    assert len(fake_engine) == 16
    service.get_performance(db, months=3, cut_day=5)
    assert len(fake_engine) == 20


def test_cache_expires_and_notices_new_demand(db, fake_engine, monkeypatch):
    service = MPMPerformanceService()
    service.get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 4
    db.query(Demand).filter(Demand.fecha == datetime(2025, 6, 30)).update({"total": 1.0})
    db.commit()  # la demanda real cambió: no se reutiliza lo calculado con la anterior
    service.get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 8
    monkeypatch.setattr(perf, "CACHE_TTL_SECONDS", -1.0)
    service.get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 12


def test_cache_is_not_shared_between_databases(db, fake_engine, monkeypatch):
    MPMPerformanceService().get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 4
    monkeypatch.setattr(perf, "tenant_id_from_bind", lambda session: "otra-empresa")
    MPMPerformanceService().get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 8


@pytest.fixture
def biased_engine(monkeypatch):
    """Como ``fake_engine`` pero con un sesgo por mes (por defecto +10 %): ``bias[(año, mes)] = fracción``."""
    bias = {}
    calls = []

    def predict(self, search, db):
        calls.append((search.last_date, search.id))
        cut = date.fromisoformat(search.last_date)
        days = _days(cut.replace(day=1), (cut.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1))
        factor = 1 + bias.get((cut.year, cut.month), 0.1)
        historic = [_demand(d) for d in days if d <= cut]
        prediction = [_demand(d) * factor for d in days if d > cut]
        return {"historic_demands": historic, "prediction": prediction,
                "total_predictions": sum(historic) + sum(prediction)}

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", predict)
    return bias, calls


def _set_division(db, fecha_limite: str, porcentaje: float):
    db.execute(text("CREATE TABLE demand_split_config (id INTEGER PRIMARY KEY, fecha_limite TEXT, porcentaje REAL)"))
    db.execute(text("INSERT INTO demand_split_config (id, fecha_limite, porcentaje) VALUES (1, :f, :p)"),
               {"f": fecha_limite, "p": porcentaje})
    db.commit()


def test_months_after_the_market_division_are_flagged_and_excluded(db, biased_engine):
    bias, _ = biased_engine
    bias[(2025, 6)] = 0.9  # mes con cambio de mercado: error enorme
    bias[(2025, 5)] = 0.3
    _set_division(db, "2025-04-30", 70.0)
    result = MPMPerformanceService().get_performance(db, months=4, cut_day=1)
    assert result["division_mercado"] == {"fecha_limite": "2025-04-30", "porcentaje": 70.0}
    flags = {row["month"]: row["afectado_por_division_mercado"] for row in result["months"]}
    assert flags == {"2025-03": False, "2025-04": False, "2025-05": True, "2025-06": True}
    summary = result["summary"]["1"]
    assert summary["meses_excluidos"] == ["2025-05", "2025-06"]
    errors = {row["month"]: row["methods"]["1"]["error_total_pct"] for row in result["months"]}
    assert summary["error_total_medio_sin_marcados"] == pytest.approx((errors["2025-03"] + errors["2025-04"]) / 2, abs=0.001)
    assert summary["error_total_medio"] == pytest.approx(sum(errors.values()) / 4, abs=0.001)
    assert summary["error_total_medio"] > summary["error_total_medio_sin_marcados"]


def test_division_at_100_percent_is_not_a_division(db, biased_engine):
    _set_division(db, "2025-04-30", 100.0)
    result = MPMPerformanceService().get_performance(db, months=2, cut_day=1)
    assert result["division_mercado"] is None
    assert [row["afectado_por_division_mercado"] for row in result["months"]] == [False, False]


def test_without_division_a_month_with_extreme_bias_in_all_methods_is_flagged(db, biased_engine):
    bias, _ = biased_engine
    bias[(2025, 5)] = 0.6
    result = MPMPerformanceService().get_performance(db, months=3, cut_day=1)
    assert result["division_mercado"] is None
    assert {row["month"]: row["afectado_por_division_mercado"] for row in result["months"]} == {
        "2025-04": False, "2025-05": True, "2025-06": False}
    assert result["summary"]["2"]["meses_excluidos"] == ["2025-05"]


def test_median_is_the_main_figure_and_resists_one_bad_month(db, biased_engine):
    bias, _ = biased_engine
    bias[(2025, 4)] = 0.05
    bias[(2025, 5)] = 0.08
    bias[(2025, 6)] = 0.9
    result = MPMPerformanceService().get_performance(db, months=3, cut_day=1)
    summary = result["summary"]["3"]
    errors = sorted(row["methods"]["3"]["error_total_pct"] for row in result["months"])
    assert summary["error_total_mediano"] == pytest.approx(errors[1], abs=0.001)
    assert summary["error_total_medio"] == pytest.approx(sum(errors) / 3, abs=0.001)
    assert summary["error_total_mediano"] < summary["error_total_medio"]
    assert {"mape_mediano", "sesgo_mediano"} <= set(summary)


def test_failed_methods_are_reported_and_failures_are_cached_briefly(db, monkeypatch, fake_engine):
    original = mpm_module.MPMService._predict_with_legacy_engine
    calls = []

    def flaky(self, search, db):
        calls.append(search.id)
        if search.id == 3:
            raise RuntimeError("sin clima")
        return original(self, search, db)

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", flaky)
    service = MPMPerformanceService()
    first = service.get_performance(db, months=1, cut_day=1)
    assert first["metodos_omitidos"] == [{"month": "2025-06", "method": 3, "motivo": "falló: RuntimeError: sin clima"}]
    assert calls.count(3) == 1
    service.get_performance(db, months=1, cut_day=1)
    assert calls.count(3) == 1  # el fallo quedó en caché
    monkeypatch.setattr(perf, "FAILURE_TTL_SECONDS", -1.0)
    service.get_performance(db, months=1, cut_day=2)
    service.get_performance(db, months=1, cut_day=2)
    assert calls.count(3) == 3  # TTL vencido: se reintenta


def test_unmeasurable_month_is_reported_as_omitted_method(db, fake_engine, monkeypatch):
    monkeypatch.setattr(perf, "score", lambda *args, **kwargs: None)
    result = MPMPerformanceService().get_performance(db, months=1, cut_day=1)
    assert result["months"] == [] and len(result["metodos_omitidos"]) == 4
    assert all("no medible" in item["motivo"] for item in result["metodos_omitidos"])


def test_omitted_months_are_listed(db, fake_engine):
    _remove(db, date(2025, 5, 17))
    result = MPMPerformanceService().get_performance(db, months=2, cut_day=1)
    assert [item["month"] for item in result["meses_omitidos"]] == ["2025-05"]


def test_cache_key_includes_artifact_and_env(db, fake_engine, monkeypatch):
    service = MPMPerformanceService()
    service.get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 4
    monkeypatch.setattr(perf, "_artifact_fingerprint", lambda: (123, 456))  # artefacto climático recalibrado
    service.get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 8
    monkeypatch.setenv("MPM_OPERATIONAL_NOWCAST", "off")
    service.get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 12


def test_nothing_is_cached_when_the_tenant_is_unknown(db, fake_engine, monkeypatch):
    monkeypatch.setattr(perf, "tenant_id_from_bind", lambda session: None)
    service = MPMPerformanceService()
    service.get_performance(db, months=1, cut_day=1)
    service.get_performance(db, months=1, cut_day=1)
    assert len(fake_engine) == 8 and not perf._cache


def test_cache_is_bounded_fifo(db, fake_engine, monkeypatch):
    monkeypatch.setattr(perf, "_CACHE_MAX_ENTRIES", 5)
    MPMPerformanceService().get_performance(db, months=3, cut_day=1)  # 12 entradas
    assert len(perf._cache) == 5


def test_concurrent_cold_requests_compute_once(db, monkeypatch):
    calls, started = [], threading.Event()

    def slow(self, search, db):
        calls.append(search.id)
        started.set()
        time.sleep(0.3)
        return {"historic_demands": [], "prediction": [1.0] * 29, "total_predictions": 29.0}

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", slow)
    service = MPMPerformanceService()
    real = [1.0] * 30
    results = []
    threads = [threading.Thread(target=lambda: results.append(
        service._method_metrics(db, "empresa", 2025, 6, 1, 1, real))) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1 and len(results) == 5
    assert all(item == results[0] for item in results) and results[0][0] is not None
    assert not perf._inflight


def test_waiter_gives_up_when_the_time_budget_runs_out(db, monkeypatch):
    def slow(self, search, db):
        time.sleep(0.4)
        return {"historic_demands": [], "prediction": [1.0] * 29, "total_predictions": 29.0}

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", slow)
    service = MPMPerformanceService()
    real = [1.0] * 30
    owner = threading.Thread(target=lambda: service._method_metrics(db, "empresa", 2025, 6, 1, 1, real))
    owner.start()
    time.sleep(0.1)
    with pytest.raises(perf._BudgetExceeded):
        service._method_metrics(db, "empresa", 2025, 6, 1, 1, real, deadline=time.monotonic() + 0.05)
    owner.join()


def test_time_budget_returns_computed_months_and_the_rest_as_pending(db, monkeypatch):
    calls = []

    def slow(self, search, db):
        calls.append(search.id)
        time.sleep(0.05)
        cut = date.fromisoformat(search.last_date)
        days = _days(cut.replace(day=1), (cut.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1))
        prediction = [_demand(d) for d in days if d > cut]
        return {"historic_demands": [], "prediction": prediction, "total_predictions": sum(prediction)}

    monkeypatch.setattr(mpm_module.MPMService, "_predict_with_legacy_engine", slow)
    service = MPMPerformanceService()
    partial = service.get_performance(db, months=4, cut_day=1, budget_seconds=0.1)
    assert [row["month"] for row in partial["months"]] == ["2025-06"]  # los más recientes primero
    assert partial["meses_pendientes"] == ["2025-03", "2025-04", "2025-05"] and partial["parcial"] is True
    done = service.get_performance(db, months=4, cut_day=1, budget_seconds=None)
    assert [row["month"] for row in done["months"]] == ["2025-03", "2025-04", "2025-05", "2025-06"]
    assert done["meses_pendientes"] == [] and len(calls) == 16  # junio no se recalculó


@pytest.fixture
def real_engine(monkeypatch):
    """Motor real (modelo climático incluido) con un clima sintético, sin tocar el motor."""
    from datetime import timedelta as td

    def climate(self, db, search, city):
        if city == "Cesar":
            raise ValueError("No se encontraron datos climáticos para Cesar")
        first, last = date.fromisoformat(search.fecha_inicio), date.fromisoformat(search.fecha_fin)
        days = [first + td(days=i) for i in range((last - first).days + 1)]
        return {
            "lista_fechas": [d.isoformat() for d in days],
            "temperaturas": [[27.0 + (d.toordinal() % 5) * 0.3 + h * 0.01 for h in range(24)] for d in days],
            "humedades": [[80.0] * 24 for _ in days],
            "velocidades": [[2.0] * 24 for _ in days],
        }

    monkeypatch.setattr(mpm_module.ClimateService, "get_climate_per_city", climate)


@pytest.mark.parametrize("method,scenario", [(1, 0), (2, 1), (3, 1), (4, 0)])
def test_month_total_matches_predict(db, real_engine, method, scenario):
    result = MPMPerformanceService().get_performance(db, months=1, cut_day=10)
    metrics = result["months"][0]["methods"][str(method)]
    direct = mpm_module.MPMService()._predict_with_legacy_engine(
        MPMPredictSchema(id=method, last_date="2025-06-10", previous_days=0, type=scenario), db)
    assert metrics["forecast_total"] == pytest.approx(direct["total_predictions"], abs=0.01)
    actual = result["months"][0]["actual_total"]
    assert metrics["sesgo_pct"] == pytest.approx(100 * (direct["total_predictions"] - actual) / actual, abs=0.001)


@pytest.fixture
def client(db, fake_engine):
    pytest.importorskip("httpx", reason="TestClient requiere httpx")
    from fastapi.testclient import TestClient
    from api.config.database import get_db
    from api.main import app
    from api.services.auth_service import get_current_user

    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_current_user] = lambda: "service"
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_endpoint_defaults_and_contract(client):
    response = client.get("/v1/mpm/performance/")
    assert response.status_code == 200
    assert [row["month"] for row in response.json()["months"]] == [
        "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]  # months por defecto: 6
    response = client.get("/v1/mpm/performance/?months=2")
    assert response.status_code == 200
    body = response.json()
    assert body["cut_day"] == 1 and body["scenario"] == "soleado"
    assert {"nota", "months", "summary", "avisos", "tipo_validacion", "meses_pendientes"} <= set(body)
    assert [row["month"] for row in body["months"]] == ["2025-05", "2025-06"]


@pytest.mark.parametrize("query", ["months=0", "months=13", "months=abc", "cut_day=0", "cut_day=29"])
def test_endpoint_validation_422(client, query):
    assert client.get(f"/v1/mpm/performance/?{query}").status_code == 422


def test_endpoint_requires_auth(db):
    pytest.importorskip("httpx", reason="TestClient requiere httpx")
    from fastapi.testclient import TestClient
    from api.main import app

    app.dependency_overrides.clear()
    assert TestClient(app).get("/v1/mpm/performance/").status_code == 401
