"""``MPMService.predict``: integración del modelo climático, contrato, rollback y consultas de clima."""

import calendar
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest

from api.config.schemas import MPMPredictSchema
from api.services import mpm as mpm_module
from api.services.mpm_legacy import predict_month

CONTRACT = {"historic_demands", "prediction", "dates", "day_types", "temp", "max_temp", "min_temp",
            "total_predictions", "clima"}
CLIMATE_FIELDS = {f"{v}_{s}" for v in ("temp", "hum", "vel") for s in ("max", "min", "avg")}
LAST = "2025-06-10"


def _demand(day: date) -> float:
    return 2.4e7 * {5: 0.92, 6: 0.85}.get(day.weekday(), 1.0) + (day.toordinal() % 7) * 1e4


@pytest.fixture
def service(monkeypatch):
    queries = []

    def demands(self, db, start, end):
        days = [start.date() + timedelta(days=i) for i in range((end - start).days + 1)]
        return [SimpleNamespace(fecha=datetime.combine(d, datetime.min.time()), total=_demand(d)) for d in days]

    def climate(self, db, search, city):
        queries.append(city)
        if city == "Cesar":
            raise ValueError("No se encontraron datos climáticos para Cesar")
        first, last = date.fromisoformat(search.fecha_inicio), date.fromisoformat(search.fecha_fin)
        days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
        rows = [d for d in days for _ in range(2)]  # filas duplicadas
        return {
            "lista_fechas": [d.isoformat() for d in rows],
            "temperaturas": [[27.0 + (d.toordinal() % 5) * 0.3 + h * 0.01 for h in range(24)] for d in rows],
            "humedades": [[80.0] * 24 for _ in rows],
            "velocidades": [[2.0] * 24 for _ in rows],
        }

    monkeypatch.delenv("MPM_CLIMATE_MODEL", raising=False)
    monkeypatch.setattr(mpm_module.MPMService, "_get_preferred_demands_for_range", demands)
    monkeypatch.setattr(mpm_module.ClimateService, "get_climate_per_city", climate)
    instance = mpm_module.MPMService()
    instance.queries = queries
    return instance


def _predict(service, method, scenario=1, last=LAST):
    return service.predict(MPMPredictSchema(id=method, last_date=last, previous_days=0, type=scenario), None)


@pytest.mark.parametrize("method", [1, 2, 3, 4])
def test_response_contract(service, method):
    result = _predict(service, method)
    assert set(result) == CONTRACT
    assert result["dates"] == [f"2025-06-{d:02d}" for d in range(1, 31)]
    assert len(result["historic_demands"]) == 10 and len(result["prediction"]) == 20
    for key in ("day_types", "temp", "max_temp", "min_temp"):
        assert len(result[key]) == 30
    assert set(result["clima"]) == {"bolivar", "cesar", "cordoba_sucre"}
    for city in result["clima"].values():
        assert set(city) == CLIMATE_FIELDS and all(len(series) == 30 for series in city.values())
    assert result["temp"] == result["clima"]["bolivar"]["temp_avg"]
    assert result["temp"][0] is not None
    assert result["clima"]["cesar"]["temp_avg"] == [None] * 30
    if method != 4:  # en el método 4 el total legacy es medianas x conteos
        assert result["total_predictions"] == pytest.approx(
            sum(result["historic_demands"]) + sum(result["prediction"]))


@pytest.mark.parametrize("method", [1, 2, 3, 4])
def test_one_climate_query_per_city(service, method):
    _predict(service, method)
    assert sorted(service.queries) == ["Bolivar", "Cesar", "CordobaSucre"]


@pytest.mark.parametrize("method", [2, 3])
def test_scenarios_order_every_day(service, method):
    hot, sunny, cool = (_predict(service, method, s)["prediction"] for s in (0, 1, 2))
    assert all(h > s > c for h, s, c in zip(hot, sunny, cool))
    assert 1.01 < sum(hot) / sum(cool) < 1.12


@pytest.mark.parametrize("method", [2, 3])
def test_legacy_rollback(service, monkeypatch, method):
    new = _predict(service, method)
    monkeypatch.setenv("MPM_CLIMATE_MODEL", "legacy")
    old = _predict(service, method)
    assert old["prediction"] != new["prediction"]
    assert set(old) == CONTRACT
    # Con clima en todos los días el motor anterior ignora el escenario.
    assert _predict(service, method, 0)["prediction"] == _predict(service, method, 2)["prediction"]


def test_unavailable_artifact_falls_back_to_legacy(service, monkeypatch, caplog):
    monkeypatch.setenv("MPM_CLIMATE_MODEL", "legacy")
    legacy = _predict(service, 2)
    monkeypatch.delenv("MPM_CLIMATE_MODEL")

    def broken():
        raise FileNotFoundError("sin artefacto")

    monkeypatch.setattr(mpm_module.weather_norm, "load_model", broken)
    with caplog.at_level("WARNING", logger=mpm_module.logger.name):
        assert _predict(service, 2) == legacy
    assert "motor anterior" in caplog.text and "sin artefacto" in caplog.text


@pytest.mark.parametrize("method", [1, 4])
def test_methods_1_and_4_still_use_the_legacy_engine(service, monkeypatch, method):
    captured = {}

    def spy(**kwargs):
        captured.update(kwargs)
        captured["result"] = predict_month(**kwargs)
        return captured["result"]

    def forbidden(*args, **kwargs):
        raise AssertionError("el modelo climático no aplica a los métodos 1 y 4")

    monkeypatch.setattr(mpm_module, "predict_month", spy)
    monkeypatch.setattr(mpm_module.weather_norm, "forecast", forbidden)
    result = _predict(service, method)
    assert captured["method_id"] == method
    assert result["prediction"] == captured["result"].daily_predictions
    assert result["total_predictions"] == pytest.approx(captured["result"].total_gw * 1_000_000)
    assert len(captured["previous_days_demand"]) == 31  # mayo completo


def test_complete_month_has_no_predictions(service):
    result = _predict(service, 3, last="2025-06-30")
    assert result["prediction"] == []
    assert result["total_predictions"] == pytest.approx(sum(result["historic_demands"]))


def test_get_demand_aligns_climate_by_date(service):
    result = service.get_demand(2025, 6, 5, None)
    days = calendar.monthrange(2025, 6)[1] + 5
    assert len(result["dates"]) == days
    for key in ("temp", "max_temp", "min_temp"):
        assert len(result[key]) == days and all(v is not None for v in result[key])
    first = date.fromisoformat(result["dates"][0])
    assert result["temp"][0] == pytest.approx(27.0 + (first.toordinal() % 5) * 0.3 + 0.115, abs=0.006)


@pytest.mark.parametrize("legacy", [False, True])
def test_excel_method_names_follow_the_active_engine(service, monkeypatch, legacy):
    from openpyxl import load_workbook

    if legacy:
        monkeypatch.setenv("MPM_CLIMATE_MODEL", "legacy")
    monkeypatch.setattr(
        mpm_module.DemandConfigService, "get_config",
        lambda self, db: SimpleNamespace(porcentaje=100, fecha_limite=date(2020, 1, 1)),
    )
    buffer = service.generate_comparison_excel(
        MPMPredictSchema(id=1, last_date=LAST, previous_days=0, type=0), None)
    header = load_workbook(buffer).active["D7"].value
    assert ("surrogate" in header) is legacy


@pytest.mark.parametrize("selected, requested, expected, label", [
    (1, 0, 1, "Soleado (por defecto)"),
    (4, 0, 1, "Soleado (por defecto)"),
    (2, 0, 0, "Caluroso"),
    (3, 2, 2, "Fresco"),
])
def test_excel_climate_scenario(service, monkeypatch, selected, requested, expected, label):
    from openpyxl import load_workbook

    monkeypatch.setattr(
        mpm_module.DemandConfigService, "get_config",
        lambda self, db: SimpleNamespace(porcentaje=100, fecha_limite=date(2020, 1, 1)),
    )
    original, types = service.predict, {}

    def spy(search, db):
        types[search.id] = search.type
        return original(search, db)

    monkeypatch.setattr(service, "predict", spy)
    sheet = load_workbook(service.generate_comparison_excel(
        MPMPredictSchema(id=selected, last_date=LAST, previous_days=0, type=requested), None)).active

    assert types == {1: 0, 2: expected, 3: expected, 4: 0}
    assert sheet["A6"].value == f"Escenario climático de los métodos 2 y 3: {label}"
    assert sheet["A7"].value == "Fecha"
    first_prediction = 8 + 10  # fila de cabecera + 10 días observados
    for method, column in ((2, "D"), (3, "E")):
        want = _predict(service, method, expected)["prediction"][0] / 1e6
        assert sheet[f"{column}{first_prediction}"].value == pytest.approx(want)
