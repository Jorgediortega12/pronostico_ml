"""``MPMService.predict``: integración del modelo climático, contrato, rollback y consultas de clima."""

import calendar
import sqlite3
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from api.config.schemas import MPMPredictSchema
from api.other_models.demand import Demand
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


# ── Demanda operativa adelantada (métodos 2 y 3) ────────────────────────────────────────────────────────────────────
RATIO = 1.05


@pytest.fixture
def op_db():
    engine = create_engine("sqlite://", connect_args={"detect_types": sqlite3.PARSE_DECLTYPES})
    Demand.__table__.create(engine)
    columns = ", ".join(f"p{h} FLOAT" for h in range(1, 25))
    with engine.begin() as connection:
        connection.execute(text(f"CREATE TABLE actualizaciondatos (ucp TEXT, fecha DATE, {columns})"))
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def _fill(db, last_commercial="2025-06-10", last_operational="2025-06-14", ratio=RATIO, factor=1.0):
    """Demanda comercial hasta ``last_commercial`` y operativa (3 ucp) hasta ``last_operational``."""
    day = date(2025, 5, 1)
    while day <= date.fromisoformat(last_operational):
        if day <= date.fromisoformat(last_commercial):
            db.add(Demand(fecha=datetime.combine(day, datetime.min.time()), total=_demand(day), file_type="txf"))
        hour = _demand(day) / ratio / 1000 / 3 / 24 * (factor if day > date.fromisoformat(last_commercial) else 1.0)
        for ucp in ("Bolivar", "CordobaSucre", "Planeta"):
            values = ", ".join([f":h{i}" for i in range(24)])
            db.execute(
                text(f"INSERT INTO actualizaciondatos VALUES (:ucp, :fecha, {values})"),
                {"ucp": ucp, "fecha": day, **{f"h{i}": hour for i in range(24)}},
            )
        day += timedelta(days=1)
    db.commit()


def _nowcast_predict(service, db, method=2, last=LAST):
    return service.predict(MPMPredictSchema(id=method, last_date=last, previous_days=0, type=1), db)


@pytest.mark.parametrize("method", [2, 3])
def test_operational_days_replace_the_prediction(service, op_db, method):
    _fill(op_db)
    plain = _nowcast_predict(service, None, method)  # sin base: sin estimación
    result = _nowcast_predict(service, op_db, method)
    assert set(result) == CONTRACT
    assert result["historic_demands"] == plain["historic_demands"] and len(result["prediction"]) == 20
    for index in range(4):  # 11 a 14 de junio con dato operativo completo
        day = date(2025, 6, 11 + index)
        assert result["prediction"][index] == pytest.approx(_demand(day), rel=1e-6)
        assert result["prediction"][index] != pytest.approx(plain["prediction"][index], rel=1e-4)
    assert result["prediction"][4:] == pytest.approx(plain["prediction"][4:])
    assert result["total_predictions"] == pytest.approx(
        sum(result["historic_demands"]) + sum(result["prediction"]))


def test_operational_query_covers_the_longest_ratio_window(service, op_db):
    _fill(op_db)
    captured = []
    original = op_db.execute

    def spy(statement, params=None, *args, **kwargs):
        captured.append(params)
        return original(statement, params, *args, **kwargs)

    op_db.execute = spy
    _nowcast_predict(service, op_db)
    config = mpm_module.operational.DEFAULT
    needed = max(config.window_days, config.group_window_days)
    start = next(p["start"] for p in captured if p and "start" in p)
    assert (date(2025, 6, 10) - start).days >= needed


@pytest.mark.parametrize("method", [1, 4])
def test_methods_1_and_4_ignore_the_operational_demand(service, op_db, method):
    _fill(op_db)
    assert _nowcast_predict(service, op_db, method) == _nowcast_predict(service, None, method)


def test_switch_off_restores_the_previous_result(service, op_db, monkeypatch):
    _fill(op_db)
    plain = _nowcast_predict(service, None)
    assert _nowcast_predict(service, op_db)["prediction"] != plain["prediction"]
    monkeypatch.setenv("MPM_OPERATIONAL_NOWCAST", "off")
    assert _nowcast_predict(service, op_db) == plain


def test_missing_operational_table_is_silent(service):
    engine = create_engine("sqlite://")
    Demand.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    session.add(Demand(fecha=datetime(2025, 6, 10), total=1.0, file_type="txf"))
    session.commit()
    assert _nowcast_predict(service, session) == _nowcast_predict(service, None)


def test_never_looks_past_the_requested_date(service, op_db):
    # Demanda comercial hasta el 14: con last_date = 10 ya se conocen días comerciales posteriores.
    _fill(op_db, last_commercial="2025-06-14", last_operational="2025-06-14")
    assert _nowcast_predict(service, op_db, last="2025-06-10") == _nowcast_predict(service, None, last="2025-06-10")


def test_unstable_ratio_switches_it_off(service, op_db):
    _fill(op_db)
    scaled = ", ".join(f"p{h} = p{h} * 2" for h in range(1, 25))
    op_db.execute(text(f"UPDATE actualizaciondatos SET {scaled} WHERE fecha = '2025-06-09' AND ucp = 'Bolivar'"))
    op_db.commit()
    assert _nowcast_predict(service, op_db) == _nowcast_predict(service, None)


def test_incomplete_operational_days_are_not_used(service, op_db):
    _fill(op_db)
    op_db.execute(text("DELETE FROM actualizaciondatos WHERE fecha >= '2025-06-13' AND ucp = 'Planeta'"))
    op_db.execute(text("UPDATE actualizaciondatos SET p7 = 0 WHERE fecha = '2025-06-12'"))
    op_db.commit()
    plain = _nowcast_predict(service, None)["prediction"]
    result = _nowcast_predict(service, op_db)["prediction"]
    assert result[0] == pytest.approx(_demand(date(2025, 6, 11)), rel=1e-6)
    assert result[1:] == pytest.approx(plain[1:])


# --- Escenario climático sobre días con nowcast operativo -------------------

def _fake_nowcast(days_from=0):
    """Nowcast simulado: valor fijo por día para los targets desde ``days_from``."""
    def fake(self, db, requested_date, history, targets, holidays):
        return {day: 2.0e7 for day in targets[days_from:]}
    return fake


@pytest.mark.parametrize("method", [2, 3])
def test_nowcast_covering_all_targets_responds_to_scenario(service, monkeypatch, method):
    monkeypatch.setattr(mpm_module.MPMService, "_operational_nowcast", _fake_nowcast())
    hot, sunny, cool = (_predict(service, method, s)["prediction"] for s in (0, 1, 2))
    assert sunny == [2.0e7] * len(sunny)
    assert all(h > s > c for h, s, c in zip(hot, sunny, cool))


@pytest.mark.parametrize("method", [2, 3])
def test_sunny_with_nowcast_is_unchanged(service, monkeypatch, method):
    monkeypatch.setattr(mpm_module.MPMService, "_operational_nowcast", _fake_nowcast(5))
    calls = []
    real = mpm_module.weather_norm.forecast

    def spy(*args, **kwargs):
        calls.append(kwargs["scenario"])
        return real(*args, **kwargs)

    monkeypatch.setattr(mpm_module.weather_norm, "forecast", spy)
    sunny = _predict(service, method, 1)["prediction"]
    assert calls == [1]  # sin corrida extra
    assert sunny[5:] == [2.0e7] * (len(sunny) - 5)


@pytest.mark.parametrize("method", [2, 3])
def test_switch_off_restores_previous_behavior(service, monkeypatch, method):
    monkeypatch.setattr(mpm_module.MPMService, "_operational_nowcast", _fake_nowcast())
    monkeypatch.setenv("MPM_NOWCAST_SCENARIO", "off")
    hot, sunny, cool = (_predict(service, method, s)["prediction"] for s in (0, 1, 2))
    assert hot == sunny == cool == [2.0e7] * len(sunny)


@pytest.mark.parametrize("method", [2, 3])
def test_days_without_nowcast_are_untouched(service, monkeypatch, method):
    plain = {s: _predict(service, method, s)["prediction"] for s in (0, 2)}
    monkeypatch.setattr(mpm_module.MPMService, "_operational_nowcast", _fake_nowcast(5))
    for s in (0, 2):
        with_nowcast = _predict(service, method, s)["prediction"]
        assert with_nowcast[:5] == plain[s][:5]
        assert with_nowcast[5:] != plain[s][5:]


def test_scenario_factor_guard_on_anomalous_values():
    days = [date(2025, 6, d) for d in range(10, 17)]
    nowcast = {d: 100.0 for d in days}
    base = [100.0, 0.0, float("nan"), 100.0, 100.0, -5.0, 100.0]
    scen = [110.0, 110.0, 110.0, 200.0, 50.0, 110.0, float("inf")]
    out = mpm_module._apply_scenario_to_nowcast(nowcast, days, scen, base)
    assert out[days[0]] == pytest.approx(110.0)
    assert [out[d] for d in days[1:]] == [100.0] * 6  # base<=0, NaN, >1,25, <0,8, base<0, inf
    assert nowcast == {d: 100.0 for d in days}  # no muta la entrada
    # límites inclusivos
    edge = mpm_module._apply_scenario_to_nowcast(
        {days[0]: 100.0, days[1]: 100.0}, days[:2], [125.0, 80.0], [100.0, 100.0])
    assert edge[days[0]] == pytest.approx(125.0) and edge[days[1]] == pytest.approx(80.0)


def test_scenario_helper_skips_days_without_nowcast():
    days = [date(2025, 6, 10), date(2025, 6, 11)]
    out = mpm_module._apply_scenario_to_nowcast({days[1]: 10.0}, days, [120.0, 120.0], [100.0, 100.0])
    assert out == {days[1]: pytest.approx(12.0)}
