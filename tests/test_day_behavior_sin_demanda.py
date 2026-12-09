"""Perfil diario: un periodo sin demanda histórica da un mensaje claro y no un KeyError 'ano'."""
from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.config.schemas import DayBehaviorSchema
from api.other_models.demand import Demand, MonthlyDemand
from api.services.forecast import ForecastService


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Demand.__table__.create(engine)
    MonthlyDemand.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def _servicio(monkeypatch):
    servicio = ForecastService.__new__(ForecastService)
    monkeypatch.setattr(
        ForecastService, "predict",
        lambda self, search, db: {"monthly_predictions": {"fechas": ["2026-12-01"], "valores_pronostico": [5e8]}},
    )
    return servicio


def _busqueda(lag):
    return DayBehaviorSchema(lag=lag, start_date="2026-12-10", end_date="2026-12-31",
                             model_type=1, model_id=4, user_id=1, session_id=1)


def test_periodo_futuro_con_lag_cero_explica_que_no_hay_historia(db, monkeypatch):
    with pytest.raises(ValueError) as error:
        _servicio(monkeypatch).get_day_behavior(_busqueda(lag=0), db)
    mensaje = str(error.value)
    assert "No hay demanda histórica" in mensaje
    assert "lag de 1 año" in mensaje
    assert "'ano'" not in mensaje


def _demanda_diaria(db):
    db.add(Demand(id=1, fecha=datetime(2025, 12, 15), total=1.0, file_type="txf", tipo_fecha="1",
                  **{f"hora_{i}": 1.0 for i in range(1, 25)}))
    db.commit()


def test_sin_demanda_mensual_tambien_explica_el_problema(db, monkeypatch):
    _demanda_diaria(db)
    with pytest.raises(ValueError) as error:
        _servicio(monkeypatch).get_day_behavior(_busqueda(lag=1), db)
    assert "No hay demanda mensual" in str(error.value)
    assert "'ano'" not in str(error.value)


def test_con_lag_uno_y_demanda_previa_sigue_funcionando(db, monkeypatch):
    _demanda_diaria(db)
    db.add(MonthlyDemand(year=2025, month=12, value=1e9))
    db.commit()
    resultado = _servicio(monkeypatch).get_day_behavior(_busqueda(lag=1), db)
    assert resultado["data"][0]["mes"] == 12
