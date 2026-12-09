"""``MPMService``: desempate de demanda duplicada y división de mercado en el Excel."""

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import openpyxl
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.config.schemas import MPMPredictSchema
from api.other_models.demand import Demand
from api.services import mpm as mpm_module


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Demand.__table__.create(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def _add(db, ident, day, total, file_type="txf"):
    db.add(Demand(id=ident, fecha=datetime.combine(day, datetime.min.time()), total=total, file_type=file_type))


@pytest.mark.parametrize("small_first", [True, False])
def test_duplicated_txf_rows_use_the_scale_of_the_neighbours(db, small_first):
    first = date(2020, 9, 1)
    for i in range(30):  # septiembre sin duplicados
        _add(db, i + 1, first + timedelta(days=i), 19e6)
    ids = (200, 100) if small_first else (100, 200)
    for i in range(5):  # octubre con dos txf por fecha
        day = date(2020, 10, 1) + timedelta(days=i)
        _add(db, ids[0] + i, day, 18.5e6)
        _add(db, ids[1] + i, day, 1.9e6)
    db.commit()

    rows = mpm_module.MPMService()._get_preferred_demands_for_range(
        db, datetime(2020, 10, 1), datetime(2020, 10, 31))
    assert [r.total for r in rows] == [18.5e6] * 5


def test_priority_by_file_type_still_wins(db):
    day = date(2026, 11, 1)
    _add(db, 1, day, 10.0, "tx2")
    _add(db, 2, day, 20.0, "txr")
    _add(db, 3, day, 30.0, "txf")
    _add(db, 4, day + timedelta(days=1), 40.0, "tx2")
    _add(db, 5, day + timedelta(days=1), 50.0, "txr")
    db.commit()
    rows = mpm_module.MPMService()._get_preferred_demands_for_range(
        db, datetime(2026, 11, 1), datetime(2026, 11, 30))
    assert [r.total for r in rows] == [30.0, 50.0]


def test_excel_split_does_not_scale_real_days_after_the_limit(monkeypatch):
    dates = [f"2026-09-{d:02d}" for d in range(1, 31)]
    monkeypatch.setattr(
        mpm_module.DemandConfigService, "get_config",
        lambda self, db: SimpleNamespace(porcentaje=50.0, fecha_limite=date(2026, 9, 4)),
    )

    def predict(self, search, db):
        return {"dates": dates, "historic_demands": [10e6] * 10, "prediction": [8e6] * 20,
                "total_predictions": 260e6}

    monkeypatch.setattr(mpm_module.MPMService, "predict", predict)
    buffer = mpm_module.MPMService().generate_comparison_excel(
        MPMPredictSchema(id=2, last_date="2026-09-10", previous_days=0, type=1), None)
    sheet = openpyxl.load_workbook(buffer).active
    total_row = next(r for r in sheet.iter_rows() if r[0].value == "TOTAL (GW)")
    # 4 reales hasta el límite x0.5, 6 reales posteriores sin tocar, 20 pronosticados x0.5.
    expected = (4 * 5 + 6 * 10 + 20 * 4)
    assert [c.value for c in total_row[2:6]] == pytest.approx([expected] * 4)
    # El total del promedio de métodos usa la misma unidad (no queda dividido por 1000).
    assert total_row[6].value == pytest.approx(expected)
