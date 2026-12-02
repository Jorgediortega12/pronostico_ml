"""Integración con la BD local (se omite si no está disponible): historia real -> check, evaluación de id 4 y estado."""
from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from api.services import retrain_service as svc
from api.services.model_registry import TenantRegistry, tenant_id_from_bind
from training.common.config import database_url

pytestmark = pytest.mark.integration_db


@pytest.fixture(scope="module")
def engine():
    try:
        eng = create_engine(database_url())
        with eng.connect() as c:
            c.execute(text('SELECT 1 FROM "PRONOSTICO_demands" LIMIT 1'))
    except Exception as exc:
        pytest.skip(f"BD no disponible: {type(exc).__name__}")
    return eng


@pytest.fixture
def db(engine):
    s = sessionmaker(bind=engine)()
    yield s
    s.close()


def test_check_con_historia_real(db, artifacts_dir):
    tid = tenant_id_from_bind(db)
    chk = svc.check(db, tid)
    assert {"should_retrain", "razones", "metricas_recientes", "evaluado_en"} <= set(chk)
    assert all(r["codigo"] in ("nuevo_mes_txf", "mape_alto", "degradacion", "cooldown") for r in chk["razones"])
    assert [m["id"] for m in chk["metricas_recientes"]] == [1, 2, 3, 4]


def test_execute_id4_y_baseline_con_historia_real(db, artifacts_dir):
    tid = tenant_id_from_bind(db)
    reg = TenantRegistry(tid)
    ds = svc.load_dataset(db)
    out = svc.execute(reg, ds, [4])
    assert out["resultados"][0]["decision"] == "sin_cambio" and out["mejor_modelo"] == 4
    st = svc.build_status(tid)
    assert st["modelos"][3]["mape_h1_12"] is not None and st["baseline"]["mape"] is not None
