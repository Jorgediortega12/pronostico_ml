"""Endpoints ``/v1/retrain``: contrato, 409, errores sin database_url (sin BD: engine perezoso, nunca conecta)."""
from __future__ import annotations

import threading
import time

import pytest

pytest.importorskip("httpx", reason="TestClient requiere httpx (pip install httpx)")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from api.config.database import get_db
from api.main import app
from api.services import retrain_service as svc
from api.services.auth_service import get_current_user
from api.services.model_registry import tenant_id_from_url

URL = "postgresql+psycopg2://admin:Sup3rSecret@127.0.0.1:9/empresa_a"
TENANT = tenant_id_from_url(URL)


@pytest.fixture
def client(artifacts_dir):
    eng = create_engine(URL)  # perezoso: no abre conexiones

    def _db():
        db = Session(bind=eng)
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _db
    app.dependency_overrides[get_current_user] = lambda: "service"
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_requiere_jwt(artifacts_dir):
    app.dependency_overrides.pop(get_current_user, None)
    c = TestClient(app)
    assert c.get("/v1/retrain/status").status_code == 401
    assert c.post("/v1/retrain/run", json={}).status_code == 401


def test_status_contrato(client):
    r = client.get("/v1/retrain/status")
    assert r.status_code == 200
    j = r.json()
    assert j["tenant_id"] == TENANT and j["criterio"] == "mape_wf_h1_12" and j["job_activo"] is None
    assert {"mejor_modelo", "ultimo_entreno", "modelos", "baseline"} <= set(j)
    m = j["modelos"][0]
    assert {"id", "nombre", "version", "origen", "entrenado_hasta", "fecha_entrenamiento", "mape", "mape_h1_12", "sesgo",
            "elegible", "es_mejor", "promovible", "versiones"} <= set(m)
    assert "Sup3rSecret" not in r.text and "admin" not in r.text


def test_config_get_put(client):
    cfg = client.get("/v1/retrain/config").json()
    assert cfg == {"margen_promocion": 0.02, "umbral_mape": 7.0, "meses_monitoreo": 6, "modelos": [1, 2, 3, 4], "max_versiones": 5,
                   "cooldown_dias": 7}
    r = client.put("/v1/retrain/config", json={"margen_promocion": 0.05, "modelos": [3, 1, 3], "auto_activo": True, "hora": "03:30"})
    assert r.status_code == 200 and r.json()["margen_promocion"] == 0.05 and r.json()["modelos"] == [1, 3]
    assert "auto_activo" not in r.json()  # los campos de Node (auto_activo/hora) no se guardan aquí
    assert client.get("/v1/retrain/config").json()["margen_promocion"] == 0.05
    assert client.put("/v1/retrain/config", json={"modelos": [7]}).status_code == 422
    assert client.put("/v1/retrain/config", json={"margen_promocion": 3}).status_code == 422
    assert client.put("/v1/retrain/config", json={"modelos": []}).status_code == 422
    assert client.put("/v1/retrain/config", json={"cooldown_dias": 61}).status_code == 422
    assert client.put("/v1/retrain/config", json={"cooldown_dias": -1}).status_code == 422
    r = client.put("/v1/retrain/config", json={"cooldown_dias": 0})
    assert r.status_code == 200 and r.json()["cooldown_dias"] == 0


def test_run_202_y_409_si_hay_job_activo(client, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(svc, "load_dataset", lambda db: object())
    monkeypatch.setattr(svc, "execute", lambda reg, ds, modelos, progress=None: (gate.wait(10), {"resultados": [], "mejor_modelo": 1})[1])
    r = client.post("/v1/retrain/run", json={"modelos": [1, 2], "trigger": "manual", "usuario": "ana@x.co"})
    assert r.status_code == 202
    body = r.json()
    assert set(body) == {"job_id", "estado"} and body["estado"] == "en_cola"
    r2 = client.post("/v1/retrain/run", json={"trigger": "manual"})
    assert r2.status_code == 409 and "detail" in r2.json()
    assert client.get("/v1/retrain/status").json()["job_activo"] == body["job_id"]
    assert client.post("/v1/retrain/rollback", json={"modelo": 1}).status_code == 409  # job activo
    gate.set()
    for _ in range(200):
        j = client.get(f"/v1/retrain/jobs/{body['job_id']}").json()
        if j["estado"] == "completado":
            break
        time.sleep(0.02)
    assert j["estado"] == "completado" and j["progreso"] == 100 and j["mejor_modelo"] == 1
    assert {"job_id", "estado", "progreso", "paso", "trigger", "inicio", "fin", "error", "resultados", "mejor_modelo"} == set(j)
    assert client.post("/v1/retrain/run", json={}).status_code == 202  # liberado


def test_run_valida_cuerpo(client):
    assert client.post("/v1/retrain/run", json={"trigger": "otro"}).status_code == 422
    assert client.post("/v1/retrain/run", json={"modelos": [9]}).status_code == 422


def test_job_inexistente_404(client):
    assert client.get("/v1/retrain/jobs/nope").status_code == 404


def test_rollback_errores_claros(client):
    assert client.post("/v1/retrain/rollback", json={"modelo": 4}).status_code == 422
    assert client.post("/v1/retrain/rollback", json={"modelo": 1}).status_code == 409  # nada a lo cual volver
    assert client.post("/v1/retrain/rollback", json={"modelo": 1, "version": "v1999"}).status_code in (404, 409)


def test_check_sin_bd_responde_error_sin_url(client):
    """Sin base alcanzable el error es genérico y no incluye usuario/clave/host de la URL."""
    r = client.post("/v1/retrain/check", json={"database_url": URL})
    assert r.status_code >= 400
    assert "Sup3rSecret" not in r.text and "admin" not in r.text and "127.0.0.1" not in r.text


def test_validacion_422_no_devuelve_database_url(client):
    r = client.post("/v1/retrain/run", json={"database_url": URL, "trigger": "otro"})
    assert r.status_code == 422 and "Sup3rSecret" not in r.text
