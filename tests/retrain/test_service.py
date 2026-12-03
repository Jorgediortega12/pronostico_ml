"""Lógica de reentrenamiento: decisión, ranking, champion/challenger, jobs (todo sintético, sin BD)."""
from __future__ import annotations

import json
import threading
import time

import numpy as np
import pandas as pd
import pytest

from api.services import forecast_rfxgb as F
from api.services import model_registry as R
from api.services import retrain_service as svc

from .conftest import FAST_RF, make_dataset, synthetic_series, write_stub


# ------------------------------------------------------------------------------------------- decide
M = lambda mape, sesgo=0.0, n=50: {"mape": mape, "sesgo": sesgo, "n": n}  # noqa: E731


def test_promueve_solo_si_mejora_mas_que_el_margen():
    assert svc.decide(M(5.0), M(4.8), 0.02)[0] == "promovido"  # 4% mejor
    assert svc.decide(M(5.0), M(4.95), 0.02)[0] == "sin_cambio"  # mejora < margen
    assert svc.decide(M(5.0), M(5.0), 0.02)[0] == "descartado"
    assert svc.decide(M(5.0), M(5.4), 0.02)[0] == "descartado"


def test_no_promueve_si_empeora_el_sesgo_mas_de_1pp():
    assert svc.decide(M(5.0, sesgo=0.5), M(4.0, sesgo=1.4), 0.02)[0] == "promovido"  # +0.9 pp
    dec, razon = svc.decide(M(5.0, sesgo=0.5), M(4.0, sesgo=-2.0), 0.02)  # |sesgo| 0.5 -> 2.0
    assert dec == "descartado" and "sesgo" in razon


def test_sin_datos_suficientes_no_decide():
    assert svc.decide(M(5.0, n=3), M(1.0, n=3), 0.02)[0] == "sin_cambio"
    assert svc.decide({"mape": None, "n": 0}, M(1.0), 0.02)[0] == "sin_cambio"


# ------------------------------------------------------------------------------------------- ranking
def test_ranking_menor_mape_gana():
    m = {1: {"mape_h1_12": 5.2, "sesgo": 0.3}, 2: {"mape_h1_12": 5.5}, 3: {"mape_h1_12": 3.9, "sesgo": 2.0},
         4: {"mape_h1_12": 4.4}}
    assert svc.rank_models(m) == 3


def test_ranking_empate_menor_a_0_1pp_desempata_por_sesgo():
    m = {1: {"mape_h1_12": 4.00, "sesgo": 2.0}, 3: {"mape_h1_12": 4.08, "sesgo": -0.2}, 4: {"mape_h1_12": 4.5}}
    assert svc.rank_models(m) == 3
    m[3]["mape_h1_12"] = 4.2  # ya no es empate
    assert svc.rank_models(m) == 1


def test_ranking_ignora_modelos_sin_metricas_y_usa_mape_si_falta_h1_12():
    assert svc.rank_models({1: None, 2: {"mape": 6.0}, 3: {}}) == 2
    assert svc.rank_models({}) is None


# ------------------------------------------------------------------------------------------- status sin registry
def test_status_sin_registry_usa_artefactos_incluidos(artifacts_dir, tenant_id):
    st = svc.build_status(tenant_id)
    assert st["tenant_id"] == tenant_id and st["criterio"] == "mape_wf_h1_12"
    assert [m["id"] for m in st["modelos"]] == [1, 2, 3, 4]
    assert all(m["origen"] == "incluido" for m in st["modelos"])
    assert st["modelos"][0]["version"] == "incluido" and st["modelos"][3]["version"] == "v3"
    assert [m["promovible"] for m in st["modelos"]] == [True, True, True, False]
    assert sum(m["es_mejor"] for m in st["modelos"]) == 1
    assert st["mejor_modelo"] in (1, 2, 3, 4) and st["job_activo"] is None
    assert not artifacts_dir.exists()  # consultar el estado no escribe nada


def test_status_refleja_champion_del_tenant_y_versiones(registry, tenant_id):
    tag = {"base": svc.RANKING_BASE}
    v = registry.register_version(1, write_stub, metricas={"mape": 3.1, "mape_h1_12": 3.1, "sesgo": 0.1, **tag},
                                  entrenado_hasta="2026-10")
    for mid, mape in ((2, 4.0), (3, 5.0)):
        registry.set_metricas(mid, {"mape": mape, "mape_h1_12": mape, "sesgo": 0.0, **tag})
    svc._store_climate_metrics(registry, 4, {"mape": 6.0, "mape_h1_12": 6.0, "sesgo": 0.0, **tag})
    m1 = svc.build_status(tenant_id)["modelos"][0]
    assert m1["origen"] == "tenant" and m1["version"] == v and m1["entrenado_hasta"] == "2026-10"
    assert m1["mape_h1_12"] == 3.1
    assert svc.build_status(tenant_id)["mejor_modelo"] == 1  # base común completa: 3.1 < 4 < 5 < 6
    assert {x["version"]: x["champion"] for x in m1["versiones"]} == {v: True, "incluido": False}


# ------------------------------------------------------------------------------------------- execute (deterministico)
def _truth_predictor(ds, factor):
    def fn(train, h):
        origin = pd.Timestamp(train.attrs["origen"])
        targets = pd.date_range(origin + pd.offsets.MonthBegin(1), periods=h, freq="MS")
        return ds.serie.reindex(targets).fillna(1.0).to_numpy() * factor
    return fn


@pytest.fixture
def stub_models(monkeypatch, ds):
    """Champion/challenger deterministas: el champion se equivoca +f_champ %, el challenger +f_chall %."""
    cfg = {"champ": 1.10, "chall": 1.02, "fitted": []}
    monkeypatch.setattr(svc, "load_champion", lambda mid, tid: object())
    monkeypatch.setattr(svc, "champion_predictor", lambda mid, art, serie: _truth_predictor(ds, cfg["champ"]))
    monkeypatch.setattr(svc, "challenger_predictor", lambda mid, art: _truth_predictor(ds, cfg["chall"]))

    def fake_fit_final(mid, art, serie):
        cfg["fitted"].append(mid)
        return (lambda d: write_stub(d, f"modelo{mid}")), f"{serie.index.max():%Y-%m}"

    monkeypatch.setattr(svc, "fit_final", fake_fit_final)
    monkeypatch.setattr(svc, "EVAL_ORIGINS", 6)
    return cfg


def test_promocion_cuando_el_challenger_mejora(registry, ds, stub_models):
    out = svc.execute(registry, ds, [1])
    r = out["resultados"][0]
    assert r["decision"] == "promovido" and r["version_nueva"]
    assert r["mape_challenger"] < r["mape_champion"]
    assert registry.champion(1) == r["version_nueva"]
    assert (registry.version_dir(1, r["version_nueva"]) / "model.joblib").read_text() == "modelo1"
    assert registry.read()["models"]["1"]["metricas"]["mape"] is not None
    assert registry.read()["datos_hasta"] == f"{ds.ultimo_mes:%Y-%m}"


def test_descarte_cuando_el_challenger_es_peor(registry, ds, stub_models):
    stub_models.update(champ=1.01, chall=1.08)
    out = svc.execute(registry, ds, [1])
    r = out["resultados"][0]
    assert r["decision"] == "descartado" and r["version_nueva"] is None
    assert registry.champion(1) is None and registry.read()["models"]["1"]["versions"] == []
    assert stub_models["fitted"] == []  # ni siquiera se ajusta el modelo final


def test_sin_cambio_con_mejora_marginal(registry, ds, stub_models):
    stub_models.update(champ=1.050, chall=1.049)
    assert svc.execute(registry, ds, [1])["resultados"][0]["decision"] == "sin_cambio"
    assert registry.champion(1) is None


def test_promocion_respeta_margen_configurado(registry, ds, stub_models):
    registry.set_config(margen_promocion=0.5)  # exige 50 % de mejora
    stub_models.update(champ=1.10, chall=1.06)  # mejora ~40 % < 50 %
    assert svc.execute(registry, ds, [1])["resultados"][0]["decision"] == "sin_cambio"


def test_rollback_tras_promocion_vuelve_al_incluido(registry, ds, stub_models, tenant_id):
    svc.execute(registry, ds, [1])
    assert registry.champion(1)
    assert svc.rollback(tenant_id, 1) == {"ok": True, "modelo": 1, "version_activa": "incluido"}
    assert registry.champion(1) is None


def test_rollback_solo_modelos_con_pesos_y_sin_job_activo(registry, tenant_id):
    with pytest.raises(svc.RetrainError) as e:
        svc.rollback(tenant_id, 4)
    assert e.value.status_code == 422
    svc._ACTIVE[tenant_id] = "job"
    with pytest.raises(svc.ActiveJobError):
        svc.rollback(tenant_id, 1)


def test_ranking_y_baseline_quedan_en_el_registry(registry, ds, stub_models, monkeypatch):
    # id 3 es el mejor (error 1 %), id 1 error 10 %: el ranking debe elegir el 3
    errs = {1: 1.10, 3: 1.01, 2: 1.06, 4: 1.08}
    monkeypatch.setattr(svc, "champion_predictor", lambda mid, art, serie: _truth_predictor(ds, errs[mid]))
    monkeypatch.setattr(svc, "challenger_predictor", lambda mid, art: _truth_predictor(ds, errs[mid]))
    out = svc.execute(registry, ds, [1, 2, 3])
    assert out["mejor_modelo"] == 3
    reg = registry.read()
    assert reg["mejor_modelo"] == 3 and reg["baseline"]["mape"] is not None
    assert svc.build_status(registry.tenant_id)["mejor_modelo"] == 3


def test_un_modelo_con_error_no_tumba_a_los_demas(registry, ds, stub_models, monkeypatch):
    real = svc.challenger_predictor

    def flaky(mid, art):
        if mid == 2:
            raise ValueError("boom postgresql://u:clave_secreta@h:5432/db")
        return real(mid, art)

    monkeypatch.setattr(svc, "challenger_predictor", flaky)
    out = svc.execute(registry, ds, [1, 2])
    d = {r["id"]: r for r in out["resultados"]}
    assert d[1]["decision"] == "promovido" and d[2]["decision"] == "error"
    assert "clave_secreta" not in json.dumps(out)


def test_id4_solo_se_evalua_no_se_reentrena(registry, ds, stub_models):
    out = svc.execute(registry, ds, [4])
    r = out["resultados"][0]
    assert r["decision"] == "sin_cambio" and "sin pesos" in r["razon"].lower()
    assert stub_models["fitted"] == [] and registry.read()["models"]["4"]["metricas"]["mape"] is not None


# ------------------------------------------------------------------------------------------- RF real (extremo a extremo)
@pytest.mark.parametrize("forzar_promocion", [False, True])
def test_reentreno_real_rf_ciclo_completo(registry, tenant_id, monkeypatch, forzar_promocion):
    """Ciclo real con RF pequeño: walk-forward champion vs challenger, fit final, escritura del artefacto y
    ``load_artifact``/``predict_monthly`` con el tenant. La decisión se fuerza en el caso ``True`` (con datos
    sintéticos el resultado de la comparación no es determinista); la lógica de decisión se prueba aparte."""
    series = synthetic_series(months=110)
    ds = make_dataset(series)
    old = F.fit_model(series.iloc[:60], 1, dict(offset="naive_drift", params=FAST_RF, h_train=24))
    monkeypatch.setattr(svc, "load_champion", lambda mid, tid: old)
    monkeypatch.setattr(svc, "EVAL_ORIGINS", 6)
    if forzar_promocion:
        monkeypatch.setattr(svc, "decide", lambda c, h, m: ("promovido", "forzado"))
    r = svc.execute(registry, ds, [1])["resultados"][0]
    assert r["mape_champion"] is not None and r["mape_challenger"] is not None
    if not forzar_promocion:
        assert r["decision"] in ("promovido", "sin_cambio", "descartado")
        return
    assert r["decision"] == "promovido" and registry.champion(1) == r["version_nueva"]
    art = F.load_artifact(1, tenant_id=tenant_id)
    assert art["train_last_month"] == f"{series.index.max():%Y-%m}"
    assert "n_jobs" not in art["params"]
    assert art["offset"] == old["offset"] and art["h_train"] == old["h_train"]
    pred = F.predict_monthly(1, series, "2025-01-01", "2025-06-01", tenant_id=tenant_id)
    assert len(pred) == 6 and np.isfinite(pred["demanda_kwh"]).all()
    svc.rollback(tenant_id, 1)
    assert F.load_artifact(1, tenant_id=tenant_id) is F.load_artifact(1)


def test_fit_final_rf_escribe_artefacto_cargable(registry, tenant_id):
    series = synthetic_series(months=90)
    old = F.fit_model(series.iloc[:70], 1, dict(offset="naive_drift", params=FAST_RF, h_train=24))
    write, hasta = svc.fit_final(1, old, series)
    v = registry.register_version(1, write, entrenado_hasta=hasta)
    art = F.load_artifact(1, tenant_id=tenant_id)
    assert hasta == f"{series.index.max():%Y-%m}" and art["train_last_month"] == hasta
    assert (registry.version_dir(1, v) / F.METADATA_FILE).exists()
    assert "estimator" not in json.loads((registry.version_dir(1, v) / F.METADATA_FILE).read_text())


# ------------------------------------------------------------------------------------------- check
def test_check_nuevo_mes_y_mape_alto(registry, tenant_id, monkeypatch, ds):
    registry.set_config(umbral_mape=5.0, meses_monitoreo=6)
    monkeypatch.setattr(svc, "load_dataset", lambda db: ds)
    monkeypatch.setattr(svc, "load_champion", lambda mid, tid: object())
    monkeypatch.setattr(svc, "trained_until", lambda mid, art: "2000-01")
    monkeypatch.setattr(svc, "recent_error", lambda mid, art, d, m: {"mape": 8.0 if mid == 1 else 2.0, "sesgo": 0.0, "n": 6})
    chk = svc.check(None, tenant_id)
    codes = {r["codigo"] for r in chk["razones"]}
    assert chk["should_retrain"] and codes == {"mape_alto", "nuevo_mes_txf"}
    assert {m["id"]: m["mape_ult_meses"] for m in chk["metricas_recientes"]}[1] == 8.0


def test_check_sin_motivos_tras_una_corrida(registry, tenant_id, monkeypatch, ds):
    with registry.lock:
        reg = registry.read()
        reg["datos_hasta"] = f"{ds.ultimo_mes:%Y-%m}"
        registry.write(reg)
    monkeypatch.setattr(svc, "load_dataset", lambda db: ds)
    monkeypatch.setattr(svc, "load_champion", lambda mid, tid: object())
    monkeypatch.setattr(svc, "trained_until", lambda mid, art: "2000-01")
    monkeypatch.setattr(svc, "recent_error", lambda mid, art, d, m: {"mape": 2.0, "sesgo": 0.0, "n": 6})
    chk = svc.check(None, tenant_id)
    assert chk["should_retrain"] is False and chk["razones"] == []


def test_check_degradacion_respecto_a_la_referencia(registry, tenant_id, monkeypatch, ds):
    registry.set_metricas(1, {"mape": 3.0, "mape_h1_12": 3.0, "sesgo": 0.0})
    registry.set_config(modelos=[1], umbral_mape=20.0)
    with registry.lock:
        reg = registry.read()
        reg["datos_hasta"] = f"{ds.ultimo_mes:%Y-%m}"
        registry.write(reg)
    monkeypatch.setattr(svc, "load_dataset", lambda db: ds)
    monkeypatch.setattr(svc, "load_champion", lambda mid, tid: object())
    monkeypatch.setattr(svc, "trained_until", lambda mid, art: "2000-01")
    monkeypatch.setattr(svc, "recent_error", lambda mid, art, d, m: {"mape": 5.0, "sesgo": 0.0, "n": 6})
    assert [r["codigo"] for r in svc.check(None, tenant_id)["razones"]] == ["degradacion"]


# ------------------------------------------------------------------------------------------- jobs
def _wait(pred, timeout=10):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def fake_run(monkeypatch, ds):
    gate = threading.Event()
    calls = []

    def fake_execute(reg, dset, modelos, progress=None):
        calls.append(list(modelos))
        progress(50, "trabajando")
        assert gate.wait(10)
        return {"resultados": [{"id": m, "decision": "sin_cambio", "version_nueva": None, "mape_champion": 1.0,
                                "mape_challenger": 1.0, "razon": "ok"} for m in modelos], "mejor_modelo": 3}

    monkeypatch.setattr(svc, "load_dataset", lambda db: ds)
    monkeypatch.setattr(svc, "execute", fake_execute)
    gate.calls = calls
    return gate


def test_job_asincrono_un_solo_job_por_tenant(registry, tenant_id, fake_run):
    job = svc.start_job(tenant_id, None, modelos=[1, 3], trigger="manual", usuario="ana")
    assert job["estado"] == "en_cola" and svc.active_job(tenant_id) == job["job_id"]
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "corriendo")
    assert svc.get_job(tenant_id, job["job_id"])["progreso"] == 50
    with pytest.raises(svc.ActiveJobError) as e:  # 409
        svc.start_job(tenant_id, None)
    assert e.value.status_code == 409
    # otro tenant no se bloquea
    other = R.tenant_id_from_url("postgresql://u:p@otro:5432/b")
    svc._ACTIVE.pop(other, None)
    fake_run.set()
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "completado")
    done = svc.get_job(tenant_id, job["job_id"])
    assert done["progreso"] == 100 and done["mejor_modelo"] == 3 and done["fin"] and done["usuario"] == "ana"
    assert [r["id"] for r in done["resultados"]] == [1, 3]
    assert _wait(lambda: svc.active_job(tenant_id) is None)
    assert svc.start_job(tenant_id, None)["estado"] == "en_cola"  # ya se puede lanzar otro
    fake_run.set()


def test_estado_del_job_persistido_en_jobs_json(registry, tenant_id, fake_run):
    job = svc.start_job(tenant_id, None, modelos=[2])
    fake_run.set()
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "completado")
    on_disk = json.loads(registry.jobs_path.read_text())
    assert on_disk[job["job_id"]]["estado"] == "completado"
    assert svc.get_job(tenant_id, "inexistente") is None


def test_job_huerfano_tras_reinicio_se_marca_error(registry, tenant_id):
    svc._save_job(registry, {"job_id": "viejo", "estado": "corriendo", "progreso": 30, "inicio": R.now_iso(), "resultados": []})
    j = svc.get_job(tenant_id, "viejo")
    assert j["estado"] == "error" and "interrumpi" in j["error"]


def test_error_del_job_no_filtra_credenciales(registry, tenant_id, monkeypatch):
    def boom(db):
        raise RuntimeError("could not connect to postgresql://admin:Sup3rSecret@10.0.0.5:5432/empresa")

    monkeypatch.setattr(svc, "load_dataset", boom)
    job = svc.start_job(tenant_id, None)
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "error")
    blob = json.dumps(svc.get_job(tenant_id, job["job_id"])) + registry.jobs_path.read_text()
    assert "Sup3rSecret" not in blob and "admin" not in blob
    assert svc.active_job(tenant_id) is None


def test_auto_sin_motivos_no_reentrena(registry, tenant_id, monkeypatch, ds):
    monkeypatch.setattr(svc, "load_dataset", lambda db: ds)
    monkeypatch.setattr(svc, "check", lambda db, tid: {"should_retrain": False})
    monkeypatch.setattr(svc, "execute", lambda *a, **k: pytest.fail("no debería ejecutar"))
    job = svc.start_job(tenant_id, None, modelos=[1], trigger="auto")
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "completado")
    assert svc.get_job(tenant_id, job["job_id"])["resultados"][0]["decision"] == "sin_cambio"


def test_auto_con_force_si_reentrena(registry, tenant_id, monkeypatch, ds):
    monkeypatch.setattr(svc, "load_dataset", lambda db: ds)
    monkeypatch.setattr(svc, "check", lambda db, tid: {"should_retrain": False})
    ran = []
    monkeypatch.setattr(svc, "execute", lambda reg, d, m, progress=None: ran.append(m) or {"resultados": [], "mejor_modelo": None})
    job = svc.start_job(tenant_id, None, modelos=[1], trigger="auto", force=True)
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "completado")
    assert ran == [[1]]


def test_modelos_invalidos(registry, tenant_id):
    with pytest.raises(svc.RetrainError):
        svc.start_job(tenant_id, None, modelos=[9])
    assert svc.active_job(tenant_id) is None


def test_sanitize_quita_urls():
    assert "clave" not in svc.sanitize("fallo en postgresql+psycopg2://u:clave@h:5432/db y mas")


# ------------------------------------------------------------------------------------------- M2 sanitize / safe_error
@pytest.mark.parametrize("msg", [
    'connection to server at "10.20.30.40", port 5432 failed: FATAL:  password authentication failed for user "gmr_admin"',
    'could not translate host name "db-interna.empresa.local" to address: Name or service not known',
    'FATAL:  database "afinia_prod" does not exist',
    'connection failed: host=db-interna.empresa.local port=6543 user=gmr_admin dbname=afinia_prod',
    'role "gmr_admin" does not exist',
    'could not connect to server: Connection refused. Is the server running on host 192.168.1.9 and accepting TCP/IP connections on port 5432?',
])
def test_sanitize_oculta_host_usuario_puerto_y_bd(msg):
    out = svc.sanitize(msg)
    for secret in ("10.20.30.40", "gmr_admin", "db-interna", "afinia_prod", "192.168.1.9", "6543"):
        assert secret not in out, out
    assert "5432" not in out


def test_sanitize_conserva_mensajes_normales():
    assert svc.sanitize("Historia insuficiente para el walk-forward reciente.") == "Historia insuficiente para el walk-forward reciente."


def test_safe_error_generico_para_errores_de_bd():
    from sqlalchemy.exc import OperationalError

    exc = OperationalError("SELECT 1", {}, Exception('connection to server at "10.0.0.5", port 5432 failed for user "u"'))
    assert svc.safe_error(exc) == svc.DB_ERROR_MESSAGE
    assert svc.safe_error(ValueError("boom en host=10.0.0.5")) == "boom en host=<oculto>"


def test_error_de_bd_en_el_job_no_filtra_host_ni_usuario(registry, tenant_id, monkeypatch):
    from sqlalchemy.exc import OperationalError

    def boom(db):
        raise OperationalError("SELECT 1", {}, Exception('connection to server at "10.0.0.5", port 5432 failed: user "gmr_admin"'))

    monkeypatch.setattr(svc, "load_dataset", boom)
    job = svc.start_job(tenant_id, None)
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "error")
    blob = json.dumps(svc.get_job(tenant_id, job["job_id"])) + registry.jobs_path.read_text()
    assert "10.0.0.5" not in blob and "gmr_admin" not in blob and svc.DB_ERROR_MESSAGE in blob


# ------------------------------------------------------------------------------------------- M3 carrera en get_job
def test_get_job_no_pisa_un_job_que_termino_durante_la_lectura(registry, tenant_id, monkeypatch):
    svc._save_job(registry, {"job_id": "j1", "estado": "corriendo", "progreso": 50, "inicio": R.now_iso(), "resultados": []})
    real_read = svc._read_jobs
    calls = {"n": 0}

    def racy_read(reg):
        out = real_read(reg)
        calls["n"] += 1
        if calls["n"] == 1:  # tras la primera lectura el hilo termina y guarda el estado final
            svc._save_job(reg, {"job_id": "j1", "estado": "completado", "progreso": 100, "inicio": R.now_iso(),
                                "fin": R.now_iso(), "resultados": [{"id": 1}], "mejor_modelo": 3})
        return out

    monkeypatch.setattr(svc, "_read_jobs", racy_read)
    j = svc.get_job(tenant_id, "j1")
    assert j["estado"] == "completado" and j["resultados"] == [{"id": 1}]
    monkeypatch.setattr(svc, "_read_jobs", real_read)
    assert svc.get_job(tenant_id, "j1")["estado"] == "completado"


# ------------------------------------------------------------------------------------------- A2/A3 ranking honesto
def test_ranking_usa_base_comun_y_no_el_champion_congelado(registry, ds, stub_models, monkeypatch):
    """El champion congelado "se ve" casi perfecto (dentro de muestra) pero el ranking usa el re-ajuste por origen:
    el id 3 (error honesto 1 %) debe ganar aunque su champion congelado tenga 0.1 %; y el ranking no cambia al promover."""
    honest = {1: 1.03, 2: 1.06, 3: 1.01}
    frozen = {1: 1.001, 2: 1.001, 3: 1.001}  # champion "como se sirve": optimista
    monkeypatch.setattr(svc, "champion_predictor", lambda mid, art, serie: _truth_predictor(ds, frozen.get(mid, 1.05)))
    monkeypatch.setattr(svc, "challenger_predictor", lambda mid, art: _truth_predictor(ds, honest[mid]))
    out = svc.execute(registry, ds, [1, 2, 3, 4])
    assert out["mejor_modelo"] == 3
    mets = {mid: registry.read()["models"][str(mid)]["metricas"] for mid in (1, 2, 3)}
    assert all(m["base"] == svc.RANKING_BASE for m in mets.values())
    assert abs(mets[1]["mape"] - 3.0) < 0.5 and abs(mets[3]["mape"] - 1.0) < 0.5  # honestos, no 0.1 %
    st = svc.build_status(registry.tenant_id)
    assert st["mejor_modelo"] == out["mejor_modelo"] and st["base_ranking"] == "reciente"
    # promover (champion congelado peor que challenger) no cambia el MAPE usado para rankear
    stub_models_before = {mid: mets[mid]["mape"] for mid in mets}
    monkeypatch.setattr(svc, "champion_predictor", lambda mid, art, serie: _truth_predictor(ds, 1.2))
    svc.execute(registry, ds, [1, 2, 3, 4])
    after = {mid: registry.read()["models"][str(mid)]["metricas"]["mape"] for mid in (1, 2, 3)}
    assert after == stub_models_before


def test_job_mejor_modelo_coincide_con_status(registry, tenant_id, ds, monkeypatch):
    errs = {1: 1.04, 2: 1.02, 3: 1.06, 4: 1.08}
    monkeypatch.setattr(svc, "load_dataset", lambda db: ds)
    monkeypatch.setattr(svc, "load_champion", lambda mid, tid: object())
    monkeypatch.setattr(svc, "champion_predictor", lambda mid, art, serie: _truth_predictor(ds, errs[mid]))
    monkeypatch.setattr(svc, "challenger_predictor", lambda mid, art: _truth_predictor(ds, errs[mid]))
    monkeypatch.setattr(svc, "fit_final", lambda mid, art, serie: ((lambda d: write_stub(d, "x")), "2020-01"))
    monkeypatch.setattr(svc, "EVAL_ORIGINS", 6)
    job = svc.start_job(tenant_id, None, modelos=[1])  # corrida parcial: el resto se evalúa para el ranking
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "completado")
    done = svc.get_job(tenant_id, job["job_id"])
    st = svc.build_status(tenant_id)
    assert done["mejor_modelo"] == 2 and st["mejor_modelo"] == 2
    assert st["base_ranking"] == "reciente"
    assert {m["id"] for m in st["modelos"] if m["es_mejor"]} == {2}


def test_status_sin_corrida_usa_base_historica(registry, tenant_id):
    st = svc.build_status(tenant_id)
    assert st["base_ranking"] == "historico"


# ------------------------------------------------------------------------------------------- M6 cooldown
def _mape_alto_setup(registry, ds, monkeypatch, *, ultima=None, cooldown=7):
    registry.set_config(umbral_mape=5.0, modelos=[1], cooldown_dias=cooldown)
    with registry.lock:
        reg = registry.read()
        reg["datos_hasta"] = f"{ds.ultimo_mes:%Y-%m}"
        if ultima:
            reg["ultima_corrida"] = ultima
        registry.write(reg)
    monkeypatch.setattr(svc, "load_dataset", lambda db: ds)
    monkeypatch.setattr(svc, "load_champion", lambda mid, tid: object())
    monkeypatch.setattr(svc, "trained_until", lambda mid, art: "2000-01")
    monkeypatch.setattr(svc, "recent_error", lambda mid, art, d, m: {"mape": 9.0, "sesgo": 0.0, "n": 6})


def _ago(days):
    from datetime import datetime, timedelta, timezone
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_cooldown_suprime_mape_alto_tras_corrida_sin_mejora(registry, tenant_id, ds, monkeypatch):
    _mape_alto_setup(registry, ds, monkeypatch, ultima={"fecha": _ago(2), "sin_mejora": True})
    chk = svc.check(None, tenant_id)
    assert chk["should_retrain"] is False
    assert [r["codigo"] for r in chk["razones"]] == ["cooldown"]
    assert chk["cooldown"]["activo"] is True and chk["cooldown"]["dias"] == 7


def test_cooldown_vencido_o_desactivado_o_con_promocion_no_suprime(registry, tenant_id, ds, monkeypatch):
    _mape_alto_setup(registry, ds, monkeypatch, ultima={"fecha": _ago(8), "sin_mejora": True})
    assert svc.check(None, tenant_id)["should_retrain"] is True  # venció
    _mape_alto_setup(registry, ds, monkeypatch, ultima={"fecha": _ago(1), "sin_mejora": False})
    assert svc.check(None, tenant_id)["should_retrain"] is True  # hubo promoción/error
    _mape_alto_setup(registry, ds, monkeypatch, ultima={"fecha": _ago(1), "sin_mejora": True}, cooldown=0)
    chk = svc.check(None, tenant_id)
    assert chk["should_retrain"] is True and chk["cooldown"]["activo"] is False  # cooldown_dias = 0


def test_cooldown_no_suprime_un_mes_nuevo(registry, tenant_id, ds, monkeypatch):
    _mape_alto_setup(registry, ds, monkeypatch, ultima={"fecha": _ago(1), "sin_mejora": True})
    with registry.lock:
        reg = registry.read()
        reg["datos_hasta"] = "2000-01"
        registry.write(reg)
    chk = svc.check(None, tenant_id)
    assert chk["should_retrain"] is True
    assert {r["codigo"] for r in chk["razones"]} == {"nuevo_mes_txf", "cooldown"}


def test_execute_registra_ultima_corrida_sin_mejora(registry, ds, stub_models):
    stub_models.update(champ=1.01, chall=1.08)  # challenger peor: descartado
    svc.execute(registry, ds, [1])
    assert registry.read()["ultima_corrida"]["sin_mejora"] is True
    stub_models.update(champ=1.10, chall=1.02)  # challenger mejor: promovido
    svc.execute(registry, ds, [1])
    assert registry.read()["ultima_corrida"]["sin_mejora"] is False


def test_force_salta_el_cooldown(registry, tenant_id, ds, monkeypatch):
    _mape_alto_setup(registry, ds, monkeypatch, ultima={"fecha": _ago(1), "sin_mejora": True})
    ran = []
    monkeypatch.setattr(svc, "execute", lambda reg, d, m, progress=None: ran.append(m) or {"resultados": [], "mejor_modelo": None})
    job = svc.start_job(tenant_id, None, modelos=[1], trigger="auto", force=True)
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "completado")
    assert ran == [[1]]
    job = svc.start_job(tenant_id, None, modelos=[1], trigger="auto")  # sin force: el check interno respeta el cooldown
    assert _wait(lambda: svc.get_job(tenant_id, job["job_id"])["estado"] == "completado")
    assert ran == [[1]]
