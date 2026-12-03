"""Registry por tenant: tenant_id sin credenciales, versiones, champion, rollback, poda, atomicidad, fallback."""
from __future__ import annotations

import json
import os

import pytest

from api.services import forecast_rfxgb as F
from api.services import forecast_sarimax as S
from api.services import model_registry as R

from .conftest import FAST_RF, synthetic_series, write_stub


# ------------------------------------------------------------------------------------------- tenant_id
def test_tenant_id_no_depende_de_credenciales():
    a = R.tenant_id_from_url("postgresql+psycopg2://alice:secreto1@DB.Example.com:5432/empresa")
    b = R.tenant_id_from_url("postgresql://bob:otra_clave@db.example.com/empresa")
    assert a == b
    assert len(a) == 16 and all(c in "0123456789abcdef" for c in a)
    assert "secreto" not in a and "alice" not in a


def test_tenant_id_distingue_base_host_y_puerto():
    base = R.tenant_id_from_url("postgresql://u:p@h:5432/db1")
    assert base != R.tenant_id_from_url("postgresql://u:p@h:5432/db2")
    assert base != R.tenant_id_from_url("postgresql://u:p@h2:5432/db1")
    assert base != R.tenant_id_from_url("postgresql://u:p@h:5433/db1")


def test_tenant_id_desde_engine_y_sesion():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    eng = create_engine("postgresql+psycopg2://u:p@h:5432/db1")
    expected = R.tenant_id_from_url("postgresql://x:y@h:5432/db1")
    assert R.tenant_id_from_bind(eng) == expected
    assert R.tenant_id_from_bind(Session(bind=eng)) == expected
    assert R.tenant_id_from_bind(object()) is None


def test_tenant_id_invalido_se_rechaza(artifacts_dir):
    with pytest.raises(ValueError):
        R.TenantRegistry("../etc")


# ------------------------------------------------------------------------------------------- versiones
def test_registro_vacio_sin_efectos_en_disco(registry, artifacts_dir):
    assert registry.champion(1) is None
    assert registry.champion_dir(1) is None
    assert registry.get_config()["max_versiones"] == 5
    assert not artifacts_dir.exists()  # leer no crea carpetas


def test_register_promueve_y_resuelve_champion(registry, tenant_id):
    v = registry.register_version(1, write_stub, metricas={"mape": 5.0, "mape_h1_12": 5.0, "sesgo": 0.2},
                                  entrenado_hasta="2026-08")
    assert registry.champion(1) == v
    assert R.resolve_champion_dir(tenant_id, 1) == registry.version_dir(1, v)
    assert R.resolve_champion_dir(tenant_id, 2) is None  # otro modelo sin champion
    assert R.resolve_champion_dir("0" * 16, 1) is None  # otro tenant
    assert R.resolve_champion_dir(None, 1) is None
    assert R.resolve_champion_dir(tenant_id, 4) is None  # id 4 sin pesos


def test_rollback_a_version_previa_y_a_incluido(registry):
    v1 = registry.register_version(1, write_stub, metricas={"mape": 6.0})
    v2 = registry.register_version(1, write_stub, metricas={"mape": 5.0})
    assert registry.champion(1) == v2
    assert registry.rollback(1) == v1
    assert registry.champion(1) == v1
    assert registry.rollback(1) is None  # antes de v1 estaba el artefacto incluido
    assert registry.champion(1) is None and registry.champion_dir(1) is None
    with pytest.raises(ValueError):
        registry.rollback(1)  # nada más a lo cual volver


def test_rollback_a_version_explicita(registry):
    v1 = registry.register_version(1, write_stub, metricas={"mape": 6.0})
    v2 = registry.register_version(1, write_stub, metricas={"mape": 5.0})
    v3 = registry.register_version(1, write_stub, metricas={"mape": 4.0})
    assert registry.rollback(1, v1) == v1
    assert registry.model_entry(registry.read(), 1)["metricas"]["mape"] == 6.0
    with pytest.raises(ValueError):
        registry.rollback(1, v1)  # ya activa
    with pytest.raises(ValueError):
        registry.rollback(1, "v19990101T000000")  # no existe
    assert registry.rollback(1, v3) == v3


def test_poda_conserva_las_ultimas_n_y_el_champion(registry):
    versions = [registry.register_version(1, write_stub, metricas={"mape": 9 - i}, max_versiones=3) for i in range(6)]
    entry = registry.model_entry(registry.read(), 1)
    assert [v["version"] for v in entry["versions"]] == versions[::-1][:3]
    dirs = sorted(p.name for p in registry.model_dir(1).iterdir())
    assert dirs == sorted(versions[-3:])


def test_poda_no_borra_el_champion_aunque_sea_vieja(registry):
    v1 = registry.register_version(1, write_stub, max_versiones=2)
    for _ in range(3):
        registry.register_version(1, write_stub, promote=False, max_versiones=2)
    assert registry.champion(1) == v1
    assert registry.version_dir(1, v1).is_dir()


def test_version_sin_promover_no_mueve_el_champion(registry):
    v1 = registry.register_version(1, write_stub)
    registry.register_version(1, write_stub, promote=False)
    assert registry.champion(1) == v1


def test_ids_de_version_unicos_en_el_mismo_segundo(registry):
    a = registry.register_version(1, write_stub, version="v20260101T000000")
    b = registry.register_version(1, write_stub, version="v20260101T000000")
    assert a != b and registry.version_dir(1, a).is_dir() and registry.version_dir(1, b).is_dir()


# ------------------------------------------------------------------------------------------- atomicidad
def test_fallo_al_escribir_no_deja_version_ni_cambia_champion(registry):
    v1 = registry.register_version(1, write_stub, metricas={"mape": 5.0})

    def boom(d):
        (d / "model.joblib").write_text("parcial")
        raise RuntimeError("disco lleno")

    with pytest.raises(RuntimeError):
        registry.register_version(1, boom)
    assert registry.champion(1) == v1
    assert [p.name for p in registry.model_dir(1).iterdir()] == [v1]  # sin .tmp ni versión a medias
    assert len(registry.read()["models"]["1"]["versions"]) == 1


def test_registry_json_se_escribe_atomicamente(registry, monkeypatch):
    registry.register_version(1, write_stub, metricas={"mape": 5.0})
    before = registry.registry_path.read_text()
    real_replace = os.replace

    def failing_replace(src, dst):
        if str(dst).endswith("registry.json"):
            raise OSError("corte")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", failing_replace)
    with pytest.raises(OSError):
        registry.set_config(umbral_mape=9.0)
    monkeypatch.undo()
    assert registry.registry_path.read_text() == before  # el archivo previo queda íntegro
    json.loads(before)
    assert not [p for p in registry.dir.iterdir() if p.name.endswith(".tmp")]


def test_registry_corrupto_cae_a_defaults(registry):
    registry.dir.mkdir(parents=True)
    registry.registry_path.write_text("{no es json")
    assert registry.champion(1) is None
    assert R.resolve_champion_dir(registry.tenant_id, 1) is None


def test_huerfanos_se_limpian_en_la_poda(registry):
    registry.register_version(1, write_stub)
    orphan = registry.model_dir(1) / "v20200101T000000"
    orphan.mkdir()
    registry.register_version(1, write_stub)
    assert not orphan.exists()


# ------------------------------------------------------------------------------------------- fallback
def test_sin_registry_rfxgb_usa_el_artefacto_incluido(artifacts_dir, tenant_id):
    base = F.load_artifact(1)
    assert F.load_artifact(1, tenant_id=tenant_id) is base  # misma carga cacheada
    assert F.artifact_fingerprint(1, tenant_id=tenant_id) == F.artifact_fingerprint(1)


def test_sin_registry_sarimax_usa_el_artefacto_incluido(artifacts_dir, tenant_id):
    a, b = S.load_artifact(), S.load_artifact(tenant_id=tenant_id)
    assert a.components == b.components and a.train_end == b.train_end


def test_champion_del_tenant_reemplaza_al_incluido_solo_para_ese_tenant(registry, tenant_id):
    import joblib

    s = synthetic_series()
    art = F.fit_model(s, 1, dict(offset="naive_drift", params=FAST_RF, h_train=24))
    art["train_last_month"] = "2099-01"  # marca reconocible

    registry.register_version(1, lambda d: joblib.dump(art, d / F.ARTIFACT_FILE), entrenado_hasta="2099-01")
    assert F.load_artifact(1, tenant_id=tenant_id)["train_last_month"] == "2099-01"
    assert F.load_artifact(1)["train_last_month"] != "2099-01"
    other = R.tenant_id_from_url("postgresql://u:p@otro:5432/empresa_b")
    assert F.load_artifact(1, tenant_id=other)["train_last_month"] != "2099-01"
    registry.rollback(1)
    assert F.load_artifact(1, tenant_id=tenant_id)["train_last_month"] != "2099-01"


def test_champion_con_directorio_roto_cae_al_incluido(registry, tenant_id):
    v = registry.register_version(1, write_stub)  # sin model.joblib valido
    (registry.version_dir(1, v) / "model.joblib").unlink()
    assert F.load_artifact(1, tenant_id=tenant_id) is F.load_artifact(1)


def test_predict_v2_full_scale_sin_tenant_no_cambia_firma(artifacts_dir):
    import inspect

    from api.services import forecast

    sig = inspect.signature(forecast.predict_v2_full_scale)
    assert sig.parameters["tenant_id"].default is None
