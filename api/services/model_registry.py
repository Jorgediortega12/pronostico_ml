"""Registry de modelos POR TENANT (empresa) para el reentrenamiento automático.

Layout (``ML_ARTIFACTS_DIR``, por defecto ``api/models_runtime``, ignorado por git)::

    <ML_ARTIFACTS_DIR>/<tenant_id>/
        registry.json            champion por modelo, versiones, métricas, config, ranking
        jobs.json                estado de los jobs de reentrenamiento
        rf/<version>/model.joblib + metadata.json       (id 1)
        xgb/<version>/model.joblib + metadata.json      (id 2)
        sarimax/<version>/sarimax_v2.json               (id 3)

``tenant_id`` = ``sha256("host:puerto/basededatos")[:16]``: se calcula SIN usuario ni clave, de modo que no
filtra credenciales y dos usuarios de la misma base comparten registry.

Sin registry (o sin champion para el modelo) la inferencia usa los artefactos incluidos en ``api/models``
(comportamiento previo intacto). El id 4 (clima + ONI) no tiene pesos: no se versiona aquí.

Escritura atómica: cada versión se escribe en un directorio temporal y se publica con ``os.replace``; el
puntero ``champion`` de ``registry.json`` (también tmp + ``os.replace``) solo se mueve cuando la versión ya
está completa. Un corte a mitad deja a lo sumo un directorio huérfano que la poda elimina.

Concurrencia: un ``RLock`` por tenant dentro del proceso (el servicio corre en un solo proceso uvicorn).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Union

logger = logging.getLogger(__name__)

ENV_DIR = "ML_ARTIFACTS_DIR"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models_runtime"

REGISTRY_FILE = "registry.json"
JOBS_FILE = "jobs.json"

#: Modelos con pesos versionables (id -> subcarpeta). id 4 no tiene pesos.
SLUGS = {1: "rf", 2: "xgb", 3: "sarimax"}
RETRAINABLE = tuple(SLUGS)
ALL_MODELS = (1, 2, 3, 4)

DEFAULT_CONFIG = {
    "margen_promocion": 0.02,
    "umbral_mape": 7.0,
    "meses_monitoreo": 6,
    "modelos": [1, 2, 3, 4],
    "max_versiones": 5,
    "cooldown_dias": 7,
}


# --------------------------------------------------------------------------------------------------
# Tenant
# --------------------------------------------------------------------------------------------------
def tenant_id_from_url(url) -> str:
    """Identificador estable de la base: ``sha256(host:puerto/basededatos)[:16]`` (sin usuario/clave).

    Acepta una URL ``str`` o un ``sqlalchemy.engine.URL``. El host se pasa a minúsculas; el puerto por defecto es 5432.
    """
    from sqlalchemy.engine import make_url

    u = make_url(url) if isinstance(url, str) else url
    host = (u.host or "localhost").lower()
    port = u.port or 5432
    database = u.database or ""
    return hashlib.sha256(f"{host}:{port}/{database}".encode("utf-8")).hexdigest()[:16]


def tenant_id_from_bind(db_or_engine) -> Optional[str]:
    """Tenant de una sesión o engine SQLAlchemy (``None`` si no se puede determinar; nunca lanza)."""
    try:
        bind = db_or_engine.get_bind() if hasattr(db_or_engine, "get_bind") else db_or_engine
        return tenant_id_from_url(bind.url)
    except Exception:  # noqa: BLE001 - el tenant es opcional: sin él se usa el artefacto incluido
        return None


# --------------------------------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------------------------------
def artifacts_root() -> Path:
    return Path(os.getenv(ENV_DIR) or DEFAULT_DIR)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_version_id() -> str:
    """``vYYYYMMDDTHHMMSS`` (UTC) + sufijo corto si ya existiera."""
    return datetime.now(timezone.utc).strftime("v%Y%m%dT%H%M%S")


def atomic_write_json(path: Path, data) -> None:
    """Escribe JSON de forma atómica (tmp en el mismo directorio + ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


_LOCKS: dict = {}
_LOCKS_GUARD = threading.Lock()


def tenant_lock(tenant_id: str) -> threading.RLock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(tenant_id, threading.RLock())


def _empty_model() -> dict:
    return {"champion": None, "versions": [], "previous": [], "metricas": None}


def _empty_registry() -> dict:
    return {
        "schema": 1,
        "config": dict(DEFAULT_CONFIG),
        "ultimo_entreno": None,
        "mejor_modelo": None,
        "baseline": None,
        "models": {},
    }


# --------------------------------------------------------------------------------------------------
# Registry de un tenant
# --------------------------------------------------------------------------------------------------
class TenantRegistry:
    def __init__(self, tenant_id: str, root: Optional[Union[str, Path]] = None):
        if not tenant_id or not all(c.isalnum() for c in tenant_id):
            raise ValueError("tenant_id inválido")
        self.tenant_id = tenant_id
        self.root = Path(root) if root is not None else artifacts_root()
        self.dir = self.root / tenant_id
        self.lock = tenant_lock(tenant_id)

    # --- paths ---
    @property
    def registry_path(self) -> Path:
        return self.dir / REGISTRY_FILE

    @property
    def jobs_path(self) -> Path:
        return self.dir / JOBS_FILE

    def model_dir(self, model_id: int) -> Path:
        if model_id not in SLUGS:
            raise ValueError(f"el modelo {model_id} no tiene pesos versionables")
        return self.dir / SLUGS[model_id]

    def version_dir(self, model_id: int, version: str) -> Path:
        return self.model_dir(model_id) / version

    # --- lectura / escritura del registry ---
    def read(self) -> dict:
        reg = _empty_registry()
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return reg
        except (OSError, ValueError):
            logger.warning("registry.json ilegible para el tenant %s; se usan valores por defecto", self.tenant_id)
            return reg
        if not isinstance(data, dict):
            return reg
        reg.update({k: v for k, v in data.items() if k != "config"})
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(data.get("config") or {})
        reg["config"] = cfg
        reg["models"] = {str(k): v for k, v in (data.get("models") or {}).items()}
        return reg

    def write(self, reg: dict) -> None:
        atomic_write_json(self.registry_path, reg)

    def model_entry(self, reg: dict, model_id: int) -> dict:
        entry = reg["models"].setdefault(str(model_id), _empty_model())
        for k, v in _empty_model().items():
            entry.setdefault(k, v)
        return entry

    # --- consultas ---
    def champion(self, model_id: int) -> Optional[str]:
        return self.model_entry(self.read(), model_id)["champion"]

    def champion_dir(self, model_id: int) -> Optional[Path]:
        v = self.champion(model_id)
        if not v:
            return None
        d = self.version_dir(model_id, v)
        return d if d.is_dir() else None

    def get_config(self) -> dict:
        return dict(self.read()["config"])

    def set_config(self, **changes) -> dict:
        with self.lock:
            reg = self.read()
            reg["config"].update({k: v for k, v in changes.items() if v is not None})
            self.write(reg)
            return dict(reg["config"])

    # --- mutaciones ---
    def register_version(
        self,
        model_id: int,
        write_fn: Callable[[Path], None],
        *,
        metricas: Optional[dict] = None,
        entrenado_hasta: Optional[str] = None,
        version: Optional[str] = None,
        promote: bool = True,
        max_versiones: Optional[int] = None,
    ) -> str:
        """Escribe una versión nueva (``write_fn(dir_tmp)``), la publica de forma atómica y, si ``promote``, la
        deja como champion (apilando el champion anterior para el rollback). Poda a ``max_versiones``."""
        with self.lock:
            mdir = self.model_dir(model_id)
            mdir.mkdir(parents=True, exist_ok=True)
            version = version or new_version_id()
            final = mdir / version
            n = 1
            base = version
            while final.exists():  # dos reentrenos en el mismo segundo
                n += 1
                version = f"{base}-{n}"
                final = mdir / version
            tmp = mdir / f".tmp-{uuid.uuid4().hex[:8]}"
            try:
                tmp.mkdir()
                write_fn(tmp)
                os.replace(tmp, final)
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp, ignore_errors=True)
            reg = self.read()
            entry = self.model_entry(reg, model_id)
            record = {
                "version": version,
                "fecha": now_iso(),
                "entrenado_hasta": entrenado_hasta,
                "mape": (metricas or {}).get("mape"),
                "mape_h1_12": (metricas or {}).get("mape_h1_12"),
                "sesgo": (metricas or {}).get("sesgo"),
            }
            entry["versions"].insert(0, record)
            if promote:
                entry["previous"].append({"version": entry["champion"], "metricas": entry.get("metricas")})
                entry["champion"] = version
                entry["metricas"] = metricas
                reg["ultimo_entreno"] = record["fecha"]
            limit = int(max_versiones or reg["config"].get("max_versiones") or DEFAULT_CONFIG["max_versiones"])
            self._prune(model_id, reg, entry, limit)
            self.write(reg)
            return version

    def _prune(self, model_id: int, reg: dict, entry: dict, limit: int) -> None:
        keep = {v["version"] for v in entry["versions"][: max(1, limit)]}
        if entry["champion"]:
            keep.add(entry["champion"])
        removed = [v for v in entry["versions"] if v["version"] not in keep]
        entry["versions"] = [v for v in entry["versions"] if v["version"] in keep]
        for v in removed:
            shutil.rmtree(self.version_dir(model_id, v["version"]), ignore_errors=True)
        live = {v["version"] for v in entry["versions"]}
        entry["previous"] = [p for p in entry["previous"] if p["version"] is None or p["version"] in live]
        # directorios huérfanos (corte entre os.replace y la escritura del registry) y temporales viejos
        mdir = self.model_dir(model_id)
        if mdir.is_dir():
            for child in mdir.iterdir():
                if child.is_dir() and child.name not in live and not child.name.startswith(".tmp-"):
                    shutil.rmtree(child, ignore_errors=True)

    def set_metricas(self, model_id: int, metricas: Optional[dict]) -> None:
        """Métricas vigentes del champion (o del artefacto incluido si no hay champion del tenant)."""
        with self.lock:
            reg = self.read()
            entry = self.model_entry(reg, model_id)
            entry["metricas"] = metricas
            if entry["champion"]:
                for v in entry["versions"]:
                    if v["version"] == entry["champion"] and metricas:
                        v.update({k: metricas.get(k) for k in ("mape", "mape_h1_12", "sesgo")})
            self.write(reg)

    def set_summary(self, *, mejor_modelo: Optional[int], baseline: Optional[dict]) -> None:
        with self.lock:
            reg = self.read()
            reg["mejor_modelo"] = mejor_modelo
            reg["baseline"] = baseline
            self.write(reg)

    def mark_trained(self) -> None:
        with self.lock:
            reg = self.read()
            reg["ultimo_entreno"] = now_iso()
            self.write(reg)

    def rollback(self, model_id: int, version: Optional[str] = None) -> Optional[str]:
        """Vuelve a ``version`` (o al champion anterior). Devuelve la versión activa (``None`` = artefacto incluido).

        Lanza ``ValueError`` si no hay a qué volver o la versión no existe.
        """
        with self.lock:
            reg = self.read()
            entry = self.model_entry(reg, model_id)
            current = entry["champion"]
            if version in ("incluido", ""):
                version = None
                explicit = True
            else:
                explicit = version is not None
            if not explicit:
                if not entry["previous"]:
                    raise ValueError("no hay una versión anterior a la cual volver")
                prev = entry["previous"].pop()
                target, metricas = prev["version"], prev.get("metricas")
            else:
                target = version
                if target is not None:
                    rec = next((v for v in entry["versions"] if v["version"] == target), None)
                    if rec is None or not self.version_dir(model_id, target).is_dir():
                        raise ValueError(f"la versión {target} no existe")
                    metricas = {k: rec.get(k) for k in ("mape", "mape_h1_12", "sesgo")}
                else:
                    metricas = next((p.get("metricas") for p in reversed(entry["previous"]) if p["version"] is None), None)
                if target == current:
                    raise ValueError("esa versión ya es la activa")
                # quita de la pila la entrada del destino (ya no es "anterior")
                for i in range(len(entry["previous"]) - 1, -1, -1):
                    if entry["previous"][i]["version"] == target:
                        entry["previous"].pop(i)
                        break
                entry["previous"].append({"version": current, "metricas": entry.get("metricas")})
            entry["champion"] = target
            entry["metricas"] = metricas
            self.write(reg)
            return target


# --------------------------------------------------------------------------------------------------
# Resolución para la inferencia (ruta caliente: debe ser barata y no lanzar)
# --------------------------------------------------------------------------------------------------
_RESOLVE_CACHE: dict = {}


def resolve_champion_dir(tenant_id: Optional[str], model_id: int, root: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Directorio del champion del tenant para ``model_id`` o ``None`` (usar el artefacto incluido).

    Sin ``tenant_id``, sin registry, sin champion o ante cualquier error devuelve ``None``: la inferencia nunca
    se rompe por el registry. Cacheado por mtime de ``registry.json``.
    """
    if not tenant_id or model_id not in SLUGS:
        return None
    try:
        base = Path(root) if root is not None else artifacts_root()
        path = base / tenant_id / REGISTRY_FILE
        try:
            mtime = path.stat().st_mtime_ns
        except FileNotFoundError:
            return None
        key = str(path)
        cached = _RESOLVE_CACHE.get(key)
        if cached is None or cached[0] != mtime:
            data = json.loads(path.read_text(encoding="utf-8"))
            champs = {int(k): (v or {}).get("champion") for k, v in (data.get("models") or {}).items()}
            cached = (mtime, champs)
            _RESOLVE_CACHE[key] = cached
        version = cached[1].get(model_id)
        if not version:
            return None
        d = base / tenant_id / SLUGS[model_id] / version
        return d if d.is_dir() else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("registry: no se pudo resolver el champion (%s); se usa el artefacto incluido", type(exc).__name__)
        return None
