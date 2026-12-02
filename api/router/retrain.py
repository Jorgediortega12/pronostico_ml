"""Endpoints de reentrenamiento (``/v1/retrain``). Contrato: docs/work/12_reentrenamiento/PLAN.md.

La base de la empresa llega por petición (``database_url`` en el cuerpo/query o ``X-Database-Url``), igual que el resto
de la API (ver ``api/config/database.py::get_db``). Los errores nunca incluyen ``database_url``.
"""
from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..config.database import get_db
from ..services import retrain_service as svc
from ..services.auth_service import get_current_user
from ..services.model_registry import TenantRegistry, tenant_id_from_bind

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Reentrenamiento"])


class _Base(BaseModel):
    database_url: Optional[str] = Field(default=None, repr=False)


class RunBody(_Base):
    modelos: Optional[List[int]] = None
    trigger: str = Field(default="manual", pattern="^(manual|auto)$")
    usuario: Optional[str] = Field(default=None, max_length=120)
    force: bool = False


class CheckBody(_Base):
    pass


class RollbackBody(_Base):
    modelo: int
    version: Optional[str] = Field(default=None, max_length=64)


class ConfigBody(_Base):
    margen_promocion: Optional[float] = Field(default=None, ge=0, le=0.5)
    umbral_mape: Optional[float] = Field(default=None, gt=0, le=100)
    meses_monitoreo: Optional[int] = Field(default=None, ge=1, le=24)
    modelos: Optional[List[int]] = None
    max_versiones: Optional[int] = Field(default=None, ge=2, le=20)
    cooldown_dias: Optional[int] = Field(default=None, ge=0, le=60)


def _tenant(db: Session) -> str:
    tid = tenant_id_from_bind(db)
    if not tid:
        raise HTTPException(status_code=400, detail="No se pudo determinar la base de datos de la empresa.")
    return tid


def _fail(exc: Exception, action: str):
    """Traduce errores a HTTP sin filtrar la URL de la base."""
    if isinstance(exc, HTTPException):
        raise exc
    if isinstance(exc, svc.RetrainError):
        raise HTTPException(status_code=exc.status_code, detail=svc.safe_error(exc))
    logger.exception("retrain %s falló", action)
    raise HTTPException(status_code=500, detail=svc.safe_error(exc, f"Error en {action}: {type(exc).__name__}"))


@router.get("/status")
def status(db: Session = Depends(get_db), current_user: str = Depends(get_current_user)):
    try:
        return svc.build_status(_tenant(db))
    except Exception as exc:  # noqa: BLE001
        _fail(exc, "status")


@router.post("/check")
def check(body: CheckBody, db: Session = Depends(get_db), current_user: str = Depends(get_current_user)):
    try:
        return svc.check(db, _tenant(db))
    except Exception as exc:  # noqa: BLE001
        _fail(exc, "check")


@router.post("/run", status_code=202)
def run(body: RunBody, db: Session = Depends(get_db), current_user: str = Depends(get_current_user)):
    try:
        modelos = body.modelos
        if modelos is not None and any(m not in (1, 2, 3, 4) for m in modelos):
            raise HTTPException(status_code=422, detail="modelos debe contener solo 1, 2, 3 o 4.")
        job = svc.start_job(_tenant(db), db.get_bind(), modelos=modelos, trigger=body.trigger,
                            usuario=body.usuario, force=body.force)
        return {"job_id": job["job_id"], "estado": job["estado"]}
    except svc.ActiveJobError as exc:
        raise HTTPException(status_code=409, detail=svc.sanitize(exc))
    except Exception as exc:  # noqa: BLE001
        _fail(exc, "run")


@router.get("/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db), current_user: str = Depends(get_current_user)):
    try:
        job = svc.get_job(_tenant(db), job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job no encontrado.")
        return {k: job.get(k) for k in ("job_id", "estado", "progreso", "paso", "trigger", "inicio", "fin", "error",
                                       "resultados", "mejor_modelo")}
    except Exception as exc:  # noqa: BLE001
        _fail(exc, "jobs")


@router.post("/rollback")
def rollback(body: RollbackBody, db: Session = Depends(get_db), current_user: str = Depends(get_current_user)):
    try:
        return svc.rollback(_tenant(db), body.modelo, body.version)
    except Exception as exc:  # noqa: BLE001
        _fail(exc, "rollback")


@router.get("/config")
def get_config(db: Session = Depends(get_db), current_user: str = Depends(get_current_user)):
    try:
        return TenantRegistry(_tenant(db)).get_config()
    except Exception as exc:  # noqa: BLE001
        _fail(exc, "config")


@router.put("/config")
def put_config(body: ConfigBody, db: Session = Depends(get_db), current_user: str = Depends(get_current_user)):
    try:
        if body.modelos is not None:
            if not body.modelos or any(m not in (1, 2, 3, 4) for m in body.modelos):
                raise HTTPException(status_code=422, detail="modelos debe tener al menos un id entre 1 y 4.")
            body.modelos = sorted(set(body.modelos))
        changes = body.model_dump(exclude={"database_url"}, exclude_none=True)
        return TenantRegistry(_tenant(db)).set_config(**changes)
    except Exception as exc:  # noqa: BLE001
        _fail(exc, "config")
