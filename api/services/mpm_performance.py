"""Rendimiento histórico del MPM: reconstruye el pronóstico de meses pasados y lo compara con la demanda real.

No son los pronósticos que se guardaron en su día: para cada mes con demanda real completa se llama a
``MPMService._predict_with_legacy_engine`` (el mismo código de ``/predict``) con corte en ``cut_day`` y se mide contra lo
que pasó. Es una reconstrucción con el modelo vigente (``tipo_validacion``), optimista por construcción (``avisos``).

Métricas (misma definición que ``training.mpm_climate.backtest.score``; se copia la lógica mínima para no importar
``training`` de este lado de la API):

* ``error_total_pct``: |total pronosticado del mes - total real| / total real, en %.
* ``sesgo_pct``: lo mismo con signo (positivo = el modelo sobreestimó el mes).
* ``mape_diario``: error porcentual absoluto medio de los días con demanda real > 0 posteriores al corte.

Cifra principal del resumen: la MEDIANA del error total (``error_total_mediano``); la media se deja aparte porque un
mes con cambio de mercado (división de demanda) la distorsiona. Los meses afectados por la división de mercado se
marcan (``afectado_por_division_mercado``) y se reportan también las medias sin ellos.

Costo: cada método de cada mes es una predicción completa (~0,7 s), así que 6 meses en frío son ~18 s. Por eso hay caché
(éxitos 6 h, fallos 10 min), una sola ejecución por clave aunque lleguen peticiones simultáneas (single-flight),
``months`` <= 12 y un presupuesto de tiempo: pasado el presupuesto se devuelven los meses ya calculados y
``meses_pendientes`` (una segunda llamada completa el resto desde la caché).
"""
from __future__ import annotations

import calendar
import logging
import os
import threading
import time
from concurrent.futures import Future, TimeoutError as FutureTimeout
from datetime import date

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.config.schemas import MPMPredictSchema
from api.other_models.demand import Demand
from api.services.mpm import MPMService
from api.services.mpm_legacy import weather_norm
from api.services.model_registry import tenant_id_from_bind

logger = logging.getLogger(__name__)

METHODS = (1, 2, 3, 4)
# Escenario soleado para 2 y 3 (type=1); 1 y 4 con type=0, como los muestra Sphere.
SCENARIO_BY_METHOD = {1: 0, 2: 1, 3: 1, 4: 0}
SCENARIO_NAME = "soleado"
DEFAULT_MONTHS = 6
MAX_MONTHS = 12
MAX_CUT_DAY = 28
#: Tras este tiempo no se empieza otro mes: se devuelve lo calculado y ``meses_pendientes``.
DEFAULT_BUDGET_SECONDS = float(os.getenv("MPM_PERFORMANCE_BUDGET_SECONDS", "40"))
#: Sin la división de mercado configurada, un mes con |sesgo| mayor que esto en todos los métodos se marca como atípico.
OUTLIER_BIAS_PCT = 20.0
TIPO_VALIDACION = "reconstruccion_con_modelo_actual"
NOTE = (
    "reconstrucción con el modelo actual, no los pronósticos guardados en su día; usa la temperatura real "
    "registrada del mes (un pronóstico en vivo no la conoce) y coeficientes ajustados con esos mismos años, "
    "así que es optimista. Cambios de mercado (p. ej. división de demanda) inflan el error del mes afectado. "
    "Totales en las mismas unidades que total_predictions de /v1/mpm/predict/."
)
AVISOS = [
    {"codigo": "temperatura_real_conocida",
     "texto": "Usa la temperatura real registrada del mes; un pronóstico en vivo no la conoce."},
    {"codigo": "coeficientes_mismos_anios",
     "texto": "Los coeficientes del modelo están ajustados con los mismos años que se evalúan."},
    {"codigo": "no_son_pronosticos_entregados",
     "texto": "Son reconstrucciones con el modelo actual, no los pronósticos que se entregaron en su día."},
    {"codigo": "nowcast_operativo_apagado",
     "texto": "El pronóstico en vivo usa demanda operativa adelantada (métodos 2 y 3); en este backtest queda apagada "
              "porque ya existe demanda comercial posterior al corte."},
    {"codigo": "mape_diario_demanda_positiva",
     "texto": "El MAPE diario se calcula solo sobre los días con demanda real mayor que 0."},
]

CACHE_TTL_SECONDS = float(os.getenv("MPM_PERFORMANCE_CACHE_TTL", "21600"))
FAILURE_TTL_SECONDS = 600.0
_CACHE_MAX_ENTRIES = 4096
_MISS = object()
_cache: dict[tuple, tuple[float, tuple]] = {}  # clave -> (instante, (métricas | None, motivo | None))
_cache_lock = threading.Lock()
_inflight: dict[tuple, Future] = {}


class _BudgetExceeded(Exception):
    """El presupuesto de tiempo se agotó mientras se esperaba un cálculo de otra petición."""


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
        _inflight.clear()


def _cache_get(key: tuple):
    with _cache_lock:
        hit = _cache.get(key)
        if hit is None:
            return _MISS
        stamp, value = hit
        ttl = CACHE_TTL_SECONDS if value[0] is not None else FAILURE_TTL_SECONDS  # los fallos caducan antes
        if time.monotonic() - stamp > ttl:
            del _cache[key]
            return _MISS
        return value


def _cache_put(key: tuple, value: tuple) -> None:
    with _cache_lock:
        while len(_cache) >= _CACHE_MAX_ENTRIES:  # FIFO: el diccionario conserva el orden de inserción
            del _cache[next(iter(_cache))]
        _cache[key] = (time.monotonic(), value)


def _artifact_fingerprint() -> tuple:
    """mtime y tamaño del artefacto climático: si se recalibra, la caché anterior deja de servir."""
    try:
        stat = weather_norm.ARTIFACT_PATH.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return (None, None)


def score(forecast_daily: list[float], real_daily: list[float], observed_total: float) -> dict | None:
    """Métricas de un mes: ``observed_total`` es la demanda real hasta el corte (ya conocida al pronosticar).

    ``None`` si el mes no se puede medir (total real <= 0, sin días con demanda > 0 o valores no finitos).
    """
    real = np.asarray(real_daily, dtype=float)
    forecast = np.asarray(forecast_daily, dtype=float)
    total_real = observed_total + float(real.sum())
    valid = real > 0
    if total_real <= 0 or not valid.any():
        return None
    signed = 100 * (observed_total + float(forecast.sum()) - total_real) / total_real
    mape = 100 * float(np.mean(np.abs(forecast[valid] / real[valid] - 1)))
    if not (np.isfinite(signed) and np.isfinite(mape)):
        return None
    return {
        "error_total_pct": abs(float(signed)),
        "sesgo_pct": float(signed),
        "mape_diario": mape,
    }


def _month_list(last_year: int, last_month: int, count: int) -> list[tuple[int, int]]:
    """``count`` meses naturales que terminan en el indicado, del más antiguo al más reciente."""
    index = last_year * 12 + last_month - 1
    return [(value // 12, value % 12 + 1) for value in range(index - count + 1, index + 1)]


class MPMPerformanceService:
    def __init__(self):  # sin parámetros: FastAPI lo instancia con Depends() y los leería como query params
        self.service = MPMService()

    def _last_complete_month(self, db: Session) -> tuple[int, int] | None:
        last = db.query(func.max(Demand.fecha)).scalar()
        if last is None:
            return None
        last_day = last.date() if hasattr(last, "date") else last
        if last_day.day == calendar.monthrange(last_day.year, last_day.month)[1]:
            return last_day.year, last_day.month
        return _month_list(last_day.year, last_day.month, 2)[0]  # el mes en curso está incompleto

    def _real_month(self, db: Session, year: int, month: int) -> list[float] | None:
        """Demanda diaria del mes o ``None`` si no está completa."""
        try:
            demands, dates = self.service._get_demand_rows(year, month, 0, db)
        except Exception as exc:
            logger.info("MPM rendimiento: sin demanda real de %04d-%02d (%s)", year, month, exc)
            return None
        days = calendar.monthrange(year, month)[1]
        expected = [date(year, month, day).isoformat() for day in range(1, days + 1)]
        if list(dates) != expected:
            return None
        return [float(value) for value in demands]

    @staticmethod
    def _division(db: Session):
        """División de mercado de la empresa si hay una vigente (porcentaje < 100), si no ``None``."""
        try:
            from api.services.demand_config_service import DemandConfigService
            from api.services.forecast_history import division_from_config

            division = division_from_config(DemandConfigService().get_config(db))
        except Exception as exc:
            logger.info("MPM rendimiento: no se pudo leer la división de mercado (%s)", exc)
            return None
        return division if 0 < division.porcentaje < 100 else None

    def _compute(self, db: Session, year: int, month: int, cut_day: int, method: int, real: list[float]) -> tuple:
        """Predicción + métricas de un método: ``(métricas | None, motivo de omisión | None)``."""
        search = MPMPredictSchema(
            last_date=date(year, month, cut_day).isoformat(), previous_days=0,
            id=method, type=SCENARIO_BY_METHOD[method],
        )
        try:
            result = self.service._predict_with_legacy_engine(search, db)
        except Exception as exc:
            logger.warning("MPM rendimiento: método %s de %04d-%02d falló (%s)", method, year, month, exc)
            try:
                db.rollback()
            except Exception:
                pass
            return None, f"falló: {type(exc).__name__}: {str(exc)[:120]}"
        forecast_days = [float(value) for value in result["prediction"]]
        if len(forecast_days) != len(real) - cut_day:
            logger.warning("MPM rendimiento: método %s de %04d-%02d con %s días pronosticados (se esperaban %s)",
                           method, year, month, len(forecast_days), len(real) - cut_day)
            return None, f"{len(forecast_days)} días pronosticados (se esperaban {len(real) - cut_day})"
        metrics = score(forecast_days, real[cut_day:], sum(real[:cut_day]))
        if metrics is None:
            return None, "mes no medible (total real <= 0, sin días con demanda o valores no finitos)"
        metrics["forecast_total"] = float(result["total_predictions"])
        return metrics, None

    def _method_metrics(self, db: Session, tenant: str | None, year: int, month: int, cut_day: int, method: int,
                        real: list[float], deadline: float | None = None) -> tuple:
        """Con caché (éxitos y fallos) y una sola ejecución por clave aunque lleguen peticiones simultáneas.

        Sin ``tenant`` no se puede separar entre empresas: se calcula sin caché ni espera compartida."""
        if tenant is None:
            return self._compute(db, year, month, cut_day, method, real)
        key = (tenant, year, month, cut_day, method,
               os.getenv("MPM_CLIMATE_MODEL", "").strip().lower(),
               os.getenv("MPM_OPERATIONAL_NOWCAST", "").strip().lower(),
               _artifact_fingerprint(), round(sum(real), 2))
        cached = _cache_get(key)
        if cached is not _MISS:
            return cached
        with _cache_lock:
            pending = _inflight.get(key)
            owner = pending is None
            if owner:
                pending = _inflight[key] = Future()
        if not owner:  # otra petición ya lo calcula: esperar su resultado
            wait = None if deadline is None else max(deadline - time.monotonic(), 0.0)
            try:
                return pending.result(timeout=wait)
            except FutureTimeout:
                raise _BudgetExceeded() from None
            except Exception:  # el dueño falló de forma inesperada: se calcula aquí
                return self._compute(db, year, month, cut_day, method, real)
        try:
            outcome = _cache_get(key)  # otra petición pudo terminar entre el primer vistazo y el registro
            if outcome is _MISS:
                outcome = self._compute(db, year, month, cut_day, method, real)
                _cache_put(key, outcome)
            pending.set_result(outcome)
            return outcome
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        finally:
            with _cache_lock:
                _inflight.pop(key, None)

    def get_performance(self, db: Session, months: int = DEFAULT_MONTHS, cut_day: int = 1,
                        budget_seconds: float | None = DEFAULT_BUDGET_SECONDS) -> dict:
        if not 1 <= months <= MAX_MONTHS:
            raise ValueError(f"months debe estar entre 1 y {MAX_MONTHS}")
        if not 1 <= cut_day <= MAX_CUT_DAY:
            raise ValueError(f"cut_day debe estar entre 1 y {MAX_CUT_DAY}")

        started = time.monotonic()
        deadline = None if not budget_seconds else started + budget_seconds
        rows, omitted, skipped_months, pending = [], [], [], []
        anchor = self._last_complete_month(db)
        tenant = tenant_id_from_bind(db)
        division = self._division(db)
        if anchor is not None:
            # Primero los meses más recientes: son los que importan si se agota el presupuesto.
            for year, month in reversed(_month_list(anchor[0], anchor[1], months)):
                label = f"{year:04d}-{month:02d}"
                if deadline is not None and time.monotonic() >= deadline:
                    pending.append(label)
                    continue
                real = self._real_month(db, year, month)
                # Sin demanda completa, o sin días por pronosticar tras el corte (febrero con corte 28).
                if real is None or cut_day >= len(real):
                    skipped_months.append({"month": label, "motivo": "demanda real incompleta o sin días por pronosticar"})
                    continue
                methods, month_omitted = {}, []
                try:
                    for method in METHODS:
                        metrics, reason = self._method_metrics(db, tenant, year, month, cut_day, method, real, deadline)
                        if metrics is not None:
                            methods[str(method)] = {
                                "forecast_total": round(metrics["forecast_total"], 2),
                                "error_total_pct": round(metrics["error_total_pct"], 3),
                                "sesgo_pct": round(metrics["sesgo_pct"], 3),
                                "mape_diario": round(metrics["mape_diario"], 3),
                            }
                        else:
                            month_omitted.append({"month": label, "method": method, "motivo": reason})
                except _BudgetExceeded:
                    pending.append(label)
                    continue
                omitted.extend(month_omitted)
                if methods:
                    rows.append({"month": label, "actual_total": round(sum(real), 2), "methods": methods})
        rows.reverse()
        pending.reverse()

        for row in rows:
            row["afectado_por_division_mercado"] = self._flag(row, division)

        return {
            "cut_day": cut_day,
            "scenario": SCENARIO_NAME,
            "tipo_validacion": TIPO_VALIDACION,
            "optimista": True,
            "avisos": [dict(aviso) for aviso in AVISOS],
            "nota": NOTE,
            "cifra_principal": "error_total_mediano",
            "division_mercado": None if division is None else {
                "fecha_limite": division.fecha_limite.isoformat(), "porcentaje": float(division.porcentaje)},
            "criterio_marcas": (
                "meses posteriores a la división de mercado" if division is not None else
                f"sin división de mercado vigente: se marca el mes con |sesgo| > {OUTLIER_BIAS_PCT:.0f} % en todos los métodos"),
            "months": rows,
            "meses_omitidos": skipped_months,
            "metodos_omitidos": omitted,
            "meses_pendientes": pending,
            "parcial": bool(pending),
            "summary": self._summary(rows),
        }

    @staticmethod
    def _flag(row: dict, division) -> bool:
        if division is not None:
            year, month = int(row["month"][:4]), int(row["month"][5:])
            return bool(division.is_post(date(year, month, 1)))
        biases = [abs(m["sesgo_pct"]) for m in row["methods"].values()]
        return len(biases) >= 2 and all(value > OUTLIER_BIAS_PCT for value in biases)

    @staticmethod
    def _summary(rows: list[dict]) -> dict:
        def mean(values):
            return round(float(np.mean(values)), 3) if values else None

        def median(values):
            return round(float(np.median(values)), 3) if values else None

        summary = {}
        for method in METHODS:
            pairs = [(row["month"], row["methods"][str(method)], row["afectado_por_division_mercado"])
                     for row in rows if str(method) in row["methods"]]
            errors = [v["error_total_pct"] for _, v, _ in pairs]
            clean = [v["error_total_pct"] for _, v, flagged in pairs if not flagged]
            summary[str(method)] = {
                "meses": len(pairs),
                "error_total_mediano": median(errors),
                "error_total_medio": mean(errors),
                "error_total_medio_sin_marcados": mean(clean),
                "meses_excluidos": [label for label, _, flagged in pairs if flagged],
                "mape_medio": mean([v["mape_diario"] for _, v, _ in pairs]),
                "mape_mediano": median([v["mape_diario"] for _, v, _ in pairs]),
                "sesgo_medio": mean([v["sesgo_pct"] for _, v, _ in pairs]),
                "sesgo_mediano": median([v["sesgo_pct"] for _, v, _ in pairs]),
            }
        return summary
