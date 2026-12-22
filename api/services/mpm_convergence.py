"""Convergencia del pronóstico MPM: cómo cambia el error al acercarse al día real, frente a un promedio móvil.

Para cada mes con demanda real completa y cada día de corte ``c`` (1, 3, ..., 27) se reconstruye el pronóstico con
``MPMService._predict_with_legacy_engine`` (igual que ``mpm_performance._compute``, escenario soleado para los métodos 2
y 3). Una sola predicción (mes, corte, método) entrega el pronóstico de TODOS los días siguientes, así que de ella salen:

* el error a ``h`` = 1..5 días de anticipación (día objetivo ``c + h``), y
* el total del mes estimado en ese corte (observado hasta ``c`` + suma del pronóstico) para ver cómo evoluciona el cierre.

Referencia ``ma`` (promedio móvil): para el día objetivo ``d`` y el corte ``c``, media de los 4 últimos mismos días de la
semana con fecha <= ``c``. Para el cierre: observado(<= c) + suma de ``ma(d)`` de los días restantes. No usa modelo ni clima.

Se reutiliza de ``mpm_performance`` la lógica de meses, demanda real, división de mercado, marcas, avisos, huella del
artefacto, caché (éxitos 6 h / fallos 10 min) y presupuesto de tiempo. El vector diario pronosticado se cachea con clave
propia (primer elemento ``"convergencia"``), sin tocar las entradas de rendimiento.
"""
from __future__ import annotations

import logging
import math
import os
import time
from concurrent.futures import Future, TimeoutError as FutureTimeout
from datetime import date, timedelta

import numpy as np
from sqlalchemy.orm import Session

from api.config.schemas import MPMPredictSchema
from api.services import mpm_performance as perf
from api.services.mpm_performance import (
    AVISOS, DEFAULT_BUDGET_SECONDS, METHODS, SCENARIO_BY_METHOD, SCENARIO_NAME, TIPO_VALIDACION,
    MPMPerformanceService, _BudgetExceeded, _artifact_fingerprint, _cache_get, _cache_lock, _cache_put,
    _inflight, _MISS, _month_list,
)
from api.services.model_registry import tenant_id_from_bind

logger = logging.getLogger(__name__)

CUT_DAYS = tuple(range(1, 28, 2))  # 1, 3, ..., 27
HORIZONS = (1, 2, 3, 4, 5)
MA_WEEKS = 4
MA_KEY = "ma"
DEFAULT_MONTHS = 3
MAX_MONTHS = 6
HISTORY_DAYS = 31  # el mes anterior completo (se necesita hasta 28 días antes del día 1)

MA_AVISO = {"codigo": "promedio_movil_sin_modelo",
            "texto": "El promedio móvil (mismo día de la semana, últimos 4) no usa modelo ni clima: no tiene la ventaja "
                     "de conocer la temperatura real, así que la comparación favorece a los modelos."}
NOTE = (
    "Convergencia del pronóstico reconstruida con el modelo actual, no los pronósticos guardados en su día. Error por "
    "días de anticipación (h = 1..5 desde el corte) y evolución del total estimado del mes al avanzar el corte, frente "
    "a un promedio móvil del mismo día de la semana (últimos 4). Usa la temperatura real del mes y coeficientes "
    "ajustados con los mismos años, así que es optimista para los modelos. Cambios de mercado (p. ej. división de "
    "demanda) inflan el error del mes afectado."
)


def moving_average(history: dict[date, float], target: date, cut: date, weeks: int = MA_WEEKS) -> float | None:
    """Media de los ``weeks`` últimos mismos días de la semana que ``target`` con fecha <= ``cut``.

    ``None`` si falta alguno de esos días en ``history`` (no se rellena ni se usa una media parcial).
    """
    day = target - timedelta(days=7)
    while day > cut:
        day -= timedelta(days=7)
    values = []
    for _ in range(weeks):
        value = history.get(day)
        if value is None or not math.isfinite(value):
            return None
        values.append(value)
        day -= timedelta(days=7)
    return float(np.mean(values))


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _mean(values: list[float]):
    return _r(np.mean(values)) if values else None


def _median(values: list[float]):
    return _r(np.median(values)) if values else None


class MPMConvergenceService:
    def __init__(self):  # sin parámetros: FastAPI lo instancia con Depends() y los leería como query params
        self._perf = MPMPerformanceService()
        self.service = self._perf.service

    # --- demanda real -------------------------------------------------------------------------------------------
    def _history(self, db: Session, year: int, month: int) -> dict[date, float]:
        """Demanda diaria del mes y del mes anterior completo, por fecha. Vacío si no se pudo leer."""
        try:
            demands, dates = self.service._get_demand_rows(year, month, HISTORY_DAYS, db)
        except Exception as exc:
            logger.info("MPM convergencia: sin historia de %04d-%02d (%s)", year, month, exc)
            return {}
        out = {}
        for raw_date, value in zip(dates, demands):
            try:
                out[date.fromisoformat(str(raw_date)[:10])] = float(value)
            except (TypeError, ValueError):
                continue
        return out

    # --- predicción con caché -----------------------------------------------------------------------------------
    def _compute_vector(self, db: Session, year: int, month: int, cut_day: int, method: int, days: int) -> tuple:
        search = MPMPredictSchema(
            last_date=date(year, month, cut_day).isoformat(), previous_days=0,
            id=method, type=SCENARIO_BY_METHOD[method],
        )
        try:
            result = self.service._predict_with_legacy_engine(search, db)
        except Exception as exc:
            logger.warning("MPM convergencia: método %s de %04d-%02d corte %s falló (%s)", method, year, month, cut_day, exc)
            try:
                db.rollback()
            except Exception:
                pass
            return None, f"falló: {type(exc).__name__}: {str(exc)[:120]}"
        forecast = [float(value) for value in result["prediction"]]
        if len(forecast) != days - cut_day:
            logger.warning("MPM convergencia: método %s de %04d-%02d con %s días pronosticados (se esperaban %s)",
                           method, year, month, len(forecast), days - cut_day)
            return None, "días pronosticados distintos de los esperados (días del mes - corte)"  # sin cifras: se agrupa por motivo
        if not all(math.isfinite(value) for value in forecast):
            return None, "pronóstico con valores no finitos"
        return tuple(forecast), None

    def _vector(self, db: Session, tenant: str | None, year: int, month: int, cut_day: int, method: int,
                days: int, real_total: float, deadline: float | None) -> tuple:
        """``(vector diario | None, motivo | None)``, con caché y una sola ejecución por clave (single-flight)."""
        def compute():
            if deadline is not None and time.monotonic() >= deadline:
                raise _BudgetExceeded()
            return self._compute_vector(db, year, month, cut_day, method, days)

        if tenant is None:
            return compute()
        key = ("convergencia", tenant, year, month, cut_day, method,
               os.getenv("MPM_CLIMATE_MODEL", "").strip().lower(),
               os.getenv("MPM_OPERATIONAL_NOWCAST", "").strip().lower(),
               _artifact_fingerprint(), round(real_total, 2))
        cached = _cache_get(key)
        if cached is not _MISS:
            return cached
        with _cache_lock:
            pending = _inflight.get(key)
            owner = pending is None
            if owner:
                pending = _inflight[key] = Future()
        if not owner:
            wait = None if deadline is None else max(deadline - time.monotonic(), 0.0)
            try:
                return pending.result(timeout=wait)
            except FutureTimeout:
                raise _BudgetExceeded() from None
            except Exception:
                return compute()
        try:
            outcome = _cache_get(key)
            if outcome is _MISS:
                outcome = compute()
                _cache_put(key, outcome)
            pending.set_result(outcome)
            return outcome
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        finally:
            with _cache_lock:
                _inflight.pop(key, None)

    # --- un mes -------------------------------------------------------------------------------------------------
    def _month(self, db: Session, tenant: str | None, year: int, month: int, real: list[float],
               history: dict[date, float], deadline: float | None) -> dict:
        """Observaciones del mes: ``horizon[clave][h] = [(ape, signed)]``, ``closing[corte][clave]`` y omisiones."""
        days = len(real)
        real_total = float(sum(real))
        horizon: dict[str, dict[int, list]] = {}
        closing: dict[int, dict[str, dict]] = {}
        omitted: dict[tuple, list[int]] = {}

        def add_horizon(key: str, h: int, forecast_value: float, real_value: float):
            if real_value > 0:
                ratio = forecast_value / real_value - 1
                if math.isfinite(ratio):
                    horizon.setdefault(key, {}).setdefault(h, []).append((abs(ratio) * 100, ratio * 100))

        def add_closing(cut: int, key: str, total: float):
            signed = 100 * (total - real_total) / real_total
            if math.isfinite(signed):
                closing.setdefault(cut, {})[key] = {
                    "total_estimado": _r(total, 2), "error_pct": _r(abs(signed)), "sesgo_pct": _r(signed)}

        for cut in CUT_DAYS:
            if cut >= days:
                continue
            observed = float(sum(real[:cut]))
            cut_date = date(year, month, cut)
            for method in METHODS:
                vector, reason = self._vector(db, tenant, year, month, cut, method, days, real_total, deadline)
                if vector is None:
                    omitted.setdefault((method, reason), []).append(cut)
                    continue
                for h in HORIZONS:
                    if cut + h <= days:
                        add_horizon(str(method), h, vector[h - 1], real[cut + h - 1])
                add_closing(cut, str(method), observed + float(sum(vector)))
            # Promedio móvil: solo con datos <= corte.
            remaining = []
            for day in range(cut + 1, days + 1):
                value = moving_average(history, date(year, month, day), cut_date)
                remaining.append(value)
                h = day - cut
                if h in HORIZONS and value is not None:
                    add_horizon(MA_KEY, h, value, real[day - 1])
            if remaining and all(value is not None for value in remaining):
                add_closing(cut, MA_KEY, observed + float(sum(remaining)))
        return {"horizon": horizon, "closing": closing, "omitted": omitted}

    # --- agregación ---------------------------------------------------------------------------------------------
    @staticmethod
    def _horizon_summary(per_month: list[dict]) -> tuple[list[dict], dict]:
        keys = [str(m) for m in METHODS] + [MA_KEY]
        rows, best = [], {}
        for h in HORIZONS:
            metodos = {}
            for key in keys:
                pairs = [p for month in per_month for p in month["horizon"].get(key, {}).get(h, [])]
                if not pairs:
                    continue
                apes = [p[0] for p in pairs]
                metodos[key] = {"mape": _mean(apes), "mediana": _median(apes),
                                "sesgo_pct": _mean([p[1] for p in pairs]), "n": len(pairs)}
            rows.append({"h": h, "metodos": metodos})
            best[str(h)] = min(metodos, key=lambda k: metodos[k]["mape"]) if metodos else None
        return rows, best

    @staticmethod
    def _closing_summary(entries: list[dict]) -> list[dict]:
        """``entries``: ``{"closing": {corte: {clave: {...}}}}`` de los meses a agregar."""
        keys = [str(m) for m in METHODS] + [MA_KEY]
        rows = []
        for cut in CUT_DAYS:
            metodos = {}
            for key in keys:
                values = [e["closing"][cut][key] for e in entries if key in e["closing"].get(cut, {})]
                if not values:
                    continue
                errors = [v["error_pct"] for v in values]
                metodos[key] = {"error_mediano_pct": _median(errors), "error_medio_pct": _mean(errors),
                                "sesgo_mediano_pct": _median([v["sesgo_pct"] for v in values]), "n_meses": len(values)}
            rows.append({"cut_day": cut, "metodos": metodos})
        return rows

    # --- API ----------------------------------------------------------------------------------------------------
    def get_convergence(self, db: Session, months: int = DEFAULT_MONTHS,
                        budget_seconds: float | None = DEFAULT_BUDGET_SECONDS) -> dict:
        if not 1 <= months <= MAX_MONTHS:
            raise ValueError(f"months debe estar entre 1 y {MAX_MONTHS}")

        started = time.monotonic()
        deadline = None if not budget_seconds else started + budget_seconds
        done, skipped, pending, omitted_by = [], [], [], {}
        anchor = self._perf._last_complete_month(db)
        tenant = tenant_id_from_bind(db)
        division = self._perf._division(db)
        if anchor is not None:
            for year, month in reversed(_month_list(anchor[0], anchor[1], months)):  # primero los más recientes
                label = f"{year:04d}-{month:02d}"
                if deadline is not None and time.monotonic() >= deadline:
                    pending.append(label)
                    continue
                real = self._perf._real_month(db, year, month)
                if real is None or sum(real) <= 0:
                    skipped.append({"month": label, "motivo": "demanda real incompleta o total real <= 0"})
                    continue
                history = self._history(db, year, month)
                try:
                    result = self._month(db, tenant, year, month, real, history, deadline)
                except _BudgetExceeded:
                    pending.append(label)
                    continue
                for (method, reason), cuts in result["omitted"].items():
                    omitted_by[(label, method, reason)] = cuts
                if not result["closing"]:
                    continue
                result["month"], result["actual_total"] = label, float(sum(real))
                done.append(result)
        done.reverse()
        pending.reverse()

        for item in done:
            first = min(item["closing"])
            probe = {"month": item["month"], "methods": {
                k: {"sesgo_pct": v["sesgo_pct"]} for k, v in item["closing"][first].items() if k != MA_KEY}}
            item["afectado"] = bool(probe["methods"]) and self._perf._flag(probe, division)

        horizontes, mejor = self._horizon_summary(done)
        clean = [item for item in done if not item["afectado"]]
        horizontes_clean, mejor_clean = self._horizon_summary(clean)
        months_out = [{
            "month": item["month"],
            "actual_total": _r(item["actual_total"], 2),
            "afectado_por_division_mercado": item["afectado"],
            "cierre_por_corte": [{"cut_day": cut, "metodos": item["closing"][cut]}
                                 for cut in CUT_DAYS if cut in item["closing"]],
        } for item in done]
        return {
            "cut_days": list(CUT_DAYS),
            "scenario": SCENARIO_NAME,
            "tipo_validacion": TIPO_VALIDACION,
            "optimista": True,
            "avisos": [dict(a) for a in AVISOS] + [dict(MA_AVISO)],
            "nota": NOTE,
            "division_mercado": None if division is None else {
                "fecha_limite": division.fecha_limite.isoformat(), "porcentaje": float(division.porcentaje)},
            "criterio_marcas": (
                "meses posteriores a la división de mercado" if division is not None else
                f"sin división de mercado vigente: se marca el mes con |sesgo| > {perf.OUTLIER_BIAS_PCT:.0f} % en todos "
                "los métodos (corte más bajo)"),
            "horizontes": horizontes,
            "mejor_por_horizonte": mejor,
            "horizontes_sin_marcados": horizontes_clean,
            "mejor_por_horizonte_sin_marcados": mejor_clean,
            "cierre_por_corte": self._closing_summary(done),
            "cierre_por_corte_sin_marcados": self._closing_summary(clean),
            "meses_excluidos_sin_marcados": [item["month"] for item in done if item["afectado"]],
            "months": months_out,
            "meses_omitidos": skipped,
            "metodos_omitidos": [{"month": label, "method": method, "motivo": reason, "cut_days": cuts}
                                 for (label, method, reason), cuts in sorted(omitted_by.items())],
            "meses_pendientes": pending,
            "parcial": bool(pending),
        }
