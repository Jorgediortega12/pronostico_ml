"""Postprocesamiento ENSO (Niño/Niña/Normal por mes) para los modelos de pronóstico anual ids 1, 2 y 3.

El selector "Escenario ENSO (mes a mes)" solo existía para el modelo climático (id 4), que lo aplica DENTRO del
modelo (``predict_future_climate``). Aquí se ofrece el mismo control a RF (1), XGBoost (2) y SARIMAX (3) como un
ajuste POSTERIOR a la predicción mensual cruda, antes de topes de error / overrides / guardado.

Mecánica (``docs/work/17_enso_postproceso/RESUMEN.md``):

* Factor relativo por mes con fase elegida: ``f = share_fase(m, fase) / share_base(m)``.

  - ``share_fase``: participación mensual condicionada a la fase, de ``forecast._isotonic_phase_month_shares``
    (shrinkage leve + PAVA: NIÑA <= NORMAL <= NIÑO; se reutiliza, no se duplica).
  - ``share_base``: participación incondicional del mes (promedio de los últimos 2 años completos), igual que
    ``month_avg_share`` de ``predict_future_climate``.

* Mes sin fase elegida: factor 1. Sin ninguna fase el resultado es idéntico al de hoy.
* La fase NORMAL es NEUTRA (factor 1): elegirla nunca mueve un mes; solo NIÑO / NIÑA aplican factor.
* Tope de seguridad: ``|f - 1| <= ENSO_POST_MAX_REL_CHANGE`` (8 %) por mes.
* El total anual PUEDE cambiar (decisión del usuario, 2026-12-14): el factor se multiplica directo sobre cada mes
  con fase, SIN renormalizar al total anual. Se informa el total antes/después en ``ajuste_enso``.
* El id 4 NO pasa por aquí (ya aplica el override dentro del modelo; aplicarlo otra vez sería doble conteo).
* Interruptor de entorno ``FORECAST_ENSO_POST=off`` (también 0/false/no) apaga el ajuste sin desplegar código.
* Por defecto solo RF (1) y XGBoost (2). SARIMAX (3) empeora el error en el backtest: solo con
  ``FORECAST_ENSO_POST_SARIMAX=on``; apagado, llegan fases con id 3 y la respuesta trae ``activo: false`` sin cambios.
* ``ajuste_enso`` lleva ``advertencias`` (código + texto) y ``validacion`` (resultado del backtest) para que el front
  los muestre; no se excluyen del contrato.
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Modelos a los que se aplica el postproceso por defecto (el id 4 lo aplica internamente; el 3 solo con el interruptor).
ENSO_POST_MODEL_IDS = (1, 2)
#: Modelos que aceptan fases en el request (el 3 queda apagado salvo ``FORECAST_ENSO_POST_SARIMAX=on``).
ENSO_POST_CANDIDATE_IDS = (1, 2, 3)
ENSO_POST_SARIMAX_ENV = "FORECAST_ENSO_POST_SARIMAX"
_ON_VALUES = ("on", "1", "true", "yes", "si", "sí")
#: Fase sin efecto: elegirla nunca mueve un mes.
NEUTRAL_PHASE = "NORMAL"
#: Tope de |factor - 1| por mes (0.08 = 8 %).
ENSO_POST_MAX_REL_CHANGE = 0.08
#: Años completos más recientes para la participación base (igual que ``n_years_shape`` de id 4).
ENSO_POST_N_YEARS_SHAPE = 2
#: Mínimo de años completos de historia para estimar participaciones por fase; con menos no se ajusta.
ENSO_POST_MIN_FULL_YEARS = 3
ENSO_POST_ENV = "FORECAST_ENSO_POST"
_OFF_VALUES = ("off", "0", "false", "no")


def enso_post_enabled() -> bool:
    """``False`` si ``FORECAST_ENSO_POST`` vale off/0/false/no (se lee en cada llamada)."""
    return os.getenv(ENSO_POST_ENV, "").strip().lower() not in _OFF_VALUES


def enso_post_sarimax_enabled() -> bool:
    """``True`` solo si ``FORECAST_ENSO_POST_SARIMAX`` vale on/1/true/yes (se lee en cada llamada)."""
    return os.getenv(ENSO_POST_SARIMAX_ENV, "").strip().lower() in _ON_VALUES


def enso_post_skip_reason(model_id: int) -> Optional[str]:
    """Motivo por el que el postproceso NO se aplica a ``model_id`` (``None`` si se aplica o el id no es 1-3)."""
    if model_id not in ENSO_POST_CANDIDATE_IDS:
        return None
    if not enso_post_enabled():
        return f"apagado por {ENSO_POST_ENV}=off"
    if model_id not in ENSO_POST_MODEL_IDS and not enso_post_sarimax_enabled():
        return (f"el ajuste ENSO posterior está apagado para SARIMAX (id 3): el backtest 2022-2026 empeora el error; "
                f"se activa con {ENSO_POST_SARIMAX_ENV}=on")
    return None


def build_enso_hist(serie: pd.Series, cutoff_year: Optional[int] = None, atypical_years=None) -> pd.DataFrame:
    """Historia con ONI para las participaciones por fase: columnas ``year, month, oni_actual, demand_percentage``.

    ``serie``: demanda mensual limpia de la empresa (la de ``load_clean_history_session``). Solo años completos
    (12 meses) y, si se indica, ``year <= cutoff_year`` (pronóstico honesto: no usar años desde el inicio pedido).
    ``atypical_years`` se excluyen igual que en el id 4 (``predict_future_climate``).
    Devuelve un DataFrame vacío si hay menos de ``ENSO_POST_MIN_FULL_YEARS`` años completos.
    """
    from api.services import climate_history  # import diferido: arrastra `training`

    frame = climate_history.climate_frame(serie)
    if cutoff_year is not None:
        frame = frame[frame["year"] <= int(cutoff_year)]
    if atypical_years:
        frame = frame[~frame["year"].isin([int(y) for y in atypical_years])]
    counts = frame.groupby("year")["month"].transform("count")
    full = frame.loc[counts == 12, ["year", "month", "oni_actual", "demand_percentage"]]
    if full["year"].nunique() < ENSO_POST_MIN_FULL_YEARS:
        return full.iloc[0:0]
    return full.reset_index(drop=True)


def base_month_shares(hist_pct: pd.DataFrame, n_years_shape: int = ENSO_POST_N_YEARS_SHAPE) -> dict:
    """Participación incondicional por mes calendario: promedio de los últimos ``n_years_shape`` años completos
    (mismo cálculo que ``month_avg_share`` en ``predict_future_climate``)."""
    years = sorted(hist_pct["year"].unique())
    recent = hist_pct[hist_pct["year"].isin(years[-n_years_shape:])] if years else hist_pct
    out = {}
    for m in range(1, 13):
        serie = recent.loc[recent["month"] == m, "demand_percentage"]
        if len(serie) == 0:
            serie = hist_pct.loc[hist_pct["month"] == m, "demand_percentage"]
        out[m] = float(serie.mean()) if len(serie) else 1.0 / 12
    return out


def _growth(years: dict) -> dict:
    ys = sorted(years)
    return {ys[i]: (years[ys[i]] - years[ys[i - 1]]) / years[ys[i - 1]] for i in range(1, len(ys)) if years[ys[i - 1]]}


#: Resultado del backtest hindcast 2022-2026 (docs/work/17_enso_postproceso). Positivo = mejora (baja el MAPE).
BACKTEST_MAPE_DELTA_PT = {"1": 0.075, "2": 0.284, "3": -0.363}

_ADVERTENCIAS = {
    "no_mejora_error": (
        "El backtest 2022-2026 con la fase real no mejora el error por sí solo (RF +0,075, XGBoost +0,284, SARIMAX "
        "-0,363 puntos de MAPE; dentro del ruido). Úselo como escenario, no como mejora de precisión."),
    "signo_difiere_id4": (
        "El modelo climático (id 4) aplica la fase con otro mecanismo: con las mismas fases puede mover el mes en "
        "sentido contrario al de este ajuste."),
    "ipc_total": (
        "Si se combina con un escenario de IPC, el total anual ya no cumple exactamente el crecimiento IPC pedido "
        "(el ajuste ENSO se aplica después y no se renormaliza)."),
    "tope_error": (
        "El tope de error mensual (RF/XGBoost) se aplica después y puede recortar el efecto ENSO en los meses con "
        "dato real."),
}


def _meta(model_id: int) -> dict:
    """``advertencias`` y ``validacion`` estructuradas de ``ajuste_enso`` (aplican al modelo ``model_id``)."""
    codes = ["no_mejora_error", "signo_difiere_id4"]
    if model_id in (1, 2):  # IPC y tope de error mensual solo existen en RF / XGBoost
        codes += ["ipc_total", "tope_error"]
    return {
        "advertencias": [{"codigo": c, "texto": _ADVERTENCIAS[c]} for c in codes],
        "validacion": {
            "backtest_mape_delta_pt": dict(BACKTEST_MAPE_DELTA_PT),
            "convencion_signo": "positivo = mejora (baja el MAPE); negativo = empeora",
            "periodo": "2022-2026, fase real = ONI observado",
            "mejora_demostrada": False,
        },
    }


def apply_enso_adjustment(
    monthly_predictions: pd.DataFrame,
    model_id: int,
    enso_phase_by_month: Optional[dict],
    hist_pct: Optional[pd.DataFrame],
    *,
    years: Optional[dict] = None,
    years_to_predict=None,
    adjust_from=None,
    max_rel_change: float = ENSO_POST_MAX_REL_CHANGE,
):
    """Aplica el ajuste ENSO a ``monthly_predictions`` (columnas ``fecha``, ``prediccion``).

    ``years`` (``{año: total}``) y ``years_to_predict`` (años pedidos): si se pasan, el total anual de cada año
    pedido se corrige por el cambio de sus meses (``adjust_from``: solo filas ``fecha >= adjust_from`` son
    pronóstico; las anteriores nunca se tocan).

    Devuelve ``(monthly_out, years_out, growth, info)``. ``info`` es el dict de ``ajuste_enso`` o ``None`` si el
    ajuste no aplica (id 4, otro modelo, sin fases enviadas): en ese caso las entradas salen sin cambios (misma
    ``monthly_predictions`` copiada; ``growth`` solo se recalcula si hubo ``years``).
    """
    years_out = dict(years) if years is not None else None
    growth = _growth(years_out) if years_out is not None else {}
    monthly_out = monthly_predictions.copy()

    if model_id not in ENSO_POST_CANDIDATE_IDS or not enso_phase_by_month:
        return monthly_out, years_out, growth, None
    reason = enso_post_skip_reason(model_id)
    if reason:
        return monthly_out, years_out, growth, {"activo": False, "motivo": reason}
    if hist_pct is None or len(hist_pct) == 0:
        return monthly_out, years_out, growth, {
            "activo": False,
            "motivo": f"historia insuficiente (se requieren >= {ENSO_POST_MIN_FULL_YEARS} años completos con ONI)"}

    from api.services.forecast import ENSO_PHASE_ONI, _isotonic_phase_month_shares  # diferido: forecast importa este módulo

    fechas = pd.to_datetime(monthly_out["fecha"])
    pred = pd.to_numeric(monthly_out["prediccion"], errors="coerce").to_numpy(dtype=float)  # una sola vez
    finite = np.isfinite(pred)
    base = base_month_shares(hist_pct)
    cut = pd.Timestamp(adjust_from) if adjust_from is not None else None
    wanted_years = set(int(y) for y in years_to_predict) if years_to_predict is not None else None

    meses, ignorados = [], []

    # Deduplicar por mes: '2027-3' y '2027-03' son el mismo mes; el factor se aplica una sola vez.
    por_mes = {}
    for key, phase in sorted(enso_phase_by_month.items(), key=lambda kv: str(kv[0])):
        try:
            period = pd.Period(str(key), freq="M")
        except Exception:
            ignorados.append({"mes": str(key), "motivo": "clave inválida"})
            continue
        if period in por_mes:
            ignorados.append({"mes": str(key), "motivo": f"clave duplicada del mes {period} (se usa la primera)"})
            continue
        por_mes[period] = (str(key), phase)

    shares_cache = {}
    delta_by_year = {}
    for period, (key, phase) in sorted(por_mes.items()):
        if phase not in ENSO_PHASE_ONI:
            ignorados.append({"mes": key, "motivo": "fase inválida"})
            continue
        mask = ((fechas.dt.year == period.year) & (fechas.dt.month == period.month)).to_numpy() & finite
        if cut is not None:
            mask &= (fechas >= cut).to_numpy()
        if wanted_years is not None:
            mask &= bool(period.year in wanted_years)
        if not mask.any():
            ignorados.append({"mes": key, "motivo": "fuera del rango pronosticado"})
            continue

        m = period.month
        if phase == NEUTRAL_PHASE:
            raw = factor = 1.0
        else:
            if m not in shares_cache:
                shares_cache[m] = _isotonic_phase_month_shares(hist_pct, m, base[m])
            share_phase = float(shares_cache[m][phase])
            raw = share_phase / base[m] if base[m] > 0 else 1.0
            if not np.isfinite(raw):
                ignorados.append({"mes": key, "motivo": "factor no finito (se deja el mes sin cambio)"})
                continue
            factor = float(np.clip(raw, 1.0 - max_rel_change, 1.0 + max_rel_change))
        antes = float(pred[mask].sum())
        monthly_out.loc[mask, "prediccion"] = pred[mask] * factor
        despues = antes * factor
        delta_by_year[period.year] = delta_by_year.get(period.year, 0.0) + (despues - antes)
        meses.append({
            "mes": str(period), "fase": phase, "factor": round(factor, 6), "factor_sin_tope": round(raw, 6),
            "tope_aplicado": bool(abs(raw - factor) > 1e-12), "efecto_pct": round((factor - 1.0) * 100.0, 4),
            "valor_antes": antes, "valor_despues": despues,
        })

    total_anual, sin_ajuste = {}, {}
    if years_out is not None:
        # Total anual SIN el ajuste ENSO (ya incluye IPC si se pidió: el ENSO se aplica después), para todos los
        # años pedidos, también los que no cambian.
        for y in sorted(years_out):
            if wanted_years is None or y in wanted_years:
                sin_ajuste[str(y)] = int(years_out[y])
        for y, delta in delta_by_year.items():
            if y in years_out:
                antes = int(years_out[y])
                years_out[y] = int(antes + delta)
                total_anual[str(y)] = {
                    "antes": antes, "despues": years_out[y],
                    "delta_pct": round((years_out[y] - antes) / antes * 100.0, 4) if antes else None,
                }
        growth = _growth(years_out)

    info = {
        "activo": bool(meses),
        "modo": "factor_relativo_sin_renormalizar_total_anual",
        "tope_abs_factor_pct": round(max_rel_change * 100.0, 4),
        "meses": meses,
        "total_anual": total_anual,
        "total_anual_sin_ajuste_enso": sin_ajuste,
        **_meta(model_id),
    }
    if ignorados:
        info["meses_ignorados"] = ignorados
    if not meses:
        info["motivo"] = "ningún mes con fase cae en el rango pronosticado"
    return monthly_out, years_out, growth, info
