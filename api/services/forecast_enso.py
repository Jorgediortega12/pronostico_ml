"""Postprocesamiento ENSO (Niño/Niña/Normal por mes) para los modelos de pronóstico anual ids 1, 2 y 3.

El selector "Escenario ENSO (mes a mes)" solo existía para el modelo climático (id 4), que lo aplica DENTRO del
modelo (``predict_future_climate``). Aquí se ofrece el mismo control a RF (1), XGBoost (2) y SARIMAX (3) como un
ajuste POSTERIOR a la predicción mensual, DESPUÉS del tope de error mensual y del override manual (2026-12-15):
si el factor se aplicara antes, el tope (``cap_xgb_sarimax_error``, RF/XGBoost) volvería a fijar el mes en
``real*(1 ± pct)`` y borraría el efecto ENSO en los meses con demanda real. Así todo mes con fase se mueve SIEMPRE por
su factor (Niño sube, Niña baja, Normal sin cambio). El cálculo de factores (:func:`plan_enso_adjustment`) está separado
de su aplicación (:func:`apply_enso_factors`, :func:`finalize_enso_info`).

Mecánica (``docs/work/17_enso_postproceso/RESUMEN.md``, sección "Rehecho"):

* Factor por mes con fase elegida: ``f = exp(beta_mes * (ONI_fase - ONI_normal))`` con ``ENSO_PHASE_ONI`` de
  ``forecast.py`` (NIÑO 0,9 / NORMAL -0,1 / NIÑA -0,8; se importa, no se duplica). Monótono por construcción
  (NIÑA <= NORMAL <= NIÑO) y NORMAL es NEUTRA (f = 1).
* ``beta_mes`` = sensibilidad (fracción de demanda por unidad de ONI) de la demanda DESESTACIONALIZADA de la empresa
  (``log(demanda)`` menos tendencia lineal anual y efecto de mes, OLS) al ONI, estimada por mes calendario y encogida
  hacia la sensibilidad agrupada (``ENSO_SENS_SHRINK_K`` años equivalentes), con piso ``beta_mes >= 0`` (a priori
  físico: mercado caluroso, más calor = más demanda). Ver :func:`estimate_enso_sensitivity`.
* El factor depende SOLO del ONI de la fase; la temperatura no entra en el cálculo. ``delta_temp_c`` es informativo:
  °C que la fase añade frente a NORMAL = ``C_por_ONI_mes * (ONI_fase - ONI_normal)``, de la regresión de la
  temperatura mensual contra el ONI.
* Mes sin fase elegida: factor 1. Sin ninguna fase el resultado es idéntico al de hoy.
* Tope de seguridad: ``|f - 1| <= ENSO_POST_MAX_REL_CHANGE`` (8 %) por mes.
* El total anual PUEDE cambiar (decisión del usuario, 2026-12-14): el factor se multiplica directo sobre cada mes
  con fase, SIN renormalizar al total anual. Se informa el total antes/después en ``ajuste_enso``.
* El id 4 NO pasa por aquí (ya aplica el override dentro del modelo; aplicarlo otra vez sería doble conteo).
* Interruptor de entorno ``FORECAST_ENSO_POST=off`` (también 0/false/no) apaga el ajuste sin desplegar código.
* Por defecto solo RF (1) y XGBoost (2). SARIMAX (3) solo con ``FORECAST_ENSO_POST_SARIMAX=on``; apagado, llegan
  fases con id 3 y la respuesta trae ``activo: false`` sin cambios.
* ``ajuste_enso`` lleva ``advertencias`` (código + texto), ``validacion`` (resultado del backtest, que es un escenario
  controlado y NO una mejora de precisión demostrada: ``mejora_demostrada: false``) y ``diagnostico`` (``n_anios``,
  ``beta_pool``, ``meses_en_piso``; solo lectura) para que el front los muestre; no se excluyen del contrato.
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
ENSO_POST_ENV = "FORECAST_ENSO_POST"
_OFF_VALUES = ("off", "0", "false", "no")
#: Años equivalentes de peso de la sensibilidad agrupada al encoger la sensibilidad de cada mes (como el ``k`` de
#: ``forecast._isotonic_phase_month_shares``): con ``n`` años en el mes, beta = (n*beta_mes + k*beta_pool) / (n + k).
ENSO_SENS_SHRINK_K = 6.0
#: Mínimo de años completos con demanda y ONI para estimar la sensibilidad; con menos no se ajusta. Es el ÚNICO umbral
#: de historia (``build_enso_hist`` no filtra por cantidad de años).
ENSO_SENS_MIN_YEARS = 6
#: Mínimo de observaciones de un mes calendario para usar su propia sensibilidad (con menos se usa la agrupada).
ENSO_SENS_MIN_MONTH_OBS = 3
#: Cota del exponente de ``f = exp(beta * d_oni)`` antes de aplicar el tope de |f-1|: evita ``inf``.
_MAX_EXPONENT = 50.0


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
        return (f"el ajuste ENSO posterior está apagado por defecto para SARIMAX (id 3); "
                f"se activa con {ENSO_POST_SARIMAX_ENV}=on")
    return None


def build_enso_hist(serie: pd.Series, cutoff_year: Optional[int] = None, atypical_years=None) -> pd.DataFrame:
    """Historia con ONI para estimar la sensibilidad: columnas ``year, month, oni_actual, demand_value,
    temp_mean_mes`` (la temperatura sale del clima de referencia y puede ser NaN).

    ``serie``: demanda mensual limpia de la empresa (la de ``load_clean_history_session``). Solo años completos
    (12 meses) y, si se indica, ``year <= cutoff_year`` (pronóstico honesto: no usar años desde el inicio pedido).
    ``atypical_years`` se excluyen igual que en el id 4 (``predict_future_climate``).
    Si la empresa no marca años atípicos, 2020-2021 (COVID) entran en la historia. La cantidad mínima de años la
    valida :func:`estimate_enso_sensitivity` (``ENSO_SENS_MIN_YEARS``).
    """
    from api.services import climate_history  # import diferido: arrastra `training`

    frame = climate_history.climate_frame(serie)
    if cutoff_year is not None:
        frame = frame[frame["year"] <= int(cutoff_year)]
    if atypical_years:
        frame = frame[~frame["year"].isin([int(y) for y in atypical_years])]
    counts = frame.groupby("year")["month"].transform("count")
    cols = ["year", "month", "oni_actual", "demand_value", "temp_mean_mes"]
    full = frame.loc[counts == 12, [c for c in cols if c in frame.columns]]
    return full.reset_index(drop=True)


def _design(df: pd.DataFrame) -> np.ndarray:
    """Tendencia lineal anual + efecto de cada mes calendario (12 indicadores, sin intercepto aparte)."""
    t = df["year"].to_numpy(float) + (df["month"].to_numpy(float) - 1.0) / 12.0
    dummies = (df["month"].to_numpy(int)[:, None] == np.arange(1, 13)[None, :]).astype(float)
    return np.column_stack([t - t.mean(), dummies])


def _partial_out(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Residuo de ``v`` tras regresarlo (OLS) sobre ``X``."""
    coef, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ coef


def _sensitivity_by_month(df: pd.DataFrame, y: np.ndarray, k: float):
    """Pendiente de ``y`` (ya desestacionalizada) contra ONI, por mes calendario y agrupada (Frisch-Waugh).

    Devuelve ``(pool, raw, shrunk)``: ``raw``/``shrunk`` indexados por mes 1..12 (``raw`` es ``None`` si el mes tiene
    menos de ``ENSO_SENS_MIN_MONTH_OBS`` observaciones)."""
    X = _design(df)
    ry = _partial_out(X, y)
    rx = _partial_out(X, df["oni_actual"].to_numpy(float))
    sxx = float(rx @ rx)
    if not sxx > 1e-9:
        return None
    pool = float(rx @ ry) / sxx
    months = df["month"].to_numpy(int)
    raw, shrunk = {}, {}
    for m in range(1, 13):
        sel = months == m
        n_m = int(sel.sum())
        sxx_m = float(rx[sel] @ rx[sel])
        raw[m] = float(rx[sel] @ ry[sel]) / sxx_m if n_m >= ENSO_SENS_MIN_MONTH_OBS and sxx_m > 1e-9 else None
        shrunk[m] = pool if raw[m] is None else (n_m * raw[m] + k * pool) / (n_m + k)
    return pool, raw, shrunk


def _prepare_sensitivity_frame(hist: Optional[pd.DataFrame], min_years: int) -> Optional[pd.DataFrame]:
    """Historia limpia y ordenada para estimar, o ``None`` si falta información (columnas, filas o < ``min_years``
    años completos con demanda y ONI finitos)."""
    need = {"year", "month", "oni_actual", "demand_value"}
    if hist is None or len(hist) == 0 or not need <= set(hist.columns):
        return None
    df = hist.copy()
    for c in ("oni_actual", "demand_value"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[np.isfinite(df["oni_actual"]) & np.isfinite(df["demand_value"]) & (df["demand_value"] > 0)]
    df = df.sort_values(["year", "month"]).reset_index(drop=True)
    if df["year"].nunique() < min_years:
        return None
    return df


def sensitivity_unavailable_reason(hist: Optional[pd.DataFrame], min_years: int = ENSO_SENS_MIN_YEARS) -> str:
    """Motivo (texto para el usuario) por el que :func:`estimate_enso_sensitivity` devolvió ``None``: historia
    insuficiente o ONI sin variación suficiente en la historia."""
    if _prepare_sensitivity_frame(hist, min_years) is None:
        return (f"historia insuficiente (se requieren >= {min_years} años completos con demanda y ONI para estimar "
                f"la sensibilidad)")
    return "el ONI no varía lo suficiente en la historia de la empresa para estimar la sensibilidad"


def estimate_enso_sensitivity(hist: Optional[pd.DataFrame], k: float = ENSO_SENS_SHRINK_K,
                              min_years: int = ENSO_SENS_MIN_YEARS) -> Optional[dict]:
    """Sensibilidad de la demanda de la empresa al ONI, por mes calendario.

    ``hist``: salida de :func:`build_enso_hist` (``year, month, oni_actual, demand_value`` y, opcional,
    ``temp_mean_mes``). Demanda desestacionalizada = ``log(demand_value)`` sin tendencia lineal anual ni efecto de mes
    (OLS); la sensibilidad por mes es la pendiente de esa serie contra el ONI (parcializado igual), encogida hacia la
    pendiente agrupada con peso ``k`` y con PISO 0 (``beta_mes >= 0``: a priori físico, más calor = más demanda).

    Devuelve ``None`` si falta información (columnas, < ``min_years`` años o ONI sin variación; el motivo exacto sale
    de :func:`sensitivity_unavailable_reason`). Si no: ``beta`` (``{mes: fracción por unidad de ONI >= 0}``),
    ``beta_pool`` (agrupada sin piso), ``n_anios`` y ``meses_en_piso`` (meses calendario cuya sensibilidad estimada era
    negativa y quedó en 0), más ``temp_c_por_oni`` (``{mes: °C por unidad de ONI o None}``) y ``temp_c_por_oni_pool``,
    estos dos INFORMATIVOS. ``n_anios``, ``beta_pool`` y ``meses_en_piso`` son diagnóstico de solo lectura.
    """
    df = _prepare_sensitivity_frame(hist, min_years)
    if df is None:
        return None
    res = _sensitivity_by_month(df, np.log(df["demand_value"].to_numpy(float)), k)
    if res is None:
        return None
    pool, _, shrunk = res
    beta = {m: max(0.0, float(v)) for m, v in shrunk.items()}
    meses_en_piso = int(sum(1 for v in shrunk.values() if float(v) < 0.0))

    # Temperatura (solo informativo): temperatura mensual vs ONI, mismo esquema. Mes sin datos de temperatura: None.
    temp_c = {m: None for m in range(1, 13)}
    temp_pool = None
    if "temp_mean_mes" in df.columns:
        td = df.assign(temp_mean_mes=pd.to_numeric(df["temp_mean_mes"], errors="coerce"))
        td = td[np.isfinite(td["temp_mean_mes"])].reset_index(drop=True)
        if td["year"].nunique() >= min_years:
            tres = _sensitivity_by_month(td, td["temp_mean_mes"].to_numpy(float), k)
            if tres is not None:
                temp_pool, traw, tshr = tres
                temp_c = {m: (float(tshr[m]) if traw[m] is not None else None) for m in range(1, 13)}
    return {
        "beta": beta, "beta_pool": float(pool), "n_anios": int(df["year"].nunique()), "meses_en_piso": meses_en_piso,
        "temp_c_por_oni": temp_c, "temp_c_por_oni_pool": temp_pool,
    }


def _growth(years: dict) -> dict:
    ys = sorted(years)
    return {ys[i]: (years[ys[i]] - years[ys[i - 1]]) / years[ys[i - 1]] for i in range(1, len(ys)) if years[ys[i - 1]]}


#: Resultado del backtest hindcast 2022-2026 del método NUEVO (docs/work/17_enso_postproceso). Convención: POSITIVO =
#: mejora (baja el MAPE, en puntos). Con la fase REAL de cada mes (previsión perfecta de la fase; 56 meses, ventana
#: única; constantes elegidas conociendo la ventana). UNA sola fuente: las advertencias se generan desde aquí.
BACKTEST_MAPE_DELTA_PT = {"1": 0.405, "2": 0.538, "3": 0.248}
_MODEL_NAMES = {"1": "RF", "2": "XGBoost", "3": "SARIMAX"}


def _fmt_delta_pt(value: float) -> str:
    """``+0,41`` (es-CO: coma decimal, signo explícito)."""
    return f"{value:+.2f}".replace(".", ",")


def _backtest_text() -> str:
    cifras = ", ".join(f"{_MODEL_NAMES[k]} {_fmt_delta_pt(v)}" for k, v in BACKTEST_MAPE_DELTA_PT.items())
    return (
        "Es un escenario controlado, no una mejora de precisión demostrada. En un backtest 2022-2026 con la fase real "
        "de cada mes conocida (previsión perfecta de la fase; 56 meses, una sola ventana y constantes elegidas viendo "
        f"esa ventana) el error mensual (MAPE) cambió en puntos (positivo = mejora): {cifras}. Esa mejora se "
        "concentra en 2022 (Niña), en 2024-2026 no se distingue de cero y parte equivale a una corrección general "
        "de sesgo. La fase que usted elija es un supuesto y no garantiza ninguna mejora.")


_ADVERTENCIAS_FIJAS = {
    "ipc_total": (
        "Si se combina con un escenario de IPC, el total anual ya no cumple exactamente el crecimiento IPC pedido "
        "(el ajuste ENSO se aplica después y no se renormaliza)."),
}


def _meta(model_id: int) -> dict:
    """``advertencias`` y ``validacion`` estructuradas de ``ajuste_enso`` (aplican al modelo ``model_id``)."""
    codes = ["mejora_con_fase_real"]
    if model_id in (1, 2):  # el escenario IPC solo existe en RF / XGBoost
        codes += ["ipc_total"]
    textos = {"mejora_con_fase_real": _backtest_text(), **_ADVERTENCIAS_FIJAS}
    return {
        "advertencias": [{"codigo": c, "texto": textos[c]} for c in codes],
        "validacion": {
            "backtest_mape_delta_pt": dict(BACKTEST_MAPE_DELTA_PT),
            "convencion_signo": "positivo = mejora (baja el MAPE); negativo = empeora",
            "periodo": "2022-2026, fase real = ONI observado; sensibilidad estimada solo con años anteriores",
            "mejora_demostrada": False,
            "evidencia": "backtest_in_sample_ventana_unica_fase_real",
            "nota": ("Escenario controlado: la mejora se midió con la fase real conocida en una sola ventana, se "
                     "concentra en 2022 y no se sostiene de forma estadística fuera de ella."),
        },
    }


def json_safe(value):
    """Copia recursiva de ``value`` apta para ``json.dumps(allow_nan=False)``: NaN/inf -> ``None``, numpy -> nativo,
    ``Period``/``Timestamp`` -> texto. Red de seguridad para ``ajuste_enso`` (``ValueError: Out of range float values``)."""
    if value is None or isinstance(value, (bool, np.bool_, str)):
        return None if value is None else (bool(value) if isinstance(value, np.bool_) else value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if np.isfinite(f) else None
    if isinstance(value, (pd.Period, pd.Timestamp)):
        return str(value)
    return str(value)


def plan_enso_adjustment(
    monthly_predictions: pd.DataFrame,
    model_id: int,
    enso_phase_by_month: Optional[dict],
    hist: Optional[pd.DataFrame],
    *,
    years_to_predict=None,
    adjust_from=None,
    max_rel_change: float = ENSO_POST_MAX_REL_CHANGE,
):
    """Calcula los factores ENSO por mes (sin tocar ninguna predicción).

    ``monthly_predictions`` (``fecha``, ``prediccion``) solo define qué meses existen en el pronóstico (finitos, ``fecha
    >= adjust_from`` y año en ``years_to_predict``). Devuelve ``(plan, info)``:

    * ``(None, None)``: el ajuste no aplica (id 4, otro modelo, sin fases).
    * ``(None, info)``: aplica pero está apagado o no se puede estimar (``info = {"activo": False, "motivo"}``).
    * ``(plan, None)``: hay factores; el ``plan`` se usa con :func:`apply_enso_factors` y :func:`finalize_enso_info`.
    """
    if model_id not in ENSO_POST_CANDIDATE_IDS or not enso_phase_by_month:
        return None, None
    reason = enso_post_skip_reason(model_id)
    if reason:
        return None, {"activo": False, "motivo": reason}
    sens = estimate_enso_sensitivity(hist)
    if sens is None:
        return None, {"activo": False, "motivo": sensitivity_unavailable_reason(hist)}
    if all(float(v) == 0.0 for v in sens["beta"].values()):
        return None, {
            "activo": False,
            "motivo": "la sensibilidad histórica de la demanda al ONI de esta empresa no es positiva"}

    from api.services.forecast import ENSO_PHASE_ONI  # diferido: forecast importa este módulo

    fechas = pd.to_datetime(monthly_predictions["fecha"])
    pred = pd.to_numeric(monthly_predictions["prediccion"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(pred)
    oni_normal = float(ENSO_PHASE_ONI[NEUTRAL_PHASE])
    cut = pd.Timestamp(adjust_from) if adjust_from is not None else None
    wanted_years = set(int(y) for y in years_to_predict) if years_to_predict is not None else None

    entries, ignorados = [], []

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
        d_oni = float(ENSO_PHASE_ONI[phase]) - oni_normal
        beta = float(sens["beta"][m])
        if phase == NEUTRAL_PHASE:
            raw = factor = 1.0
        else:
            # Se acota el exponente antes del exp (evita inf con betas enormes); el tope de |f-1| se aplica después.
            raw = float(np.exp(np.clip(beta * d_oni, -_MAX_EXPONENT, _MAX_EXPONENT)))
            if not np.isfinite(raw):
                ignorados.append({"mes": key, "motivo": "factor no finito (se deja el mes sin cambio)"})
                continue
            factor = float(np.clip(raw, 1.0 - max_rel_change, 1.0 + max_rel_change))
        c_temp = sens["temp_c_por_oni"].get(m)
        delta_t = None if c_temp is None or not np.isfinite(c_temp) else round(float(c_temp) * d_oni, 4)
        entries.append({"period": period, "phase": phase, "factor": factor, "raw": raw, "beta": beta,
                        "delta_t": delta_t})
    plan = {"entries": entries, "ignorados": ignorados, "sens": sens, "max_rel_change": max_rel_change,
            "model_id": model_id, "wanted_years": wanted_years}
    return plan, None


def apply_enso_factors(df: pd.DataFrame, plan: dict, col: str = "prediccion", date_col: str = "fecha") -> np.ndarray:
    """Valores de ``df[col]`` multiplicados por el factor ENSO de su mes (factor 1 si el mes no tiene fase).

    No modifica ``df``: devuelve un arreglo alineado con sus filas (los NaN siguen NaN)."""
    values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    factors = {e["period"]: e["factor"] for e in plan["entries"]}
    periods = pd.to_datetime(df[date_col]).dt.to_period("M")
    f = np.array([factors.get(p, 1.0) for p in periods], dtype=float)
    return values * f


def finalize_enso_info(plan: dict, base_by_period: dict, *, years: Optional[dict] = None, years_to_predict=None):
    """Arma ``ajuste_enso`` con los valores finales de cada mes y recalcula ``years``/``growth``.

    ``base_by_period``: ``{Period: valor del mes ANTES del ENSO}`` (en el flujo de ``forecast.py``: tras el tope de
    error y el override; fuera de la ventana pedida, el valor del modelo). ``valor_despues = valor_antes * factor``.
    Devuelve ``(years_out, growth, info)``; el total anual de cada año cambia por la suma de los cambios de sus meses.
    """
    max_rel_change = plan["max_rel_change"]
    wanted_years = plan["wanted_years"]
    sens = plan["sens"]
    meses, delta_by_year = [], {}
    for e in plan["entries"]:
        period, factor, raw = e["period"], e["factor"], e["raw"]
        antes = float(base_by_period[period])
        despues = antes * factor
        delta_by_year[period.year] = delta_by_year.get(period.year, 0.0) + (despues - antes)
        meses.append({
            "mes": str(period), "fase": e["phase"], "factor": round(factor, 6), "factor_sin_tope": round(raw, 6),
            "tope_aplicado": bool(abs(raw - factor) > 1e-12), "efecto_pct": round((factor - 1.0) * 100.0, 4),
            "valor_antes": antes, "valor_despues": despues,
            "delta_temp_c": e["delta_t"], "sensibilidad_pct_por_oni": round(e["beta"] * 100.0, 4),
        })

    years_out = dict(years) if years is not None else None
    growth = _growth(years_out) if years_out is not None else {}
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
        "modo": "sensibilidad_oni_sin_renormalizar_total_anual",
        "orden": "despues_del_tope_de_error_y_override",
        "tope_abs_factor_pct": round(max_rel_change * 100.0, 4),
        "meses": meses,
        "total_anual": total_anual,
        "total_anual_sin_ajuste_enso": sin_ajuste,
        **_meta(plan["model_id"]),
        # Solo lectura. ``beta_pool`` = fracción de demanda por unidad de ONI (agrupada, sin piso);
        # ``meses_en_piso`` = meses calendario cuya sensibilidad negativa quedó en 0.
        "diagnostico": {
            "n_anios": sens.get("n_anios"), "beta_pool": sens.get("beta_pool"),
            "meses_en_piso": sens.get("meses_en_piso"),
        },
    }
    if plan["ignorados"]:
        info["meses_ignorados"] = plan["ignorados"]
    if not meses:
        info["motivo"] = "ningún mes con fase cae en el rango pronosticado"
    return years_out, growth, info


def apply_enso_adjustment(
    monthly_predictions: pd.DataFrame,
    model_id: int,
    enso_phase_by_month: Optional[dict],
    hist: Optional[pd.DataFrame],
    *,
    years: Optional[dict] = None,
    years_to_predict=None,
    adjust_from=None,
    max_rel_change: float = ENSO_POST_MAX_REL_CHANGE,
):
    """Atajo plan + aplicación + info sobre ``monthly_predictions`` (columnas ``fecha``, ``prediccion``).

    ``forecast.py`` no lo usa (aplica el factor después del tope con las tres funciones por separado); se conserva
    como API simple y para las pruebas. ``years`` (``{año: total}``) y ``years_to_predict``: el total anual de cada
    año pedido se corrige por el cambio de sus meses (``adjust_from``: filas anteriores nunca se tocan).

    Devuelve ``(monthly_out, years_out, growth, info)``. ``info`` es ``None`` si el ajuste no aplica.
    """
    monthly_out = monthly_predictions.copy()
    plan, info = plan_enso_adjustment(
        monthly_predictions, model_id, enso_phase_by_month, hist,
        years_to_predict=years_to_predict, adjust_from=adjust_from, max_rel_change=max_rel_change)
    if plan is None:
        years_out = dict(years) if years is not None else None
        return monthly_out, years_out, (_growth(years_out) if years_out is not None else {}), info
    base = {pd.Timestamp(f).to_period("M"): float(v) for f, v in
            zip(monthly_out["fecha"], pd.to_numeric(monthly_out["prediccion"], errors="coerce"))}
    monthly_out["prediccion"] = apply_enso_factors(monthly_out, plan)
    years_out, growth, info = finalize_enso_info(plan, base, years=years, years_to_predict=years_to_predict)
    return monthly_out, years_out, growth, info
