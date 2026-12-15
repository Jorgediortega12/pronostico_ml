"""Postprocesamiento ENSO (Niño/Niña/Normal por mes) para los modelos de pronóstico anual ids 1, 2 y 3.

El selector "Escenario ENSO (mes a mes)" solo existía para el modelo climático (id 4), que lo aplica DENTRO del
modelo (``predict_future_climate``). Aquí se ofrece el mismo control a RF (1), XGBoost (2) y SARIMAX (3) como un
ajuste POSTERIOR a la predicción mensual cruda, antes de topes de error / overrides / guardado.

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
    "tope_error": (
        "El tope de error mensual (RF/XGBoost) se aplica después y puede recortar el efecto ENSO en los meses con "
        "dato real."),
}


def _meta(model_id: int) -> dict:
    """``advertencias`` y ``validacion`` estructuradas de ``ajuste_enso`` (aplican al modelo ``model_id``)."""
    codes = ["mejora_con_fase_real"]
    if model_id in (1, 2):  # IPC y tope de error mensual solo existen en RF / XGBoost
        codes += ["ipc_total", "tope_error"]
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
    sens = estimate_enso_sensitivity(hist)
    if sens is None:
        return monthly_out, years_out, growth, {"activo": False, "motivo": sensitivity_unavailable_reason(hist)}
    if all(float(v) == 0.0 for v in sens["beta"].values()):
        return monthly_out, years_out, growth, {
            "activo": False,
            "motivo": "la sensibilidad histórica de la demanda al ONI de esta empresa no es positiva"}

    from api.services.forecast import ENSO_PHASE_ONI  # diferido: forecast importa este módulo

    fechas = pd.to_datetime(monthly_out["fecha"])
    pred = pd.to_numeric(monthly_out["prediccion"], errors="coerce").to_numpy(dtype=float)  # una sola vez
    finite = np.isfinite(pred)
    oni_normal = float(ENSO_PHASE_ONI[NEUTRAL_PHASE])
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
        antes = float(pred[mask].sum())
        monthly_out.loc[mask, "prediccion"] = pred[mask] * factor
        despues = antes * factor
        delta_by_year[period.year] = delta_by_year.get(period.year, 0.0) + (despues - antes)
        meses.append({
            "mes": str(period), "fase": phase, "factor": round(factor, 6), "factor_sin_tope": round(raw, 6),
            "tope_aplicado": bool(abs(raw - factor) > 1e-12), "efecto_pct": round((factor - 1.0) * 100.0, 4),
            "valor_antes": antes, "valor_despues": despues,
            "delta_temp_c": delta_t, "sensibilidad_pct_por_oni": round(beta * 100.0, 4),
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
        "modo": "sensibilidad_oni_sin_renormalizar_total_anual",
        "tope_abs_factor_pct": round(max_rel_change * 100.0, 4),
        "meses": meses,
        "total_anual": total_anual,
        "total_anual_sin_ajuste_enso": sin_ajuste,
        **_meta(model_id),
        # Solo lectura. ``beta_pool`` = fracción de demanda por unidad de ONI (agrupada, sin piso);
        # ``meses_en_piso`` = meses calendario cuya sensibilidad negativa quedó en 0.
        "diagnostico": {
            "n_anios": sens.get("n_anios"), "beta_pool": sens.get("beta_pool"),
            "meses_en_piso": sens.get("meses_en_piso"),
        },
    }
    if ignorados:
        info["meses_ignorados"] = ignorados
    if not meses:
        info["motivo"] = "ningún mes con fase cae en el rango pronosticado"
    return monthly_out, years_out, growth, info
