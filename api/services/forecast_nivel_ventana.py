"""Correccion de NIVEL dentro de la ventana pedida (solo modelo climatico id 4).

Problema (docs/work/18_clima_nivel_ventana/REPORTE.md): ante un cambio de nivel de la demanda (p. ej. el
crecimiento interanual pasa de ~4 % a ~11 % desde mayo-2026) el modelo sigue anclado al nivel viejo y subestima
los meses siguientes. La correccion existente (LEVEL_ADAPT, ``training/common/level_adapt.py``) solo mira meses
ANTERIORES al inicio del rango, asi que con inicio 1-ene no hace nada.

Este modulo es un post-proceso por peticion que usa los meses con demanda real DENTRO de la propia ventana:

1. Residuos ``r_t = log(real_t / pronostico_t)`` (escala del front: en meses post-division el pronostico se compara
   como ``pred * factor_division``, igual que ``front_scale_pct_error``) sobre el pronostico CRUDO del modelo,
   excluyendo meses con override manual y COVID.
2. Deteccion de un quiebre: dos niveles por minimos cuadrados (>= ``MIN_OBS`` meses observados, >= ``MIN_SIDE`` a
   cada lado, diferencia de niveles >= ``MIN_DIFF`` y reduccion del SSE >= ``MIN_SSE_GAIN``). Si no es claro:
   identidad (factor 1). Umbrales fijados a priori (no ajustados mirando 2026).
3. Factor ``c = clip(shrink * media(r desde el quiebre), +-log(1.12))`` con ``shrink = n/(n+1)``. Se aplica completo
   a los meses desde el quiebre hasta el ultimo real (re-anclaje) y, en los meses futuros, amortiguado por
   horizonte ``exp(c * 0.5 ** ((h - 1) / HL_H))``.

Coherencia de la division: si en los meses post-division con real la mediana de real/(pred*factor_division) se
aleja de 1 mas de ``DIV_TOL`` (descuadre del % configurado), no se ajusta y se informa en ``aviso_division``.
Ultimo real: si el ultimo mes con real esta excluido (override/COVID), ``last_obs`` es el mes observado anterior
(efecto minimo, aceptado). Sin meses reales (p. ej. 2027) el campo sale con ``activo=false`` (aceptado).

Funciones puras (sin I/O). ``compute`` nunca modifica ``result_df``. El llamador escala ``prediccion`` (no la cruda).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from training.common.level_adapt import covid_exclusions, _excluded, _month

MODEL_IDS = (4,)
MIN_OBS = 6
MIN_SIDE = 3
MIN_DIFF = 0.03          # |nivel_post - nivel_pre| minimo (log, ~3 %)
MIN_SSE_GAIN = 0.50      # reduccion relativa minima del SSE frente a un solo nivel
CAP = float(np.log(1.12))  # |ajuste| maximo (+-12 %)
DIV_TOL = 0.15           # tolerancia de coherencia de la division: mediana real/(pred*f) post-division en [0,85; 1,15]
HL_H = 6.0               # semivida (meses) del factor en meses futuros
_OFF = ("off", "0", "false", "no", "apagado")

AVISO_TPL = ("Los meses de {desde} a {hasta} se ajustaron con su propia demanda real (re-anclaje de nivel desde "
             "{quiebre}); no son un pronostico independiente. Solo los meses sin demanda real son pronostico. "
             "El pronostico del modelo sin esta correccion esta en valores_pronostico_crudos.")


def enabled(model_id) -> bool:
    """Por defecto encendido solo para id 4; ``CLIMA_NIVEL_VENTANA=off`` (rollback) lo apaga."""
    if os.getenv("CLIMA_NIVEL_VENTANA", "").strip().lower() in _OFF:
        return False
    try:
        return int(model_id) in MODEL_IDS
    except (TypeError, ValueError):
        return False


def detect_break(r: pd.Series) -> Optional[dict]:
    """Quiebre de nivel en los residuos ``r`` (indexados por mes, ordenados). ``None`` si no es claro."""
    v = r.to_numpy(dtype=float)
    n = len(v)
    if n < MIN_OBS:
        return None
    sse1 = float(np.sum((v - v.mean()) ** 2))
    best = None
    for k in range(MIN_SIDE, n - MIN_SIDE + 1):
        a, b = v[:k], v[k:]
        sse2 = float(np.sum((a - a.mean()) ** 2) + np.sum((b - b.mean()) ** 2))
        if best is None or sse2 < best[1]:
            best = (k, sse2, float(a.mean()), float(b.mean()))
    if best is None:
        return None
    k, sse2, mu_a, mu_b = best
    gain = 1.0 - sse2 / sse1 if sse1 > 1e-12 else 0.0
    return {"k": k, "mu_pre": mu_a, "mu_post": mu_b, "gain": float(gain), "diff": mu_b - mu_a,
            "fecha": pd.Timestamp(r.index[k])}


def _info(activo: bool, motivo: Optional[str], **extra) -> dict:
    d = {"activo": bool(activo), "mes_quiebre": None, "factor": None, "motivo": motivo, "aviso": None}
    d.update(extra)
    return d


def compute(result_df: pd.DataFrame, factor_division: float = 1.0) -> tuple[pd.Series, dict]:
    """``(factor_por_fila, info)``. ``result_df``: columnas ``fecha``, ``prediccion_cruda``, ``valor_real``,
    ``post_division`` y (opcional) ``override_aplicado``. Factor 1 en toda fila sin ajuste."""
    one = pd.Series(1.0, index=result_df.index)
    fechas = pd.DatetimeIndex(pd.to_datetime(result_df["fecha"])).to_period("M").to_timestamp()
    pred = pd.to_numeric(result_df["prediccion_cruda"], errors="coerce").to_numpy(dtype=float)
    real = pd.to_numeric(result_df["valor_real"], errors="coerce").to_numpy(dtype=float)
    post = result_df["post_division"].fillna(False).astype(bool).to_numpy() if "post_division" in result_df \
        else np.zeros(len(result_df), bool)
    ovr = result_df["override_aplicado"].fillna(False).astype(bool).to_numpy() if "override_aplicado" in result_df \
        else np.zeros(len(result_df), bool)
    f_div = float(factor_division)
    post_idx = np.flatnonzero(post)
    div_extra = {"factor_division": f_div,
                 "primer_mes_post_division": f"{fechas[post_idx].min():%Y-%m}" if len(post_idx) else None}

    excl = _excluded(fechas, covid_exclusions())
    pred_front = np.where(post, pred * f_div, pred)
    ok = np.isfinite(real) & (real > 0) & np.isfinite(pred_front) & (pred_front > 0) & ~ovr & ~excl
    if int(ok.sum()) < MIN_OBS:
        return one, _info(False, f"menos de {MIN_OBS} meses con demanda real utilizables en la ventana "
                                 f"({int(ok.sum())}); sin ajuste", meses_observados=int(ok.sum()), **div_extra)
    # Coherencia de la configuracion de division: en meses post-division observados, real/(pred*factor_division)
    # debe rondar 1 (mediana dentro de +-DIV_TOL). Si no, el % de division configurado probablemente no corresponde
    # a los datos (p. ej. ~0,69 con factor 1, o ~1,43 con 0,7): el escalon de escala se confundiria con un quiebre.
    post_ok = ok & post
    if post_ok.any():
        q = float(np.median(real[post_ok] / pred_front[post_ok]))
        if abs(q - 1.0) > DIV_TOL:
            aviso_div = (f"Posible descuadre de la configuracion de division de mercado: en los meses posteriores a la "
                         f"division el real es {q:.2f} veces el pronostico (escala del front) con factor_division="
                         f"{f_div:g}; se esperaba ~1. Revise el porcentaje de division. No se aplico el ajuste de nivel.")
            return one, _info(False, "descuadre de la configuracion de division; sin ajuste",
                              meses_observados=int(ok.sum()), cociente_post_division=q, aviso_division=aviso_div,
                              **div_extra)
    r = pd.Series(np.log(real[ok] / pred_front[ok]), index=fechas[ok]).sort_index()
    br = detect_break(r)
    if br is None:
        return one, _info(False, "sin quiebre de nivel evaluable", meses_observados=int(ok.sum()), **div_extra)
    base = {**div_extra, "meses_observados": int(ok.sum()), "nivel_pre_pct": (np.exp(br["mu_pre"]) - 1) * 100,
            "nivel_post_pct": (np.exp(br["mu_post"]) - 1) * 100, "reduccion_sse": br["gain"]}
    if abs(br["diff"]) < MIN_DIFF or br["gain"] < MIN_SSE_GAIN:
        return one, _info(False, "no hay quiebre claro (diferencia de nivel o reduccion del error insuficientes); "
                                 "sin ajuste", **base)
    q = br["fecha"]
    # Con un % de division distinto de 1 el escalon de la division (real en otra escala) podria confundirse con un
    # quiebre de nivel: si el quiebre cae justo en la frontera pre/post-division, no se ajusta.
    if abs(f_div - 1.0) > 1e-9:
        post_by_month = pd.Series(post[ok], index=fechas[ok]).sort_index()
        if bool(post_by_month[post_by_month.index >= q].all()) and not bool(post_by_month[post_by_month.index < q].any()):
            return one, _info(False, "el quiebre coincide con la frontera de la division de mercado (posible efecto "
                                     "del porcentaje de division, no de la demanda); sin ajuste", **base)
    r_post = r[r.index >= q]
    n_post = len(r_post)
    c = float(np.clip(float(r_post.mean()) * n_post / (n_post + 1.0), -CAP, CAP))
    capped = bool(abs(float(r_post.mean()) * n_post / (n_post + 1.0)) > CAP + 1e-12)
    last_obs = r.index.max()
    h = ((fechas.year - last_obs.year) * 12 + fechas.month - last_obs.month).to_numpy(dtype=float)
    decay = np.where(h <= 0, 1.0, 0.5 ** (np.maximum(h - 1.0, 0.0) / HL_H))
    f = np.where(fechas >= q, np.exp(c * decay), 1.0)
    f = np.where(ovr, 1.0, f)  # un mes con override manual conserva su valor
    factor = pd.Series(f, index=result_df.index)
    obs_dates = fechas[ok]
    hasta = obs_dates.max()
    aviso = AVISO_TPL.format(desde=f"{q:%Y-%m}", hasta=f"{hasta:%Y-%m}", quiebre=f"{q:%Y-%m}")
    fut = f[(fechas > last_obs)]
    info = _info(True, None, **base)
    info.update({"mes_quiebre": f"{q:%Y-%m}", "factor": float(np.exp(c)), "factor_acotado": capped,
                 "factor_ultimo_mes": float(f[np.argmax(fechas.to_numpy())]),
                 "factor_primer_mes_futuro": float(fut[np.argmin(fechas[fechas > last_obs].to_numpy())])
                 if len(fut) else None,
                 "meses_desde_quiebre": int(n_post), "aviso": aviso})
    return factor, info
