"""Reentrenamiento por tenant con promoción segura (champion / challenger) y ranking de "mejor modelo".

Modelos: 1 Random Forest, 2 XGBoost, 3 SARIMAX (con pesos: se reentrenan y versionan en
:mod:`api.services.model_registry`) y 4 Clima + ONI v3 (sin pesos: solo se evalúa y rankea).

Evaluación (ver ``docs/work/12_reentrenamiento/ml/PLAN.md``):

* Historia = ``load_clean_history_session`` (misma limpieza que la inferencia). Se entrena con ``serie`` (con meses
  imputados) y se evalúa contra ``reales`` (sin imputados), excluyendo COVID y los meses post-quiebre de mercado.
* Walk-forward reciente: los últimos :data:`EVAL_ORIGINS` orígenes mensuales con horizonte :data:`EVAL_HORIZON`,
  sobre exactamente los mismos puntos para todos los modelos (soporte común). Métricas crudas, sin tope.
* Champion = "como se sirve": artefacto congelado. Es optimista en orígenes <= su ``entrenado_hasta`` (ya vio esos
  datos), lo que hace la regla de promoción conservadora. Challenger = misma configuración que el champion
  reentrenada en cada origen con la historia disponible a ese origen (ventana expansiva, sin fuga).
* Promueve solo si ``mape_ch < mape_champ * (1 - margen)`` y ``|sesgo_ch| <= |sesgo_champ| + 1`` pp.
* Ranking ``mejor_modelo`` (base común y honesta, ver ``RANKING_BASE``): los 4 modelos se evalúan SIEMPRE con la
  configuración vigente reajustada en cada origen con la historia disponible a ese origen (ids 1-3: igual que el
  challenger, que tras una promoción es el champion; id 4: ya es por origen) sobre el mismo soporte común. Así el
  champion congelado no recibe ventaja por haber visto esos meses y el ranking no cambia al promover. Menor MAPE h1-12;
  empate (< 0.1 pp) -> menor ``|sesgo|``. El baseline naive+drift se reporta pero no es elegible. La regla de promoción
  (champion "como se sirve" vs challenger) no cambia.

Concurrencia: un job por tenant (hilo daemon); los ajustes pesados respetan ``RETRAIN_SEMAPHORE`` (2 a la vez en
todo el proceso). Estado de jobs en ``<tenant>/jobs.json``. Nunca se persiste ni se devuelve ``database_url``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from api.services import forecast_rfxgb, forecast_sarimax
from api.services.demand_config_service import DemandConfigService
from api.services.forecast_cache import RETRAIN_SEMAPHORE
from api.services.forecast_history import division_from_config, load_clean_history_session
from api.services.model_registry import (
    ALL_MODELS,
    RETRAINABLE,
    TenantRegistry,
    atomic_write_json,
    now_iso,
    tenant_lock,
)
from training.common import walkforward as wf

logger = logging.getLogger(__name__)

MODEL_NAMES = {1: "Random Forest", 2: "XGBoost", 3: "SARIMAX", 4: "Clima + ONI v3"}
CRITERIO = "mape_wf_h1_12"
#: Marca de las métricas guardadas con la base común del ranking (re-ajuste por origen, mismo soporte).
RANKING_BASE = "refit_por_origen"
BASELINE_NAME = "naive+drift"

EVAL_HORIZON = 12
#: Orígenes mensuales recientes del walk-forward (acotado para que el job termine en pocos minutos).
EVAL_ORIGINS = int(os.getenv("RETRAIN_EVAL_ORIGINS", "12"))
#: Puntos (origen, h) evaluables mínimos para decidir una promoción.
MIN_EVAL_POINTS = 6
#: Núcleos por ajuste del challenger (el worker atiende también las peticiones de forecast).
CHALLENGER_N_JOBS = 2
#: Diferencia de MAPE (pp) bajo la cual dos modelos empatan en el ranking.
TIE_PP = 0.1
#: Máx. de |sesgo| (pp) que el challenger puede empeorar frente al champion.
BIAS_SLACK_PP = 1.0
MAX_JOBS_KEPT = 50

CLIMATE_DIR = Path(__file__).resolve().parents[1] / "models" / "climate_model"
CLIMATE_DATASET = Path(__file__).resolve().parents[2] / "training" / "forecast_climate" / "artifacts" / "dataset_mensual.csv"

_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+")


class RetrainError(Exception):
    """Error de negocio del reentrenamiento (mensaje seguro para el cliente)."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class ActiveJobError(RetrainError):
    def __init__(self, job_id: str):
        super().__init__("Ya hay un reentrenamiento en curso para esta empresa.", 409)
        self.job_id = job_id


_REDACT_RES = (
    # claves de cadenas de conexión: host=..., user=..., port=..., dbname=...
    (re.compile(r"(?i)\b(host|hostaddr|user|username|password|port|dbname|database)\s*=\s*\S+"), r"\1=<oculto>"),
    # texto de psycopg2/libpq: server at "x", host "x", user "x", role "x", database "x", socket "x", host name "x"
    (re.compile(r"(?i)\b(server at|server on socket|host name|host|user|role|database|socket)\s+[\"'][^\"']*[\"']"),
     r'\1 "<oculto>"'),
    (re.compile(r"(?i)\bport\s+\d+"), "port <oculto>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<ip>"),
    (re.compile(r"[\w.%+-]+@[\w.-]+"), "<oculto>"),
)
DB_ERROR_MESSAGE = "No se pudo acceder a la base de datos de la empresa."


def sanitize(msg: object) -> str:
    """Quita de un mensaje de error las URLs (``database_url`` incluye usuario y clave) y los datos de conexión
    (host, usuario, puerto, nombre de la BD, IPs)."""
    out = _URL_RE.sub("<url>", str(msg))
    for rx, rep in _REDACT_RES:
        out = rx.sub(rep, out)
    return out[:500]


def _is_db_error(exc: BaseException) -> bool:
    try:
        from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError, SQLAlchemyError

        if isinstance(exc, (DBAPIError, OperationalError, InterfaceError, SQLAlchemyError)):
            return True
    except Exception:  # noqa: BLE001
        pass
    mod = type(exc).__module__ or ""
    return mod.startswith(("psycopg2", "psycopg", "sqlalchemy.exc"))


def safe_error(exc: BaseException, fallback: Optional[str] = None) -> str:
    """Mensaje de error apto para el cliente: genérico para fallos de BD (el detalle solo va al log del servidor),
    y ``sanitize`` para el resto."""
    if isinstance(exc, RetrainError):
        return sanitize(exc)
    if _is_db_error(exc) or (exc.__cause__ is not None and _is_db_error(exc.__cause__)):
        return DB_ERROR_MESSAGE
    return sanitize(fallback if fallback is not None else exc)


def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, 4) if np.isfinite(v) else None


# --------------------------------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------------------------------
@dataclass
class Dataset:
    serie: pd.Series
    reales: pd.Series
    exclusions: list
    division: object

    @property
    def ultimo_mes(self) -> pd.Timestamp:
        return self.serie.index.max()


def load_dataset(db: Session) -> Dataset:
    division = division_from_config(DemandConfigService().get_config(db))
    hist = load_clean_history_session(db, division)
    if hist.serie.empty:
        raise RetrainError("No hay historia de demanda utilizable para evaluar los modelos.", 422)
    return Dataset(hist.serie, hist.reales, wf.default_exclusions(division), division)


def eval_origins(serie: pd.Series, n: Optional[int] = None) -> list:
    """Últimos ``n`` (por defecto :data:`EVAL_ORIGINS`) orígenes mensuales (el último es el mes anterior al último
    dato) presentes en la serie."""
    n = int(n or EVAL_ORIGINS)
    last = serie.index.max()
    rng = pd.date_range(end=last - pd.offsets.MonthBegin(1), periods=n, freq="MS")
    return [o for o in rng if o in serie.index]


# --------------------------------------------------------------------------------------------------
# Predictores (contrato del harness: fn(train, horizon) -> valores)
# --------------------------------------------------------------------------------------------------
def _climate_spec():
    from training.forecast_climate import clima_v3

    info = json.loads((CLIMATE_DIR / "climate_v3.json").read_text(encoding="utf-8"))
    return clima_v3, clima_v3.spec_from_dict(info["spec"])


def climate_frame(serie: pd.Series) -> pd.DataFrame:
    """Historia para id 4: demanda del tenant + ONI del dataset incluido (el ONI no depende de la empresa)."""
    oni = pd.read_csv(CLIMATE_DATASET, usecols=["year", "month", "oni_actual"])
    oni_s = pd.Series(oni["oni_actual"].to_numpy(float),
                      index=pd.DatetimeIndex(pd.to_datetime(dict(year=oni["year"], month=oni["month"], day=1))))
    df = pd.DataFrame({"demand_value": serie.astype(float)})
    df["oni_actual"] = oni_s.reindex(df.index)
    df = df.dropna()
    df.insert(0, "month", df.index.month)
    df.insert(0, "year", df.index.year)
    return df.reset_index(drop=True)


def climate_predictor(serie: pd.Series) -> Callable:
    mod, spec = _climate_spec()
    frame = climate_frame(serie)
    key = frame["year"] * 12 + frame["month"]

    def fn(train: pd.Series, horizon: int):
        origin = pd.Timestamp(train.attrs["origen"])
        h = frame[key <= origin.year * 12 + origin.month]
        k = (h["year"] * 12 + h["month"]).to_numpy()
        # sin ONI/serie contigua hasta el origen el modelo no se puede evaluar en ese origen: NaN (se excluye
        # de la comparación por soporte común, igual para todos los modelos)
        if len(h) < mod.MIN_HISTORY_MONTHS or k[-1] != origin.year * 12 + origin.month:
            return np.full(horizon, np.nan)
        cut = len(k) - 1
        while cut > 0 and k[cut] - k[cut - 1] == 1:
            cut -= 1
        h = h.iloc[cut:]
        if len(h) < mod.MIN_HISTORY_MONTHS:
            return np.full(horizon, np.nan)
        return mod.predict_v3(h.reset_index(drop=True), horizon, spec).to_numpy()

    return fn


def _rf_params(art: dict, n_jobs: int = CHALLENGER_N_JOBS) -> dict:
    params = dict(art.get("params") or {})
    params["n_jobs"] = n_jobs
    return params


def rfxgb_cfg(art: dict, n_jobs: Optional[int] = CHALLENGER_N_JOBS) -> dict:
    return {
        "offset": art["offset"],
        "params": _rf_params(art, n_jobs) if n_jobs else dict(art.get("params") or {}),
        "h_train": int(art.get("h_train", 36)),
        "exclude_targets": [tuple(x) for x in art.get("exclude_targets", [])],
    }


def champion_predictor(model_id: int, art, serie: pd.Series) -> Callable:
    """Pronosticador del champion tal como se sirve (artefacto congelado)."""
    if model_id in (1, 2):
        return lambda train, h: forecast_rfxgb.predict_from_artifact(art, train, h)
    if model_id == 3:
        def fn(train, h):
            origin = pd.Timestamp(train.attrs["origen"])
            df = forecast_sarimax.predict_monthly(
                train, origin + pd.offsets.MonthBegin(1), origin + pd.offsets.MonthBegin(h), artifact=art, refit=False)
            return pd.Series(df["prediccion"].to_numpy(float), index=pd.DatetimeIndex(df["fecha"]))
        return fn
    if model_id == 4:
        return climate_predictor(serie)
    raise ValueError(f"modelo desconocido: {model_id}")


def challenger_predictor(model_id: int, art) -> Callable:
    """Misma configuración que el champion, reajustada con la historia disponible en cada origen."""
    if model_id in (1, 2):
        cfg = rfxgb_cfg(art)

        def fn(train, h):
            with RETRAIN_SEMAPHORE:
                new = forecast_rfxgb.fit_model(train, model_id, cfg)
            return forecast_rfxgb.predict_from_artifact(new, train, h)
        return fn
    if model_id == 3:
        specs = art.specs()

        def fn(train, h):
            preds = []
            for spec in specs:
                with RETRAIN_SEMAPHORE:
                    preds.append(forecast_sarimax.fit_predict(train, h, spec))
            return forecast_sarimax.combine(preds, art.weights) if len(preds) > 1 else preds[0]
        return fn
    raise ValueError(f"el modelo {model_id} no se reentrena")


def fit_final(model_id: int, art, serie: pd.Series):
    """Ajusta el challenger final con toda la historia. Devuelve ``(writer(dir), entrenado_hasta)``."""
    last = f"{serie.index.max():%Y-%m}"
    if model_id in (1, 2):
        with RETRAIN_SEMAPHORE:
            new = forecast_rfxgb.fit_model(serie, model_id, rfxgb_cfg(art))
        new["params"] = dict(art.get("params") or {})  # sin n_jobs de reentrenamiento
        new["reentrenado"] = now_iso()

        def write(d: Path):
            import joblib

            joblib.dump(new, d / forecast_rfxgb.ARTIFACT_FILE)
            meta = {k: v for k, v in new.items() if k != "estimator"}
            (d / forecast_rfxgb.METADATA_FILE).write_text(
                json.dumps(meta, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
        return write, last
    if model_id == 3:
        comps = []
        for spec in art.specs():
            with RETRAIN_SEMAPHORE:
                res = forecast_sarimax.fit_spec(serie, spec)
            comps.append({"spec": spec.to_dict(), "params": [float(x) for x in res.params],
                          "param_names": list(getattr(res.model, "param_names", [])), "aic": float(res.aic)})
        meta = dict(art.metadata or {})
        meta.pop("metricas_walkforward", None)
        meta.pop("nota_metricas", None)
        meta.update({"creado": now_iso(), "reentrenado": True,
                     "datos": "historia limpia de la base de la empresa (reentrenamiento automático)"})
        new = forecast_sarimax.Artifact(components=comps, weights=list(art.weights), train_end=last, metadata=meta)

        def write(d: Path):
            new.save(d / forecast_sarimax.ARTIFACT_FILE)
        return write, last
    raise ValueError(f"el modelo {model_id} no se reentrena")


def load_champion(model_id: int, tenant_id: Optional[str]):
    """Artefacto vigente (champion del tenant o el incluido); ``None`` para id 4 (no tiene pesos)."""
    if model_id in (1, 2):
        return forecast_rfxgb.load_artifact(model_id, tenant_id=tenant_id)
    if model_id == 3:
        return forecast_sarimax.load_artifact(tenant_id=tenant_id)
    return None


def trained_until(model_id: int, art) -> Optional[str]:
    if model_id in (1, 2):
        return art.get("train_last_month")
    if model_id == 3:
        return art.train_end
    return None


# --------------------------------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------------------------------
def run_wf(fn: Callable, ds: Dataset, origins: list, name: str, horizon: int = EVAL_HORIZON) -> pd.DataFrame:
    return wf.walk_forward(fn, ds.serie, origins, horizon, ds.reales, name, min_train_months=24)


def summarize_models(results: dict, ds: Dataset) -> dict:
    """``{nombre: {"mape","mape_h1_12","sesgo","n"}}`` sobre el soporte común de todos los resultados."""
    frames = [r for r in results.values() if len(r)]
    if not frames:
        return {}
    summ = wf.summarize(pd.concat(frames, ignore_index=True), ds.exclusions, common_support=True).set_index("modelo")
    out = {}
    for name in results:
        if name not in summ.index:
            continue
        r = summ.loc[name]
        out[name] = {"mape": _num(r["mape"]), "mape_h1_12": _num(r.get("mape_h1_12")), "sesgo": _num(r["sesgo"]),
                     "n": int(r["n"]), "evaluado_en": now_iso(), "base": RANKING_BASE}
    return out


def decide(champ: dict, chall: dict, margen: float) -> tuple[str, str]:
    """``(decision, razon)`` para el par de métricas. Decisión: promovido | descartado | sin_cambio."""
    mc, mh = champ.get("mape"), chall.get("mape")
    if mc is None or mh is None or min(champ.get("n", 0), chall.get("n", 0)) < MIN_EVAL_POINTS:
        return "sin_cambio", f"Datos insuficientes para comparar (se requieren >= {MIN_EVAL_POINTS} puntos evaluables)."
    sc, sh = abs(champ.get("sesgo") or 0.0), abs(chall.get("sesgo") or 0.0)
    if mh < mc * (1 - margen):
        if sh <= sc + BIAS_SLACK_PP:
            return "promovido", f"MAPE {mh:.2f}% < {mc:.2f}% del champion (margen exigido {margen * 100:.0f}%)."
        return "descartado", f"Mejora el MAPE ({mh:.2f}% vs {mc:.2f}%) pero empeora el sesgo ({sh:.2f} vs {sc:.2f} pp)."
    if mh >= mc:
        return "descartado", f"El challenger no mejora: MAPE {mh:.2f}% vs {mc:.2f}% del champion."
    return "sin_cambio", f"Mejora marginal ({mh:.2f}% vs {mc:.2f}%), menor al margen de {margen * 100:.0f}%."


def rank_models(metrics: dict) -> Optional[int]:
    """Id con menor MAPE h1-12; empate (< TIE_PP) -> menor |sesgo|. ``metrics``: ``{id: {mape_h1_12|mape, sesgo}}``."""
    cands = []
    for mid, m in metrics.items():
        mape = (m or {}).get("mape_h1_12")
        mape = (m or {}).get("mape") if mape is None else mape
        if mape is not None:
            cands.append((int(mid), float(mape), abs((m or {}).get("sesgo") or 0.0)))
    if not cands:
        return None
    best_mape = min(c[1] for c in cands)
    tied = [c for c in cands if c[1] - best_mape < TIE_PP]
    return min(tied, key=lambda c: (c[2], c[1], c[0]))[0]


def fallback_metrics(model_id: int) -> Optional[dict]:
    """Métricas del artefacto incluido (histórico de selección) hasta que haya una evaluación reciente."""
    try:
        if model_id in (1, 2):
            meta = json.loads((forecast_rfxgb.MODEL_DIRS[model_id] / forecast_rfxgb.METADATA_FILE).read_text("utf-8"))
            m = meta.get("metricas_walkforward") or {}
            return {"mape": _num(m.get("mape")), "mape_h1_12": _num(m.get("mape_h1_12")), "sesgo": _num(m.get("sesgo"))}
        if model_id == 3:
            m = forecast_sarimax.load_artifact().metadata.get("metricas_walkforward") or {}
            return {"mape": _num(m.get("seleccion_mape")), "mape_h1_12": _num(m.get("seleccion_mape_h1_12")), "sesgo": None}
        if model_id == 4:
            info = json.loads((CLIMATE_DIR / "climate_v3.json").read_text("utf-8"))
            m = (info.get("metricas_walkforward") or {}).get("monthly") or {}
            return {"mape": _num(m.get("mape")), "mape_h1_12": _num(m.get("mape_h1_12")), "sesgo": _num(m.get("sesgo"))}
    except Exception:  # noqa: BLE001
        return None
    return None


# --------------------------------------------------------------------------------------------------
# Estado (no toca la base de datos)
# --------------------------------------------------------------------------------------------------
_ACTIVE: dict = {}  # tenant_id -> job_id
_ACTIVE_LOCK = threading.Lock()


def active_job(tenant_id: str) -> Optional[str]:
    with _ACTIVE_LOCK:
        return _ACTIVE.get(tenant_id)


def _incluido_info(model_id: int) -> dict:
    if model_id in (1, 2):
        meta = {}
        try:
            meta = json.loads((forecast_rfxgb.MODEL_DIRS[model_id] / forecast_rfxgb.METADATA_FILE).read_text("utf-8"))
        except Exception:  # noqa: BLE001
            pass
        return {"entrenado_hasta": meta.get("train_last_month"), "fecha": meta.get("entrenado")}
    if model_id == 3:
        try:
            art = forecast_sarimax.load_artifact()
            return {"entrenado_hasta": art.train_end, "fecha": (art.metadata or {}).get("creado")}
        except Exception:  # noqa: BLE001
            return {}
    try:
        info = json.loads((CLIMATE_DIR / "climate_v3.json").read_text("utf-8"))
        return {"entrenado_hasta": info.get("ultimo_mes_historico"), "fecha": info.get("fecha_entrenamiento")}
    except Exception:  # noqa: BLE001
        return {}


def compute_ranking(data: dict) -> tuple[Optional[int], dict, str]:
    """``(mejor_modelo, metricas_por_id, base)`` a partir del registry. Única fuente del ranking (``execute`` y
    ``build_status`` la comparten, así ``job.mejor_modelo == status.mejor_modelo``).

    ``base = "reciente"``: los 4 modelos tienen métricas con la base común (:data:`RANKING_BASE`). Si falta alguno
    (antes del primer reentreno, o un modelo falló) no se mezclan ventanas: todos usan la selección histórica del
    artefacto incluido (``base = "historico"``)."""
    stored = {}
    for mid in ALL_MODELS:
        m = (data["models"].get(str(mid)) or {}).get("metricas")
        stored[mid] = m if m and m.get("base") == RANKING_BASE and (m.get("mape") is not None or m.get("mape_h1_12") is not None) else None
    if all(stored.values()):
        metrics, base = stored, "reciente"
    else:
        metrics, base = {mid: (fallback_metrics(mid) or {}) for mid in ALL_MODELS}, "historico"
    elegibles = {mid: m for mid, m in metrics.items() if m.get("mape") is not None or m.get("mape_h1_12") is not None}
    return rank_models(elegibles), metrics, base


def build_status(tenant_id: str) -> dict:
    reg = TenantRegistry(tenant_id)
    data = reg.read()
    mejor, metrics_by_id, base_rank = compute_ranking(data)
    modelos = []
    for mid in ALL_MODELS:
        entry = data["models"].get(str(mid)) or {}
        champion = entry.get("champion") if mid in RETRAINABLE else None
        met = metrics_by_id.get(mid) or {}
        inc = _incluido_info(mid)
        rec = next((v for v in entry.get("versions", []) if v["version"] == champion), None) if champion else None
        versiones = []
        if mid in RETRAINABLE:
            versiones = [{"version": v["version"], "fecha": v.get("fecha"), "mape": v.get("mape"),
                          "champion": v["version"] == champion} for v in entry.get("versions", [])]
            incl_met = next((p.get("metricas") for p in reversed(entry.get("previous", [])) if p["version"] is None), None)
            versiones.append({"version": "incluido", "fecha": inc.get("fecha"),
                              "mape": (incl_met or (fallback_metrics(mid) if not champion else {}) or {}).get("mape"),
                              "champion": champion is None})
        else:
            versiones = [{"version": "v3", "fecha": inc.get("fecha"), "mape": met.get("mape"), "champion": True}]
        modelos.append({
            "id": mid, "nombre": MODEL_NAMES[mid],
            "version": champion or ("v3" if mid == 4 else "incluido"),
            "origen": "tenant" if champion else "incluido",
            "entrenado_hasta": (rec or {}).get("entrenado_hasta") if champion else inc.get("entrenado_hasta"),
            "fecha_entrenamiento": (rec or {}).get("fecha") if champion else inc.get("fecha"),
            "mape": met.get("mape"), "mape_h1_12": met.get("mape_h1_12"), "sesgo": met.get("sesgo"),
            "elegible": met.get("mape") is not None or met.get("mape_h1_12") is not None,
            "es_mejor": mid == mejor, "promovible": mid in RETRAINABLE, "versiones": versiones,
        })
    base = data.get("baseline") or {}
    return {
        "tenant_id": tenant_id, "mejor_modelo": mejor, "criterio": CRITERIO, "base_ranking": base_rank,
        "ultimo_entreno": data.get("ultimo_entreno"), "job_activo": active_job(tenant_id),
        "modelos": modelos, "baseline": {"nombre": BASELINE_NAME, "mape": base.get("mape")},
    }


# --------------------------------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------------------------------
def recent_error(model_id: int, art, ds: Dataset, meses: int) -> Optional[dict]:
    """Error de los últimos ``meses`` meses con el champion servido, pronosticando desde el origen ``último - meses``."""
    last = ds.ultimo_mes
    origin = last - pd.DateOffset(months=meses)
    if origin not in ds.serie.index:
        return None
    fn = champion_predictor(model_id, art, ds.serie)
    res = wf.walk_forward(fn, ds.serie, [origin], meses, ds.reales, f"m{model_id}", min_train_months=24)
    ev = wf.evaluable(res, ds.exclusions, common_support=False)
    if ev.empty:
        return None
    return {"mape": _num(ev["err_pct"].abs().mean()), "sesgo": _num(ev["err_pct"].mean()), "n": int(len(ev))}


#: Razones "persistentes" que el enfriamiento suprime (un mes nuevo de datos, ``nuevo_mes_txf``, nunca se suprime).
COOLDOWN_CODES = ("mape_alto", "degradacion")


def cooldown_state(data: dict, cfg: dict, now: Optional[datetime] = None) -> dict:
    """Enfriamiento del trigger automático: activo si la última corrida terminó sin promover nada (todos los modelos
    en ``sin_cambio``/``descartado``) hace menos de ``cooldown_dias``. ``cooldown_dias = 0`` lo desactiva."""
    dias = int(cfg.get("cooldown_dias") or 0)
    last = data.get("ultima_corrida") or {}
    out = {"activo": False, "dias": dias, "hasta": None}
    if dias <= 0 or not last.get("sin_mejora") or not last.get("fecha"):
        return out
    try:
        fin = datetime.strptime(last["fecha"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) + timedelta(days=dias)
    except ValueError:
        return out
    out["hasta"] = fin.strftime("%Y-%m-%dT%H:%M:%SZ")
    out["activo"] = (now or datetime.now(timezone.utc)) < fin
    return out


def check(db: Session, tenant_id: str) -> dict:
    reg = TenantRegistry(tenant_id)
    data = reg.read()
    cfg = data["config"]
    meses = int(cfg["meses_monitoreo"])
    umbral = float(cfg["umbral_mape"])
    modelos = [m for m in cfg["modelos"] if m in ALL_MODELS]
    ds = load_dataset(db)
    razones, recientes = [], []
    entrenados = []
    for mid in modelos:
        try:
            art = load_champion(mid, tenant_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("check: no se pudo cargar el modelo %s (%s)", mid, type(exc).__name__)
            continue
        if mid in RETRAINABLE:
            tu = trained_until(mid, art)
            if tu:
                entrenados.append(tu)
        try:
            err = recent_error(mid, art, ds, meses)
        except Exception as exc:  # noqa: BLE001
            logger.warning("check: error reciente del modelo %s no calculable (%s)", mid, type(exc).__name__)
            err = None
        recientes.append({"id": mid, "mape_ult_meses": (err or {}).get("mape"), "meses": (err or {}).get("n", 0)})
        if not err:
            continue
        ref = ((data["models"].get(str(mid)) or {}).get("metricas") or fallback_metrics(mid) or {})
        ref_mape = ref.get("mape_h1_12") if ref.get("mape_h1_12") is not None else ref.get("mape")
        if err["mape"] is not None and err["mape"] > umbral:
            razones.append({"codigo": "mape_alto",
                            "detalle": f"{MODEL_NAMES[mid]}: MAPE de los últimos {meses} meses {err['mape']:.2f}% > umbral {umbral:.1f}%."})
        elif err["mape"] is not None and ref_mape and err["mape"] > ref_mape * 1.25 and err["mape"] - ref_mape > 1.0:
            razones.append({"codigo": "degradacion",
                            "detalle": f"{MODEL_NAMES[mid]}: MAPE reciente {err['mape']:.2f}% vs {ref_mape:.2f}% de referencia."})
    ultimo = f"{ds.ultimo_mes:%Y-%m}"
    ref_mes = data.get("datos_hasta") or (min(entrenados) if entrenados else None)
    if ref_mes and ultimo > ref_mes:
        razones.append({"codigo": "nuevo_mes_txf",
                        "detalle": f"Hay datos definitivos hasta {ultimo}; la última evaluación/entrenamiento llegó a {ref_mes}."})
    cooldown = cooldown_state(data, cfg)
    if cooldown["activo"]:
        persistentes = [r for r in razones if r["codigo"] in COOLDOWN_CODES]
        if persistentes:
            razones = [r for r in razones if r["codigo"] not in COOLDOWN_CODES]
            razones.append({"codigo": "cooldown",
                            "detalle": f"Enfriamiento activo hasta {cooldown['hasta']}: la última corrida no encontró mejoras; "
                                       f"no se reentrena de nuevo solo porque el MAPE siga alto."})
    return {"should_retrain": any(r["codigo"] != "cooldown" for r in razones), "razones": razones,
            "metricas_recientes": recientes, "evaluado_en": now_iso(), "cooldown": cooldown}


# --------------------------------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------------------------------
def _read_jobs(reg: TenantRegistry) -> dict:
    try:
        data = json.loads(reg.jobs_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_job(reg: TenantRegistry, job: dict) -> None:
    with tenant_lock(reg.tenant_id):
        jobs = _read_jobs(reg)
        jobs[job["job_id"]] = job
        if len(jobs) > MAX_JOBS_KEPT:
            ordered = sorted(jobs.values(), key=lambda j: j.get("inicio") or "")
            for old in ordered[: len(jobs) - MAX_JOBS_KEPT]:
                jobs.pop(old["job_id"], None)
        atomic_write_json(reg.jobs_path, jobs)


def get_job(tenant_id: str, job_id: str) -> Optional[dict]:
    reg = TenantRegistry(tenant_id)
    job = _read_jobs(reg).get(job_id)
    if job and job.get("estado") in ("en_cola", "corriendo") and active_job(tenant_id) != job_id:
        # Releer bajo el lock: el hilo pudo terminar (guarda "completado" y luego libera _ACTIVE) entre la lectura
        # y la comprobación; no se debe pisar un estado final con el snapshot viejo.
        with tenant_lock(tenant_id):
            job = _read_jobs(reg).get(job_id)
            if job and job.get("estado") in ("en_cola", "corriendo") and active_job(tenant_id) != job_id:
                job.update({"estado": "error", "error": "El job se interrumpió (el servicio se reinició).",
                            "fin": now_iso()})
                _save_job(reg, job)
    return job


def start_job(tenant_id: str, engine, *, modelos: Optional[list] = None, trigger: str = "manual",
              usuario: Optional[str] = None, force: bool = False) -> dict:
    """Lanza un job asíncrono (hilo). Lanza :class:`ActiveJobError` (409) si el tenant ya tiene uno activo."""
    reg = TenantRegistry(tenant_id)
    cfg = reg.get_config()
    sel = [int(m) for m in (modelos or cfg["modelos"]) if int(m) in ALL_MODELS]
    if not sel:
        raise RetrainError("Seleccione al menos un modelo válido (1, 2, 3 o 4).", 422)
    job_id = uuid.uuid4().hex[:12]
    with _ACTIVE_LOCK:
        if tenant_id in _ACTIVE:
            raise ActiveJobError(_ACTIVE[tenant_id])
        _ACTIVE[tenant_id] = job_id
    job = {"job_id": job_id, "estado": "en_cola", "progreso": 0, "paso": "En cola", "trigger": trigger,
           "usuario": usuario, "modelos": sel, "inicio": now_iso(), "fin": None, "error": None,
           "resultados": [], "mejor_modelo": None}
    snapshot = dict(job)  # el hilo muta ``job``; el llamador recibe el estado inicial
    try:
        _save_job(reg, job)
        threading.Thread(target=_run_job, args=(tenant_id, engine, job, force), name=f"retrain-{tenant_id}",
                         daemon=True).start()
    except Exception:
        with _ACTIVE_LOCK:
            _ACTIVE.pop(tenant_id, None)
        raise
    return snapshot


def _run_job(tenant_id: str, engine, job: dict, force: bool) -> None:
    reg = TenantRegistry(tenant_id)

    def update(progreso: int, paso: str, **extra) -> None:
        job.update({"progreso": int(progreso), "paso": paso, **extra})
        _save_job(reg, job)

    try:
        update(2, "Cargando historia de demanda", estado="corriendo")
        with Session(bind=engine) as db:
            ds = load_dataset(db)
            skip = None
            if job["trigger"] == "auto" and not force:
                chk = check(db, tenant_id)
                if not chk["should_retrain"]:
                    skip = "El monitoreo no encontró motivos para reentrenar."
        if skip:
            job["resultados"] = [{"id": m, "decision": "sin_cambio", "version_nueva": None, "mape_champion": None,
                                  "mape_challenger": None, "razon": skip} for m in job["modelos"]]
            update(100, "Sin cambios", estado="completado", fin=now_iso(),
                   mejor_modelo=compute_ranking(reg.read())[0])
            return
        outcome = execute(reg, ds, job["modelos"], progress=lambda p, s: update(p, s))
        job["resultados"] = outcome["resultados"]
        update(100, "Completado", estado="completado", fin=now_iso(), mejor_modelo=outcome["mejor_modelo"])
    except Exception as exc:  # noqa: BLE001 - el job siempre termina con estado final
        logger.exception("retrain %s falló", job["job_id"])
        job["error"] = safe_error(exc)
        update(job.get("progreso", 0), "Error", estado="error", fin=now_iso())
    finally:
        with _ACTIVE_LOCK:
            if _ACTIVE.get(tenant_id) == job["job_id"]:
                del _ACTIVE[tenant_id]


def execute(reg: TenantRegistry, ds: Dataset, modelos: list, progress: Optional[Callable] = None) -> dict:
    """Evalúa champion vs challenger por modelo, promueve si corresponde y recalcula el ranking.

    Síncrona (la llama el hilo del job y los tests). Devuelve ``{"resultados": [...], "mejor_modelo": id|None}``.
    """
    progress = progress or (lambda p, s: None)
    cfg = reg.get_config()
    margen = float(cfg["margen_promocion"])
    origins = eval_origins(ds.serie)
    if not origins:
        raise RetrainError("Historia insuficiente para el walk-forward reciente.", 422)
    resultados, honest = [], {}
    n = len(modelos)
    for i, mid in enumerate(modelos):
        base = 5 + int(85 * i / n)
        entry = {"id": mid, "decision": "error", "version_nueva": None, "mape_champion": None,
                 "mape_challenger": None, "razon": ""}
        try:
            progress(base, f"{MODEL_NAMES[mid]}: evaluando champion")
            art = load_champion(mid, reg.tenant_id)
            champ_res = run_wf(champion_predictor(mid, art, ds.serie), ds, origins, "champion")
            if mid not in RETRAINABLE:
                met = summarize_models({"champion": champ_res}, ds).get("champion")
                entry.update(decision="sin_cambio", mape_champion=(met or {}).get("mape"),
                             razon="Modelo sin pesos: solo se evalúa y se rankea.")
                honest[mid] = champ_res  # id 4 ya se evalúa por origen: es honesto
            else:
                progress(base + int(85 / n / 2), f"{MODEL_NAMES[mid]}: entrenando challenger")
                chall_res = run_wf(challenger_predictor(mid, art), ds, origins, "challenger")
                honest[mid] = chall_res  # config vigente reajustada por origen (= el champion tras promover)
                mets = summarize_models({"champion": champ_res, "challenger": chall_res}, ds)
                champ_m, chall_m = mets.get("champion"), mets.get("challenger")
                if not champ_m or not chall_m:
                    entry.update(decision="sin_cambio", razon="No hay puntos evaluables comunes para comparar.")
                else:
                    decision, razon = decide(champ_m, chall_m, margen)
                    entry.update(decision=decision, razon=razon, mape_champion=champ_m["mape"],
                                 mape_challenger=chall_m["mape"])
                    if decision == "promovido":
                        write, hasta = fit_final(mid, art, ds.serie)
                        version = reg.register_version(mid, write, metricas=chall_m, entrenado_hasta=hasta,
                                                       max_versiones=cfg["max_versiones"])
                        entry["version_nueva"] = version
        except Exception as exc:  # noqa: BLE001 - un modelo no debe tumbar a los demás
            logger.warning("retrain modelo %s: %s", mid, type(exc).__name__, exc_info=True)
            entry.update(decision="error", razon=safe_error(exc, f"{type(exc).__name__}: {exc}"))
        resultados.append(entry)

    # Base común del ranking: los modelos no incluidos en la corrida también se evalúan (solo lectura, sin promover)
    for mid in ALL_MODELS:
        if mid in honest or mid in modelos:
            continue
        try:
            progress(90, f"{MODEL_NAMES[mid]}: evaluando para el ranking")
            art = load_champion(mid, reg.tenant_id)
            fn = champion_predictor(mid, art, ds.serie) if mid not in RETRAINABLE else challenger_predictor(mid, art)
            honest[mid] = run_wf(fn, ds, origins, "challenger")
        except Exception as exc:  # noqa: BLE001
            logger.warning("retrain ranking modelo %s: %s", mid, type(exc).__name__, exc_info=True)

    progress(92, "Calculando ranking")
    mejor = None
    try:
        baseline_res = run_wf(wf.BASELINES[wf.BASELINE_DRIFT], ds, origins, "baseline")
        frames = {f"m{mid}": w.assign(modelo=f"m{mid}") for mid, w in honest.items()}
        frames["baseline"] = baseline_res
        sm = summarize_models(frames, ds)
        base_m = sm.get("baseline")
        for mid in honest:
            met = sm.get(f"m{mid}")
            if met:
                reg.set_metricas(mid, met) if mid in RETRAINABLE else _store_climate_metrics(reg, mid, met)
        mejor = compute_ranking(reg.read())[0]
        reg.set_summary(mejor_modelo=mejor, baseline={"nombre": BASELINE_NAME, "mape": (base_m or {}).get("mape"),
                                                       "evaluado_en": now_iso()})
    except Exception as exc:  # noqa: BLE001
        logger.warning("retrain ranking: %s", type(exc).__name__, exc_info=True)
    with reg.lock:
        data = reg.read()
        data["datos_hasta"] = f"{ds.ultimo_mes:%Y-%m}"
        data["ultimo_entreno"] = now_iso()
        data["ultima_corrida"] = {
            "fecha": now_iso(),
            "sin_mejora": bool(resultados) and all(r["decision"] in ("sin_cambio", "descartado") for r in resultados),
        }
        reg.write(data)
    return {"resultados": resultados, "mejor_modelo": mejor}


def _store_climate_metrics(reg: TenantRegistry, model_id: int, metricas: dict) -> None:
    with reg.lock:
        data = reg.read()
        reg.model_entry(data, model_id)["metricas"] = metricas
        reg.write(data)


# --------------------------------------------------------------------------------------------------
# rollback
# --------------------------------------------------------------------------------------------------
def rollback(tenant_id: str, modelo: int, version: Optional[str] = None) -> dict:
    if modelo not in RETRAINABLE:
        raise RetrainError("Solo los modelos 1, 2 y 3 tienen versiones para restaurar.", 422)
    if active_job(tenant_id):
        raise ActiveJobError(active_job(tenant_id))
    try:
        activa = TenantRegistry(tenant_id).rollback(modelo, version)
    except ValueError as exc:
        raise RetrainError(str(exc), 404 if "no existe" in str(exc) else 409)
    return {"ok": True, "modelo": modelo, "version_activa": activa or "incluido"}
