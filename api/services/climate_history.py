"""Historia del modelo id=4 (clima + ONI): demanda de la empresa + clima/ONI comunes a todas.

La demanda sale SIEMPRE de la base de la petición (``load_clean_history_session(...).serie``). De los CSV de
``training/forecast_climate/artifacts/`` solo se toman el clima y el ONI, que no dependen de la empresa. La usan
la inferencia (``forecast.py``) y la evaluación (``retrain_service.py``).

La demanda de esos CSV (el "mercado de referencia", con el que se ajustaron los pesos de v2) solo sirve para
medir la escala de la empresa frente a él (:func:`escala_vs_referencia`).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from training.forecast_climate import features as climate_features
from training.forecast_climate.build_clean_dataset import build_datasets, load_oni_noaa

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "training" / "forecast_climate" / "artifacts"
#: Meses solapados (los más recientes) con los que se mide la escala empresa / referencia.
MESES_ESCALA = 24

SIN_HISTORIA = (
    "No hay historia de demanda utilizable para el modelo climático (id=4) en la base de la empresa "
    "(se requieren meses completos y definitivos anteriores a la división de mercado)."
)


def reference_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(mensual, anual)`` incluidos en el repo (demanda del mercado de referencia + clima + ONI)."""
    return pd.read_csv(ARTIFACTS_DIR / "dataset_mensual.csv"), pd.read_csv(ARTIFACTS_DIR / "dataset_anual.csv")


def _monthly_series(frame: pd.DataFrame, column: str) -> pd.Series:
    idx = pd.DatetimeIndex(pd.to_datetime(dict(year=frame["year"], month=frame["month"], day=1)))
    return pd.Series(frame[column].to_numpy(float), index=idx)


def _oni_table(ref_monthly: pd.DataFrame, hasta: pd.Timestamp) -> pd.DataFrame:
    """ONI por mes hasta ``hasta``: observado (dataset y NOAA); si no está publicado, el proyectado del dataset y,
    más allá, ``project_oni_future`` desde el último observado (como ``build_clean_dataset``)."""
    observado = _monthly_series(ref_monthly[ref_monthly["oni_fuente"] == "observado"], "oni_actual")
    observado = observado.combine_first(_monthly_series(load_oni_noaa(), "oni_actual"))
    oni = observado.combine_first(_monthly_series(ref_monthly, "oni_actual"))
    last = observado.index.max()
    n = (hasta.year - last.year) * 12 + hasta.month - last.month
    if n > 0:
        hist = pd.DataFrame({"year": observado.index.year, "month": observado.index.month,
                             "oni_actual": observado.to_numpy()})
        proj = climate_features.project_oni_future(hist, n)
        oni = oni.combine_first(_monthly_series(proj, "oni_proyectado"))
    return pd.DataFrame({"year": oni.index.year, "month": oni.index.month, "oni_actual": oni.to_numpy()})


def climate_datasets(serie: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(mensual, anual)`` con el esquema de los CSV, pero con la demanda de ``serie`` (kWh, índice inicio de mes).

    Todo lo derivado de la demanda (participación, total anual, ``n_meses``) se recalcula. Los meses fuera del
    dataset incluido se conservan: ONI de NOAA o proyectado, y clima NaN."""
    serie = serie.dropna().sort_index().astype(float)
    if serie.empty:
        raise ValueError(SIN_HISTORIA)
    ref_monthly, ref_annual = reference_datasets()
    return build_datasets(serie, ref_monthly, ref_annual, _oni_table(ref_monthly, serie.index.max()))


def climate_frame(serie: pd.Series) -> pd.DataFrame:
    """Solo la parte mensual de :func:`climate_datasets`."""
    return climate_datasets(serie)[0]


def tramo_contiguo(frame: pd.DataFrame) -> pd.DataFrame:
    """Último tramo de meses consecutivos de ``frame`` (ordenado por fecha); v3 exige historia sin huecos."""
    if frame.empty:
        return frame
    key = frame["year"] * 12 + frame["month"]
    starts = (key.diff() != 1).to_numpy().nonzero()[0]  # la primera fila siempre cuenta (diff NaN)
    return frame.iloc[starts[-1]:].reset_index(drop=True)


def escala_vs_referencia(hist_monthly: pd.DataFrame, ref_monthly: pd.DataFrame) -> float:
    """Razón demanda empresa / mercado de referencia en los últimos :data:`MESES_ESCALA` meses comunes."""
    both = pd.concat(
        {"empresa": _monthly_series(hist_monthly, "demand_value"), "ref": _monthly_series(ref_monthly, "demand_value")},
        axis=1, join="inner",
    ).dropna().sort_index().iloc[-MESES_ESCALA:]
    if both.empty or not (both["empresa"].sum() > 0):
        raise ValueError(
            "La historia de demanda de la empresa no tiene meses comunes con el mercado de referencia: no se puede "
            "escalar el modelo climático v2."
        )
    return float(both["empresa"].sum() / both["ref"].sum())
