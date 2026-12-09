"""Ajusta beta, efectos de calendario y climatología del modelo MPM y escribe el artefacto (solo SELECT).

    python -m training.mpm_climate.calibrate [--fit-start 2021-01-01] [--end AAAA-MM-DD] [--out ruta.json]

Regresión: ``ln(demanda) ~ T_ciudad(t, t-1, t-2) + día de semana/festivo + víspera + fin de año + mes-año``.
Los coeficientes de temperatura se restringen a >= 0 (Frisch-Waugh-Lovell + mínimos cuadrados acotados): con dos
ciudades correlacionadas el ajuste libre puede dar signos sin sentido físico.

Climatología por ciudad y mes: ``p50`` = mediana de la temperatura media diaria (últimos 8 años); offsets de
escenario = P80 / P20 de las anomalías de la temperatura media **mensual** (media del mes menos la mediana de ese
mes calendario), agrupando el mes y sus dos vecinos, con los últimos 15 años y solo meses con 20 o más días
válidos. 15 años (la historia limpia empieza en 2011) cubren varios ciclos de El Niño / La Niña y dan 45 meses
por grupo; con 8 serían 24.

Solo entran días de clima medidos completos: los reconstruidos con 1 de cada 3 horas (fallo del proveedor desde
2026-04) o copiados bajan la sensibilidad por error de medición.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from api.services.calendar_co import holidays_year
from api.services.mpm_legacy import weather_norm
from training.mpm_climate import data

FIT_START = "2021-01-01"
CLIMATOLOGY_YEARS = 8
OFFSET_YEARS = 15
MIN_MONTH_DAYS = 20
MIN_SCENARIO_OFFSET = 0.1  # °C; garantiza caluroso > soleado > fresco aunque un percentil caiga en la mediana
OUTLIER_BAND = 0.12
#: Diseño de producción (única fuente: los valores por defecto de ``weather_norm.Design``).
DESIGN = asdict(weather_norm.Design())


def holidays_between(first: int, last: int) -> frozenset:
    return frozenset().union(*(holidays_year(year) for year in range(first, last + 1)))


def build_panel(demand: pd.Series, temps: dict, start, end) -> pd.DataFrame:
    """Un renglón por día con demanda, calendario y temperaturas con rezagos; sin atípicos."""
    frame = pd.DataFrame({"total": demand.loc[start:end]})
    frame = frame[frame.total > 0]
    holidays = holidays_between(frame.index.min().year, frame.index.max().year + 1)
    for city, values in temps.items():
        series = pd.Series({pd.Timestamp(k): v for k, v in values.items()}).sort_index()
        series = series.reindex(pd.date_range(series.index.min(), series.index.max()))
        for lag in range(weather_norm.LAGS):
            frame[f"{city}_{lag}"] = series.shift(lag).reindex(frame.index)
    days = [d.date() for d in frame.index]
    flags = [weather_norm.calendar_flags(d, holidays) for d in days]
    frame["dow"] = [7 if d in holidays else d.weekday() for d in days]
    frame["tipo"] = [weather_norm.day_group(d, holidays) for d in days]
    frame["pre_holiday"] = [float(f["pre_holiday"]) for f in flags]
    frame["year_end"] = [float(f["year_end"]) for f in flags]
    # Fallos de carga y apagones: +-12 % de la mediana móvil del mismo tipo de día.
    median = frame.groupby("tipo").total.transform(lambda s: s.rolling(11, center=True, min_periods=3).median())
    return frame[(frame.total / median - 1).abs() < OUTLIER_BAND]


def fit_method(panel: pd.DataFrame, cities: tuple[str, ...]) -> dict:
    names = [f"{city}_{lag}" for city in cities for lag in range(weather_norm.LAGS)]
    sample = panel.dropna(subset=names)
    dummies = pd.get_dummies(sample.dow, prefix="d").astype(float).drop(columns="d_0")
    months = pd.get_dummies(sample.index.strftime("%Y-%m")).astype(float)
    months.index = sample.index
    controls = pd.concat([dummies, sample[["pre_holiday", "year_end"]], months], axis=1)
    C = controls.to_numpy(float)
    X = sample[names].to_numpy(float)
    y = np.log(sample.total.to_numpy(float))

    residual = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
    beta = lsq_linear(residual(X), residual(y), bounds=(0.0, np.inf), method="bvls").x
    gamma = dict(zip(controls.columns, np.linalg.lstsq(C, y - X @ beta, rcond=None)[0]))
    fitted = C @ np.array(list(gamma.values())) + X @ beta

    return {
        "beta": {city: [round(float(b), 6) for b in beta[i * 3:i * 3 + 3]] for i, city in enumerate(cities)},
        "calendar": {
            "pre_holiday": round(float(gamma["pre_holiday"]), 6),
            "year_end": round(float(gamma["year_end"]), 6),
            # Festivo entre semana frente a un domingo corriente (el nivel mezcla ambos).
            "weekday_holiday": round(float(gamma.get("d_7", 0.0) - gamma.get("d_6", 0.0)), 6),
        },
        "n_days": int(len(sample)),
        "residual_std_log": round(float(np.std(y - fitted)), 5),
    }


def _last_years(series: pd.Series, end, years: int) -> pd.Series:
    last = pd.Timestamp(end)
    return series.loc[last - pd.DateOffset(years=years) + pd.Timedelta(days=1):last]


def monthly_anomalies(series: pd.Series) -> pd.Series:
    """Media mensual menos la mediana de ese mes calendario, indexada por ``(año, mes)``."""
    stats = series.groupby([series.index.year, series.index.month]).agg(["mean", "count"])
    means = stats.loc[stats["count"] >= MIN_MONTH_DAYS, "mean"]
    return means - means.groupby(level=1).transform("median")


def climatology(temps: dict, end) -> dict:
    """Mediana diaria y offsets de escenario por mes y ciudad, solo con datos hasta ``end``."""
    result = {}
    for city, values in temps.items():
        series = pd.Series({pd.Timestamp(k): v for k, v in values.items()}).sort_index()
        daily = _last_years(series, end, CLIMATOLOGY_YEARS)
        anomalies = monthly_anomalies(_last_years(series, end, OFFSET_YEARS))
        result[city] = {}
        for month in range(1, 13):
            chunk = daily[daily.index.month == month]
            window = ((month - 2) % 12 + 1, month, month % 12 + 1)
            pooled = anomalies[anomalies.index.get_level_values(1).isin(window)]
            p20, p80 = np.percentile(pooled, [20, 80])
            result[city][str(month)] = {
                "p50": round(float(np.median(chunk)), 3),
                "offset_caluroso": round(max(float(p80), MIN_SCENARIO_OFFSET), 3),
                "offset_fresco": round(min(float(p20), -MIN_SCENARIO_OFFSET), 3),
                "n_dias": int(len(chunk)),
                "n_meses": int(len(pooled)),
            }
    return result


def build_artifact(demand: pd.Series, temps: dict, fit_start, end, design: dict | None = None) -> dict:
    panel = build_panel(demand, temps, fit_start, end)
    return {
        "version": "mpm_clima_v1",
        "generated_at": datetime.now().strftime("%Y-%m-%d"),
        "fit_window": [str(pd.Timestamp(fit_start).date()), str(pd.Timestamp(end).date())],
        "climatology_years": CLIMATOLOGY_YEARS,
        "offset_years": OFFSET_YEARS,
        "unit": "beta en ln(demanda) por grado C, rezagos [t, t-1, t-2]",
        "design": dict(design or DESIGN),
        "methods": {str(m): fit_method(panel, cities) for m, cities in weather_norm.METHOD_CITIES.items()},
        "climatology": climatology(temps, end),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url")
    parser.add_argument("--fit-start", default=FIT_START)
    parser.add_argument("--end", type=date.fromisoformat, help="por defecto, el último día con demanda")
    parser.add_argument("--out", default=str(weather_norm.ARTIFACT_PATH))
    args = parser.parse_args()

    demand_engine, climate_engine = data.engines(args.database_url)
    demand = data.load_demand(demand_engine)
    temps = data.full_day_climate(data.load_raw_climate(climate_engine))
    # Último día con demanda y clima completo en todas las ciudades.
    end = args.end or min(demand.index.max().date(), *(max(d for d in v if d <= demand.index.max().date())
                                                      for v in temps.values()))
    artifact = build_artifact(demand, temps, args.fit_start, end)
    weather_norm.model_from_dict(artifact)  # no escribir un artefacto que la API rechazaría
    Path(args.out).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    for method, entry in artifact["methods"].items():
        total = 100 * sum(sum(v) for v in entry["beta"].values())
        print(f"método {method}: n={entry['n_days']} sensibilidad total {total:.2f} %/°C beta={entry['beta']} "
              f"calendario={entry['calendar']} resid={entry['residual_std_log']}")
    print(f"escrito {args.out}")


if __name__ == "__main__":
    main()
