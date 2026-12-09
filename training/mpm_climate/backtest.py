"""Backtest rolling-origin mensual del MPM: motor anterior (producción) contra el modelo climático (solo SELECT).

    python -m training.mpm_climate.backtest --grid      # elige el diseño con 2022-2025 (nunca con 2026)
    python -m training.mpm_climate.backtest --grid-anomaly  # persistencia de la anomalía, también 2022-2025
    python -m training.mpm_climate.backtest             # compara con el diseño de calibrate.DESIGN

* Cortes: días 1, 5, 10, 15 y 20 de cada mes (demanda conocida hasta el corte inclusive).
* Los coeficientes y la climatología de cada año se ajustan solo con datos anteriores a ese año.
* Modos: ``conocida`` (temperatura real de los días futuros) y ``climatologia`` (sin temperatura futura).
* "anterior" replica lo que hacía producción: medias de 24 h sin depurar, sin ciudad Cesar y relleno sintético.
"""
from __future__ import annotations

import argparse
import itertools
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from api.services.mpm_legacy import predict_month, weather_norm
from api.services.calendar_co import holidays_year
from training.mpm_climate import calibrate, data

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "work" / "13_mpm_clima"
CUTS = (1, 5, 10, 15, 20)
SELECTION_YEARS = (2022, 2023, 2024, 2025)
FIT_YEARS = 5
MODES = ("conocida", "climatologia")
PERIODS = ("2022-2025", "2026 ene-ago", "2026 sep", "2026 oct-nov")


def period_of(year: int, month: int) -> str:
    if year < 2026:
        return "2022-2025"
    return "2026 ene-ago" if month <= 8 else "2026 sep" if month == 9 else "2026 oct-nov"


def month_days(year: int, month: int) -> list[date]:
    first = date(year, month, 1)
    following = date(year + (month == 12), month % 12 + 1, 1)
    return [first + timedelta(days=i) for i in range((following - first).days)]


class Context:
    def __init__(self, database_url=None):
        demand_engine, climate_engine = data.engines(database_url)
        series = data.load_demand(demand_engine)
        self.series = series
        self.demand = {ts.date(): round(float(v), 2) for ts, v in series.items()}
        self.days = sorted(self.demand)
        raw = data.load_raw_climate(climate_engine)
        self.clean = data.clean_climate(raw)
        self.full = data.full_day_climate(raw)
        self.dirty = {city: self._dirty_means(rows) for city, rows in raw.items()}
        self._models: dict[int, dict] = {}

    @staticmethod
    def _dirty_means(rows) -> dict:
        """Media diaria que usaba producción: todas las horas distintas de cero."""
        result = {}
        for day, temps in zip(rows["lista_fechas"], rows["temperaturas"]):
            valid = [v for v in temps if v != 0.0]
            if valid:
                result[date.fromisoformat(day)] = round(sum(valid) / len(valid), 2)
        return result

    def artifact(self, year: int) -> dict:
        if year not in self._models:
            self._models[year] = calibrate.build_artifact(
                self.series, self.full, f"{year - FIT_YEARS}-01-01", f"{year - 1}-12-31"
            )
        return self._models[year]

    def cases(self, years):
        for year in years:
            for month in range(1, 13):
                days = month_days(year, month)
                for cut in CUTS:
                    last = date(year, month, cut)
                    actual = [d for d in days if d > last and d in self.demand]
                    if last in self.demand and actual:
                        yield year, month, cut, last, days, actual

    def history(self, last: date, size: int) -> dict:
        end = int(np.searchsorted(np.array(self.days, dtype="datetime64[D]"), np.datetime64(last), side="right"))
        return {d: self.demand[d] for d in self.days[max(0, end - size):end]}


def holidays_for(year: int) -> frozenset:
    return holidays_year(year - 1) | holidays_year(year) | holidays_year(year + 1)


def new_forecast(ctx, model, method, last, days, mode, scenario, history=None):
    targets = [d for d in days if d > last]
    temps = ctx.clean
    if mode == "climatologia":
        temps = {c: {d: v for d, v in values.items() if d <= last} for c, values in ctx.clean.items()}
    history = history or ctx.history(last, model.design.history_days)
    predicted = weather_norm.forecast(
        model, method, targets=targets, observed=history, temperatures=temps,
        holidays=holidays_for(last.year), scenario=scenario,
    )
    return dict(zip(targets, predicted))


def old_forecast(ctx, method, last, days, mode, scenario, temps_source):
    """Mismas entradas que armaba ``MPMService._predict_with_legacy_engine``."""
    visible = (lambda d: True) if mode == "conocida" else (lambda d: d <= last)
    temps = {
        city: [temps_source[city].get(d) if visible(d) else None for d in days]
        for city in ("bolivar", "cordoba_sucre")
    }
    temps["cesar"] = [None] * len(days)
    previous_end = days[0] - timedelta(days=1)
    previous = [
        (d, ctx.demand[d], temps_source["bolivar"].get(d, float("nan")))
        for d in month_days(previous_end.year, previous_end.month)
        if d in ctx.demand
    ]
    result = predict_month(
        dates=days,
        demand_by_date={d: ctx.demand[d] for d in days if d <= last and d in ctx.demand},
        previous_days_demand=previous,
        holidays=holidays_year(last.year) | holidays_year(last.year - 1),
        temps=temps,
        scenario=scenario,
        method_id=method,
    )
    return {d: v for d, v in zip(days, result.series_for_method) if d > last}


def score(ctx, predicted: dict, last: date, days, actual) -> dict:
    real = np.array([ctx.demand[d] for d in actual])
    forecast = np.array([predicted[d] for d in actual])
    observed = sum(ctx.demand[d] for d in days if d <= last and d in ctx.demand)
    total_real = observed + real.sum()
    signed = 100 * (observed + forecast.sum() - total_real) / total_real
    return {
        "dias": len(actual),
        "mape_diario": 100 * float(np.mean(np.abs(forecast / real - 1))),
        "sesgo_diario": 100 * float(np.mean(forecast / real - 1)),
        "error_total_mes": abs(float(signed)),
        "sesgo_total_mes": float(signed),
    }


def compare(ctx, design: dict) -> pd.DataFrame:
    rows = []
    for year, month, cut, last, days, actual in ctx.cases(SELECTION_YEARS + (2026,)):
        model = weather_norm.model_from_dict({**ctx.artifact(year), "design": design})
        for mode in MODES:
            runs = [("anterior", m, lambda s, m=m: old_forecast(ctx, m, last, days, mode, s, ctx.dirty)) for m in (1, 2, 3, 4)]
            runs.append(("anterior_clima_limpio", 1, lambda s: old_forecast(ctx, 1, last, days, mode, s, ctx.clean)))
            runs += [("nuevo", m, lambda s, m=m: new_forecast(ctx, model, m, last, days, mode, s)) for m in (2, 3)]
            for version, method, run in runs:
                by_scenario = {s: run(s) for s in (0, 1, 2)}
                sums = {s: sum(p.values()) for s, p in by_scenario.items()}
                rows.append({
                    "periodo": period_of(year, month), "anio": year, "mes": month, "corte": cut,
                    "version": version, "metodo": method, "modo": mode,
                    **score(ctx, by_scenario[1], last, days, actual),
                    "dif_caluroso_fresco": 100 * (sums[0] - sums[2]) / sums[1],
                    "dias_futuros_orden_ok": 100 * float(np.mean([
                        by_scenario[0][d] > by_scenario[1][d] > by_scenario[2][d] for d in by_scenario[1]
                    ])),
                })
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame, keys) -> pd.DataFrame:
    metrics = ["mape_diario", "sesgo_diario", "error_total_mes", "sesgo_total_mes", "dif_caluroso_fresco",
               "dias_futuros_orden_ok"]
    grouped = results.groupby(keys, sort=False)
    table = grouped[metrics].mean()
    table.insert(0, "casos", grouped.size())
    return table.reset_index().sort_values(keys).round(3)


def grid(ctx) -> pd.DataFrame:
    """Rejilla de diseños evaluada SOLO en 2022-2025."""
    cases = list(ctx.cases(SELECTION_YEARS))
    product, estimators = itertools.product, weather_norm.ESTIMATORS
    designs = [
        {"window_days": n, "half_life_days": float(h), "grouping": g, "estimator": e, "calendar": c,
         "offset_window_days": w}
        for n, h, g, e, c, w in itertools.chain(
            product((14, 21, 28, 35, 42, 56), (5, 7, 10, 14, 21, 1000), ("tipo",), estimators, (True, False), (182,)),
            product((21, 42), (3, 5, 7, 10, 14), ("mixto",), estimators, (True,), (91, 182, 364)),
        )
    ]
    histories = {last: ctx.history(last, 364) for _, _, _, last, _, _ in cases}
    trimmed = {mode: {} for mode in MODES}
    for _, _, _, last, days, _ in cases:
        window = (last - timedelta(days=400), days[-1])
        for mode in MODES:
            end = window[1] if mode == "conocida" else last
            trimmed[mode][last] = {
                city: {d: v for d, v in values.items() if window[0] <= d <= end} for city, values in ctx.clean.items()
            }
    rows = []
    for index, design in enumerate(designs):
        # El nivel se elige sin persistencia de anomalía; esa va aparte en ``anomaly_grid``.
        models = {
            y: weather_norm.model_from_dict({**ctx.artifact(y), "design": {**design, "anomaly_days": 0}})
            for y in SELECTION_YEARS
        }
        scores = []
        for year, _, _, last, days, actual in cases:
            targets = [d for d in days if d > last]
            for method in (2, 3):
                for mode in MODES:
                    predicted = weather_norm.forecast(
                        models[year], method, targets=targets, observed=histories[last],
                        temperatures=trimmed[mode][last], holidays=holidays_for(year), scenario=1)
                    scores.append(score(ctx, dict(zip(targets, predicted)), last, days, actual))
        frame = pd.DataFrame(scores)
        rows.append({**design, "mape_diario": frame.mape_diario.mean(),
                     "error_total_mes": frame.error_total_mes.mean(), "sesgo_total_mes": frame.sesgo_total_mes.mean()})
        if index % 50 == 0:
            print(f"{index}/{len(designs)}", flush=True)
    table = pd.DataFrame(rows)
    table["criterio"] = table.mape_diario + table.error_total_mes
    return table.sort_values("criterio").round(4)


def anomaly_grid(ctx) -> pd.DataFrame:
    """Persistencia de la anomalía de temperatura (modo sin temperatura futura), SOLO con 2022-2025."""
    cases = list(ctx.cases(SELECTION_YEARS))
    rows = []
    for days_back, decay in [(0, 30.0)] + list(itertools.product((7, 14, 30), (7.0, 14.0, 30.0, 60.0))):
        design = {**calibrate.DESIGN, "anomaly_days": days_back, "anomaly_decay_days": decay}
        models = {y: weather_norm.model_from_dict({**ctx.artifact(y), "design": design}) for y in SELECTION_YEARS}
        scores = []
        for year, _, cut, last, days, actual in cases:
            history = ctx.history(last, models[year].design.history_days)
            for method in (2, 3):
                predicted = new_forecast(ctx, models[year], method, last, days, "climatologia", 1, history)
                scores.append({"corte": cut, **score(ctx, predicted, last, days, actual)})
        frame = pd.DataFrame(scores)
        by_cut = frame.groupby("corte").error_total_mes.mean()
        rows.append({"anomaly_days": days_back, "anomaly_decay_days": decay, "mape_diario": frame.mape_diario.mean(),
                     "error_total_mes": frame.error_total_mes.mean(),
                     **{f"error_total_corte_{c}": v for c, v in by_cut.items()}})
    table = pd.DataFrame(rows)
    table["criterio"] = table.mape_diario + table.error_total_mes
    return table.sort_values("criterio").round(4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database-url")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--grid-anomaly", action="store_true")
    parser.add_argument("--out", default=str(OUTPUT_DIR))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = Context(args.database_url)

    if args.grid:
        table = grid(ctx)
        table.to_csv(out / "grid_diseno_2022_2025.csv", index=False)
        print(table.head(15).to_string(index=False))
        return

    if args.grid_anomaly:
        table = anomaly_grid(ctx)
        table.to_csv(out / "grid_anomalia_2022_2025.csv", index=False)
        print(table.to_string(index=False))
        return

    results = compare(ctx, calibrate.DESIGN)
    results.round(4).to_csv(out / "resultados_backtest.csv", index=False)
    summary = summarize(results, ["periodo", "modo", "metodo", "version"])
    summary.to_csv(out / "resumen_backtest.csv", index=False)
    summarize(results, ["periodo", "modo", "corte", "metodo", "version"]).to_csv(
        out / "resumen_por_corte.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
