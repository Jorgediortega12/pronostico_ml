"""Backtest hindcast del postproceso ENSO (ids 1-3) con la fase REAL (ONI observado) de cada mes.

Por cada ano Y en 2022..2026 y modelo 1/2/3 corre el servicio REAL (ForecastService.predict, honesto: solo usa
historia anterior a Y) en modo crudo (sin tope ni override) en 3 variantes:
  - base:   sin enso_phase_by_month
  - todas:  fase real (ONI observado, umbrales +-0.5) en TODOS los meses de la ventana
  - nonorm: fase real solo en meses Nino/Nina (los NORMAL se dejan sin fase)
y compara contra el real mensual (solo meses completos pre-division, ya validados por el servicio).
Uso: python docs/work/17_enso_postproceso/backtest_enso.py   (BD de .env, ML_DATABASE_URL)
Salida: tabla por consola + backtest_enso.csv / backtest_enso_resumen_*.csv
"""
import contextlib
import io
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from api.config.database import SessionLocal  # noqa: E402
from api.config.schemas import ForecastSchema  # noqa: E402
import api.services.forecast as fc  # noqa: E402
from api.services import climate_history  # noqa: E402

OUT = Path(__file__).resolve().parent
YEARS = [2022, 2023, 2024, 2025, 2026]
END = {2026: "2026-08-31"}  # ultimo mes 100 % mercado (division desde sep-2026)
MODELS = {1: "RF", 2: "XGB", 3: "SARIMAX"}


def real_phases(last_obs_hint="2026-12-01"):
    ref, _ = climate_history.reference_datasets()
    tabla = climate_history._oni_table(ref, pd.Timestamp(last_obs_hint))
    obs = climate_history._monthly_series(ref[ref["oni_fuente"] == "observado"], "oni_actual")
    obs = obs.combine_first(climate_history._monthly_series(climate_history.load_oni_noaa(), "oni_actual"))
    return {f"{d.year}-{d.month:02d}": fc._oni_to_enso_phase(v) for d, v in obs.items()}


def run(db, mid, start, end, fases=None):
    orig_cap, orig_ovr = fc.cap_xgb_sarimax_error, fc.apply_known_month_overrides
    fc.cap_xgb_sarimax_error = lambda df, **k: df
    fc.apply_known_month_overrides = lambda df, **k: df.assign(override_aplicado=False)
    try:
        s = ForecastSchema(id=mid, user_id=1, session_id=1, start_date=start, end_date=end, enso_phase_by_month=fases)
        with contextlib.redirect_stdout(io.StringIO()):
            r = fc.ForecastService().predict(search=s, db=db)
    finally:
        fc.cap_xgb_sarimax_error, fc.apply_known_month_overrides = orig_cap, orig_ovr
    assert "monthly_predictions" in r, r
    return r


def main():
    phases = real_phases()
    db = SessionLocal()
    rows = []
    for mid in MODELS:
        for y in YEARS:
            start, end = f"{y}-01-01", END.get(y, f"{y}-12-31")
            meses = [f"{y}-{m:02d}" for m in range(1, int(end[5:7]) + 1)]
            todas = {k: phases[k] for k in meses if k in phases}
            nonorm = {k: v for k, v in todas.items() if v != "NORMAL"}
            res = {"base": run(db, mid, start, end)}
            res["todas"] = run(db, mid, start, end, todas)
            if nonorm:
                res["nonorm"] = run(db, mid, start, end, nonorm)
            else:
                res["nonorm"] = res["base"]
            mp0 = res["base"]["monthly_predictions"]
            for i, f in enumerate(mp0["fechas"]):
                real = mp0["valores_reales"][i]
                if real is None or not real > 0 or mp0["post_division"][i]:
                    continue
                key = f[:7]
                row = {"modelo": MODELS[mid], "anio": y, "mes": key, "fase_real": phases.get(key), "real": real}
                for v, r in res.items():
                    row[v] = r["monthly_predictions"]["valores_pronostico"][i]
                rows.append(row)
    df = pd.DataFrame(rows)
    for v in ("base", "todas", "nonorm"):
        df[f"err_{v}"] = (df[v] - df["real"]) / df["real"] * 100
    df.to_csv(OUT / "backtest_enso.csv", index=False)

    def agg(g):
        o = {"n_meses": len(g)}
        for v in ("base", "todas", "nonorm"):
            o[f"MAPE_{v}"] = g[f"err_{v}"].abs().mean()
            o[f"sesgo_{v}"] = g[f"err_{v}"].mean()
        o["mejora_todas_pt"] = o["MAPE_base"] - o["MAPE_todas"]
        o["mejora_nonorm_pt"] = o["MAPE_base"] - o["MAPE_nonorm"]
        o["meses_mejora_todas"] = int((g["err_todas"].abs() < g["err_base"].abs() - 1e-9).sum())
        o["meses_empeora_todas"] = int((g["err_todas"].abs() > g["err_base"].abs() + 1e-9).sum())
        return pd.Series(o)

    por_modelo = df.groupby("modelo").apply(agg)
    por_anio = df.groupby(["modelo", "anio"]).apply(agg)
    por_fase = df.groupby(["modelo", "fase_real"]).apply(agg)
    for nombre, t in (("modelo", por_modelo), ("modelo_anio", por_anio), ("modelo_fase", por_fase)):
        t.to_csv(OUT / f"backtest_enso_resumen_{nombre}.csv")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for name, t in (("POR MODELO", por_modelo), ("POR MODELO/ANIO", por_anio), ("POR MODELO/FASE", por_fase)):
        print("\n==", name); print(t.round(3).to_string())
    db.close()


if __name__ == "__main__":
    main()
