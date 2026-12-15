"""Backtest/humo de CLIMA_NIVEL_VENTANA contra la BD local (Afinia). Uso: python backtest.py [humo|rodante]
No imprime credenciales. Compara flag on/off llamando a ForecastService.predict (id 4)."""
import contextlib, io, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from training.common.config import database_url
from api.config.schemas import ForecastSchema
from api.services.forecast import ForecastService

# PORC=70 simula el porcentaje de division de produccion sobre la BD local (que tiene 100) sin tocar la BD.
if os.environ.get("PORC"):
    from api.services.demand_config_service import DemandConfigService
    _orig = DemandConfigService.get_config

    def _patched(self, db):
        c = _orig(self, db)
        c.porcentaje = float(os.environ["PORC"])
        return c
    DemandConfigService.get_config = _patched

eng = create_engine(database_url())
Session = sessionmaker(bind=eng)


def run(start, end, flag, model_id=4):
    os.environ["CLIMA_NIVEL_VENTANA"] = "on" if flag else "off"
    db = Session()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            out = ForecastService().predict(ForecastSchema(id=model_id, user_id=1, session_id=1, start_date=start, end_date=end), db)
    finally:
        db.close()
    return out


def frame(out):
    m = out["monthly_predictions"]
    f = m["factor_division"][0]
    d = pd.DataFrame({"fecha": pd.to_datetime([x[:7] + "-01" for x in m["fechas"]]), "pred": m["valores_pronostico"],
                      "cruda": m["valores_pronostico_crudos"], "real": m["valores_reales"], "post": m["post_division"]},
                     ).astype({"pred": float, "cruda": float, "real": float})
    # escala del front: pre-division real*f vs pred*f; post real vs pred*f -> ratio pred/real en escala front
    sc = np.where(d["post"], f, 1.0)
    d["ratio"] = d["pred"] * sc / d["real"]
    d["ratio_cruda"] = d["cruda"] * sc / d["real"]
    return d


def mape(d, col):
    x = (d[col] - 1).abs()
    x = x[np.isfinite(x)]
    return float(x.mean() * 100) if len(x) else None


def humo():
    res = {}
    on, off = run("2026-01-01", "2026-12-31", True), run("2026-01-01", "2026-12-31", False)
    don, doff = frame(on), frame(off)
    res["ajuste"] = on.get("ajuste_nivel_ventana")
    res["off_tiene_campo"] = "ajuste_nivel_ventana" in off
    res["tabla"] = [{"mes": f"{a.fecha:%Y-%m}", "real": a.real, "pred_off": b.pred, "pred_on": a.pred,
                     "ratio_off": b.ratio, "ratio_on": a.ratio, "ratio_cruda_on": a.ratio_cruda}
                    for a, b in zip(don.itertuples(), doff.itertuples())]
    res["mape_off"], res["mape_on"] = mape(doff, "ratio"), mape(don, "ratio")
    res["years_on"], res["years_off"] = on["annual_predictions"], off["annual_predictions"]
    res["growth_on"], res["growth_off"] = on["growth"], off["growth"]
    # 2027 sin real, y ids 1-3
    a, b = run("2027-01-01", "2027-12-31", True), run("2027-01-01", "2027-12-31", False)
    res["2027_identico"] = a["monthly_predictions"]["valores_pronostico"] == b["monthly_predictions"]["valores_pronostico"]
    res["2027_campo"] = a.get("ajuste_nivel_ventana")
    for i in (1, 2, 3):
        a, b = run("2026-01-01", "2026-12-31", True, i), run("2026-01-01", "2026-12-31", False, i)
        res[f"id{i}_identico"] = a["monthly_predictions"] == b["monthly_predictions"] and a.get("annual_predictions") == b.get("annual_predictions")
    print(json.dumps(res, default=str, indent=1))


def rodante():
    rows = []
    # ventanas ene..dic de cada anio y orígenes mensuales con real parcial no aplican: el rango pedido fija la ventana
    for y in range(2021, 2027):
        for start_m in (1, 4, 7):
            st, en = f"{y}-{start_m:02d}-01", f"{y}-12-31"
            for end in (f"{y}-12-31",):
                on, off = run(st, end, True), run(st, end, False)
                don, doff = frame(on), frame(off)
                aj = on.get("ajuste_nivel_ventana") or {}
                rows.append({"ventana": f"{st}..{end}", "activo": bool(aj.get("activo")), "quiebre": aj.get("mes_quiebre"),
                             "factor": aj.get("factor"), "motivo": aj.get("motivo"),
                             "n_real": int(don["real"].notna().sum()), "mape_off": mape(doff, "ratio"), "mape_on": mape(don, "ratio")})
    print(json.dumps(rows, default=str, indent=1))


def futuro():
    """Fuera de muestra: la correccion se calcula con el real conocido solo hasta el mes m (enmascarando el resto)
    y se mide el error de los meses m+1.. contra su real. Misma logica `compute` que produccion."""
    from api.services import forecast_nivel_ventana as nv
    rows = []
    for y in range(2021, 2027):
        out = run(f"{y}-01-01", f"{y}-12-31", False)
        m_ = out["monthly_predictions"]
        base = pd.DataFrame({"fecha": pd.to_datetime([x[:7] + "-01" for x in m_["fechas"]]),
                             "prediccion_cruda": m_["valores_pronostico_crudos"], "real": m_["valores_reales"],
                             "post_division": m_["post_division"], "override_aplicado": m_["override_aplicado"]})
        fdiv = m_["factor_division"][0]
        for m in range(6, 12):
            d = base.copy()
            d["valor_real"] = d["real"].where(d["fecha"].dt.month <= m)
            fac, info = nv.compute(d, fdiv)
            sc = np.where(d["post_division"], fdiv, 1.0)
            ratio_off = d["prediccion_cruda"] * sc / d["real"]
            ratio_on = ratio_off * fac
            fut = (d["fecha"].dt.month > m) & d["real"].notna()
            for i in d.index[fut]:
                rows.append({"anio": y, "m": m, "h": int(d.loc[i, "fecha"].month - m), "activo": info["activo"],
                             "quiebre": info["mes_quiebre"], "err_off": abs(ratio_off[i] - 1) * 100,
                             "err_on": abs(ratio_on[i] - 1) * 100})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.path.dirname(__file__), "backtest_futuro.csv"), index=False)
    ori = df.drop_duplicates(["anio", "m"])
    print("origenes", len(ori), "activos", int(ori.activo.sum()))
    print(ori.groupby("anio").activo.agg(["sum", "count"]))
    print("MAPE futuro todos:", df.err_off.mean(), df.err_on.mean())
    for nm, g in (("sin 2026", df[df.anio < 2026]), ("2026", df[df.anio == 2026]), ("activos", df[df.activo]),
                  ("activos sin 2026", df[df.activo & (df.anio < 2026)])):
        print(nm, len(g), g.err_off.mean(), g.err_on.mean(), "mejor en", (g.err_on < g.err_off).mean())
    print(df.groupby("h")[["err_off", "err_on"]].mean())
    print(ori[ori.activo][["anio", "m", "quiebre"]].to_string())


if __name__ == "__main__":
    {"humo": humo, "rodante": rodante, "futuro": futuro}[sys.argv[1]]()
