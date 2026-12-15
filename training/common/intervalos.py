"""Genera ``api/models/intervalos.json``: banda de incertidumbre empírica (cuantiles 10 %/90 %) por modelo y tramo de horizonte.

Método (honesto y reproducible): error relativo fuera de muestra ``real/pronóstico − 1`` de cada modelo en sus
walk-forward ya existentes (orígenes mensuales, ventana expansiva, sin fuga), agrupado por horizonte ``h`` (meses desde el
origen) en tramos 1-3, 4-6, 7-12 y 13+. Se excluye el periodo COVID (``config.COVID_EXCLUDED``), como en las métricas.
Un tramo con menos de ``MIN_N`` observaciones hereda el tramo vecino (el más corto primero) y queda marcado.
Los anchos se hacen no decrecientes con el horizonte (suavizado monótono; se guardan también los cuantiles crudos).

Uso: ``python -m training.common.intervalos`` (desde la raíz del repo). Escribe/actualiza el JSON versionado.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from training.common import config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "api" / "models" / "intervalos.json"

NIVEL = 0.25
Q_LO, Q_HI = 0.375, 0.625
TRAMOS = ((1, 3), (4, 6), (7, 12), (13, None))
MIN_N = 30

#: id -> (nombre, archivo del walk-forward, valor de la columna ``modelo``)
FUENTES = {
    1: ("Random Forest v2", "docs/work/02_rfxgb/walkforward_final_detalle.csv.gz", "rf_v2"),
    2: ("XGBoost v2", "docs/work/02_rfxgb/walkforward_final_detalle.csv.gz", "xgb_v2"),
    3: ("SARIMAX v2", "docs/work/03_sarimax/report_dev_mensual_detalle.csv.gz",
        "SARIMA(1,0,0)(0,1,1,12)+c log(demanda diaria media) v2"),
    4: ("Climático + ONI v3", "docs/work/09_clima_v3/resultados/walkforward_v3_final.csv.gz", "v3"),
}

LIMITES = [
    "Un solo mercado (Afinia): no se sabe si otros mercados tienen el mismo error.",
    "Observaciones solapadas (orígenes mensuales con horizontes hasta 24): no son independientes; el n efectivo es menor.",
    "Mide el error del modelo base; no cubre cambios de nivel o de mercado posteriores (p. ej. mayo-2026).",
    "El tramo se asigna por meses desde el inicio del rango pedido, que coincide con el horizonte del walk-forward solo si el rango arranca justo después del último dato.",
    "Los ajustes posteriores (ENSO, nivel dentro de la ventana, IPC, edición manual) no se re-estiman: la banda es relativa al pronóstico final.",
]


def _tramo_de(h: pd.Series) -> pd.Series:
    out = pd.Series(-1, index=h.index)
    for i, (a, b) in enumerate(TRAMOS):
        out[(h >= a) & ((h <= b) if b else True)] = i
    return out


def errores(model_id: int, root: Path = ROOT) -> pd.DataFrame:
    nombre, rel, key = FUENTES[model_id]
    d = pd.read_csv(root / rel)
    d = d[d["modelo"] == key].copy()
    d["objetivo"] = pd.to_datetime(d["objetivo"])
    d["origen"] = pd.to_datetime(d["origen"])
    d = d[d["real"].notna() & (d["real"] > 0) & (d["pred"] > 0)]
    lo, hi = (pd.Timestamp(config.COVID_EXCLUDED[0] + "-01"), pd.Timestamp(config.COVID_EXCLUDED[1] + "-01"))
    d = d[~((d["objetivo"] >= lo) & (d["objetivo"] <= hi))]
    d["rel"] = d["real"] / d["pred"] - 1.0
    d["tramo"] = _tramo_de(d["h"])
    return d[d["tramo"] >= 0]


def calcular_modelo(model_id: int, root: Path = ROOT) -> dict:
    nombre, rel, key = FUENTES[model_id]
    d = errores(model_id, root)
    crudo = []
    for i, (a, b) in enumerate(TRAMOS):
        e = d.loc[d["tramo"] == i, "rel"].to_numpy()
        n = int(len(e))
        crudo.append({"desde": a, "hasta": b, "n": n,
                      "q_inf": float(np.quantile(e, Q_LO)) if n else None,
                      "q_sup": float(np.quantile(e, Q_HI)) if n else None})
    # herencia: tramos con n < MIN_N toman el vecino más cercano con muestra (primero el más corto)
    ok = [i for i, t in enumerate(crudo) if t["n"] >= MIN_N]
    if not ok:
        raise RuntimeError(f"modelo {model_id}: sin muestra suficiente")
    final = []
    for i, t in enumerate(crudo):
        src = i if i in ok else min(ok, key=lambda j: (abs(j - i), j))
        final.append({**t, "heredado_de": None if src == i else src, "_q10": crudo[src]["q_inf"], "_q90": crudo[src]["q_sup"]})
    # ensanchamiento monótono: cada tramo cubre al menos lo que cubre el anterior, y siempre contiene 0
    lo_run, hi_run = 0.0, 0.0
    tramos = []
    for t in final:
        lo_run = min(lo_run, t["_q10"])
        hi_run = max(hi_run, t["_q90"])
        tramos.append({"desde": t["desde"], "hasta": t["hasta"], "n": t["n"],
                       "q_inf_crudo": t["q_inf"], "q_sup_crudo": t["q_sup"],
                       "heredado_de": (TRAMOS[t["heredado_de"]][0] if t["heredado_de"] is not None else None),
                       "rel_inferior": lo_run, "rel_superior": hi_run})
    return {"nombre": nombre, "fuente": rel, "serie": key, "n_total": int(len(d)),
            "n_origenes": int(d["origen"].nunique()),
            "objetivos_desde": str(d["objetivo"].min().date()), "objetivos_hasta": str(d["objetivo"].max().date()),
            "tramos": tramos}


def construir(root: Path = ROOT, fecha: str | None = None) -> dict:
    return {
        "version": 1,
        "generado": fecha or date.today().isoformat(),
        "nivel": NIVEL,
        "cuantiles": [Q_LO, Q_HI],
        "error": "real/pronostico - 1 (relativo), fuera de muestra, sin COVID",
        "min_n_tramo": MIN_N,
        "limites": LIMITES,
        "modelos": {str(m): calcular_modelo(m, root) for m in FUENTES},
    }


def main() -> None:
    data = construir()
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for m, v in data["modelos"].items():
        print(m, v["nombre"], "n=", v["n_total"], "orígenes=", v["n_origenes"])
        for t in v["tramos"]:
            print("   h %s-%s n=%d  [%+.3f, %+.3f] heredado=%s" % (t["desde"], t["hasta"] or "+", t["n"], t["rel_inferior"],
                                                                t["rel_superior"], t["heredado_de"]))
    print("escrito", OUT)


if __name__ == "__main__":
    main()
