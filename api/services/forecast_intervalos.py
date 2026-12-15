"""Banda de incertidumbre (``intervalo_confianza``) de la respuesta de predict para los ids 1-4.

Errores RELATIVOS sobre el pronóstico final (``rel_inferior < 0 < rel_superior``): el consumidor multiplica por el valor
mostrado. Los cuantiles salen de ``api/models/intervalos.json`` (lo genera ``training/common/intervalos.py`` a partir de los
errores walk-forward fuera de muestra de cada modelo). Interruptor: ``FORECAST_INTERVALOS=off``.
"""
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

INTERVALOS_JSON = Path(__file__).resolve().parents[1] / "models" / "intervalos.json"
MODEL_IDS = (1, 2, 3, 4)
MIN_HALF_WIDTH = 0.005  # la banda siempre contiene el pronóstico con holgura mínima

AVISO = ("Banda de incertidumbre histórica del modelo (errores pasados fuera de muestra); no es una garantía. "
         "En los meses con demanda real muestra cómo habría quedado el pronóstico del modelo; no es un pronóstico independiente.")


def enabled() -> bool:
    return os.getenv("FORECAST_INTERVALOS", "on").strip().lower() not in ("off", "0", "false", "no")


@lru_cache(maxsize=1)
def _tabla(path: str = str(INTERVALOS_JSON)) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _tramo(modelo: dict, h: int) -> dict:
    for t in modelo["tramos"]:
        if h >= t["desde"] and (t["hasta"] is None or h <= t["hasta"]):
            return t
    return modelo["tramos"][-1]


def build_intervalo(model_id: int, fechas: Sequence, valores_pronostico: Sequence,
                    tabla: Optional[dict] = None) -> Optional[dict]:
    """``fechas``/``valores_pronostico``: las del ``monthly_predictions`` final (mismo orden y largo). Horizonte = meses desde
    el primer mes del rango (1 = primero). ``None`` si está apagado, el id no aplica o no hay ningún mes con pronóstico."""
    if not enabled() or int(model_id) not in MODEL_IDS or len(fechas) == 0:
        return None
    tabla = tabla if tabla is not None else _tabla()
    modelo = tabla["modelos"][str(int(model_id))]
    periodos = pd.to_datetime(pd.Series(list(fechas))).dt.to_period("M")
    h_all = [int((p - periodos.iloc[0]).n) + 1 for p in periodos]
    vals = pd.to_numeric(pd.Series(list(valores_pronostico)), errors="coerce").to_numpy(dtype=float)
    horizonte, inf, sup, heredados = [], [], [], set()
    for h, v in zip(h_all, vals):
        if not np.isfinite(v) or h < 1:
            horizonte.append(None); inf.append(None); sup.append(None)
            continue
        t = _tramo(modelo, h)
        lo, hi = float(t["rel_inferior"]), float(t["rel_superior"])
        inf.append(round(min(lo, -MIN_HALF_WIDTH), 6)); sup.append(round(max(hi, MIN_HALF_WIDTH), 6))
        horizonte.append(h)
        if t.get("heredado_de") is not None:
            heredados.add((t["desde"], t["heredado_de"]))
    if all(x is None for x in inf):
        return None
    metodo = (f"Cuantiles {int(tabla['cuantiles'][0] * 100)} % y {int(tabla['cuantiles'][1] * 100)} % del error relativo "
              f"real/pronóstico - 1 fuera de muestra ({modelo['nombre']}, walk-forward con {modelo['n_origenes']} orígenes "
              f"mensuales, objetivos {modelo['objetivos_desde']} a {modelo['objetivos_hasta']}, sin COVID), por tramo de "
              f"horizonte desde el inicio del rango (1-3, 4-6, 7-12, 13+ meses); ancho no decreciente con el horizonte. "
              f"Tabla generada el {tabla['generado']}.")
    aviso = AVISO
    if heredados:
        det = ", ".join(f"tramo desde el mes {a} con la banda del tramo desde el mes {b}" for a, b in sorted(heredados))
        metodo += f" Muestra insuficiente en algunos tramos: {det}."
        aviso += " Parte de la banda hereda el tramo vecino por falta de muestra."
    return {"nivel": float(tabla["nivel"]), "metodo": metodo, "aviso": aviso,
            "horizonte": horizonte, "rel_inferior": inf, "rel_superior": sup}
