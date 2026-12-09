"""Demanda operativa adelantada ("nowcast") para los métodos 2 y 3 (puro: sin BD ni FastAPI).

La tabla ``actualizaciondatos`` (``ucp``, ``fecha``, ``p1..p24``, en MWh/h) llega varios días por delante de la
demanda comercial (``PRONOSTICO_demands``, kWh/día). La razón comercial / operativa es estable en cada régimen
(~1,0 a 1,07 hasta ago-2026 y ~0,75 desde la división de mercado de sep-2026; con ella la suma de todas las
``ucp`` por 1000 da la demanda con un error de ~1,5 %), así que en los días sin demanda comercial pero con
dato operativo completo se puede estimar la demanda como ``operativa * mediana de la razón de los días previos``.

Guardas (si alguna falla no hay estimación y el pronóstico queda como sin este módulo):

* el dato operativo de un día solo vale con todas las ``ucp`` y las 24 horas válidas (``complete_days``);
* la razón de la ventana debe ser estable: ninguna razón se aleja de la mediana más de ``max_deviation``. Un
  cambio de nivel de la demanda comercial (división de mercado de sep-2026) rompe la razón y apaga la estimación
  hasta que la ventana vuelve a ser homogénea;
* mínimo de días con razón en la ventana y como máximo ``max_lead_days`` entre el último día comercial y el
  estimado;
* un día cuya demanda operativa se aleja de la ventana más de ``max_day_change`` se descarta, y también si la
  estimación se aleja más de ``max_type_change`` de la mediana comercial reciente de su tipo de día;
* en ``complete_days`` un día se descarta si alguna hora de una ucp se sale de [0,5x, 2x] de la mediana de esa
  ucp y hora y pesa más de 5 % de la demanda de esa hora.

Afinación por tipo de día: la razón también difiere entre hábiles, sábados y domingos-festivos (por pérdidas y
carga). Si en los últimos ``group_window_days`` hay ``group_min_days`` días del mismo tipo y su razón es estable
(``group_max_deviation``), se usa la mediana de ese tipo; si no, la de toda la ventana.

Límite conocido: un cambio de nivel de la demanda comercial entre el último día comercial y los días operativos
(la división de mercado del 1-sep-2026) no se puede detectar: la razón de la ventana todavía es la anterior y la
estimación sale +38 a +44 % por encima (medido con el 1 al 14 de sep-2026). Solo se corrige cuando llegan datos
comerciales posteriores al cambio.

Que ``last_date`` sea posterior a la última demanda comercial (no mirar el futuro de la fecha pedida) lo exige
quien llama.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import isfinite
from statistics import median
from typing import AbstractSet, Iterable, Mapping, Sequence

from .day_types import day_type

HOURS = 24
#: ``actualizaciondatos`` está en MWh/h; la demanda comercial en kWh.
UNIT_FACTOR = 1000.0
ENV_SWITCH = "MPM_OPERATIONAL_NOWCAST"
HOUR_RATIO_MAX = 2.0
HOUR_MATERIALITY = 0.05


@dataclass(frozen=True)
class NowcastConfig:
    window_days: int = 14
    min_days: int = 10
    max_deviation: float = 0.10  # |razón / mediana - 1| máximo dentro de la ventana
    max_lead_days: int = 14
    max_day_change: float = 0.40  # |operativa / mediana de la ventana - 1| máximo del día a estimar
    group_window_days: int = 56
    group_min_days: int = 5
    group_max_deviation: float = 0.06
    max_type_change: float = 0.25  # |estimada / mediana comercial del mismo tipo de día - 1| máximo


DEFAULT = NowcastConfig()


def enabled() -> bool:
    """``MPM_OPERATIONAL_NOWCAST=off`` (o 0/false/no) apaga la estimación."""

    return os.getenv(ENV_SWITCH, "").strip().lower() not in ("off", "0", "false", "no", "apagado")


def complete_days(rows: Iterable[tuple[str, date, Sequence[float | None]]]) -> dict[date, float]:
    """``{fecha: kWh}`` de los días con todas las ``ucp`` y las 24 horas válidas.

    ``rows`` son ``(ucp, fecha, [p1..p24])``. Las ``ucp`` esperadas son todas las que aparecen en ``rows``; una
    fila con una hora ausente, cero, negativa o no finita deja incompleto ese día.
    """

    per_day: dict[date, dict[str, float]] = {}
    readings: dict[tuple[str, date], list[float]] = {}
    expected: set[str] = set()
    for ucp, raw_day, hours in rows:
        day = raw_day.date() if isinstance(raw_day, datetime) else raw_day
        expected.add(ucp)
        values = list(hours or ())
        if len(values) != HOURS or any(v is None or not isfinite(float(v)) or float(v) <= 0 for v in values):
            per_day.setdefault(day, {})
            continue
        readings[(ucp, day)] = [float(v) for v in values]
        per_day.setdefault(day, {})[ucp] = float(sum(readings[(ucp, day)]))

    # Hora absurda: la lectura de una ucp se sale de [0,5x, 2x] de la mediana de esa ucp y hora en las filas
    # recibidas Y pesa más de HOUR_MATERIALITY de la demanda de esa hora. Sin lo segundo, ``Planeta`` (~8 % de la
    # carga) descartaría ~1,4 % de los días por ruido sin efecto en el total.
    medians = {
        (ucp, hour): median(values[hour] for (u, _), values in readings.items() if u == ucp)
        for ucp in expected
        for hour in range(HOURS)
        if any(u == ucp for (u, _) in readings)
    }
    for (ucp, day), values in readings.items():
        for hour, value in enumerate(values):
            center = medians[(ucp, hour)]
            total = sum(medians.get((u, hour), 0.0) for u in expected)
            ratio = value / center
            if (ratio > HOUR_RATIO_MAX or ratio < 1.0 / HOUR_RATIO_MAX) and abs(value - center) > HOUR_MATERIALITY * total:
                per_day[day].pop(ucp, None)
                break
    return {
        day: sum(values.values()) * UNIT_FACTOR
        for day, values in sorted(per_day.items())
        if set(values) == expected
    }


def ratio_window(
    commercial: Mapping[date, float],
    operational: Mapping[date, float],
    last_commercial: date,
    config: NowcastConfig = DEFAULT,
) -> dict[date, float]:
    """Razón comercial / operativa de los ``window_days`` días hasta ``last_commercial`` (inclusive)."""

    first = last_commercial - timedelta(days=config.window_days - 1)
    return {
        day: commercial[day] / operational[day]
        for day in operational
        if first <= day <= last_commercial and day in commercial and commercial[day] > 0 and operational[day] > 0
    }


def _group_level(
    commercial: Mapping[date, float],
    operational: Mapping[date, float],
    last_commercial: date,
    day: date,
    holidays: AbstractSet[date],
    config: NowcastConfig,
) -> float | None:
    """Mediana de la razón de los días del mismo tipo que ``day``; ``None`` si no hay base estable."""

    kind = day_type(day, holidays)
    first = last_commercial - timedelta(days=config.group_window_days - 1)
    ratios = [
        commercial[other] / operational[other]
        for other in operational
        if first <= other <= last_commercial
        and other in commercial
        and commercial[other] > 0
        and operational[other] > 0
        and day_type(other, holidays) == kind
    ]
    if len(ratios) < config.group_min_days:
        return None
    level = median(ratios)
    if not level > 0 or max(abs(value / level - 1.0) for value in ratios) > config.group_max_deviation:
        return None
    return level


def _plausible_for_type(
    estimated: float,
    commercial: Mapping[date, float],
    last_commercial: date,
    day: date,
    holidays: AbstractSet[date],
    config: NowcastConfig,
) -> bool:
    """La estimación no se aleja de la mediana comercial reciente de su tipo de día más de ``max_type_change``."""

    kind = day_type(day, holidays)
    first = last_commercial - timedelta(days=config.group_window_days - 1)
    same = [v for d, v in commercial.items() if first <= d <= last_commercial and day_type(d, holidays) == kind]
    if len(same) < config.group_min_days:
        return True
    return abs(estimated / median(same) - 1.0) <= config.max_type_change


def estimate(
    commercial: Mapping[date, float],
    operational: Mapping[date, float],
    targets: Sequence[date],
    config: NowcastConfig = DEFAULT,
    holidays: AbstractSet[date] = frozenset(),
) -> dict[date, float]:
    """Demanda estimada para los ``targets`` con dato operativo; vacío si alguna guarda falla.

    ``commercial`` es la demanda comercial conocida (su último día es el origen de la razón).
    """

    if not commercial or not operational:
        return {}
    last_commercial = max(commercial)
    ratios = ratio_window(commercial, operational, last_commercial, config)
    if len(ratios) < config.min_days:
        return {}
    level = median(ratios.values())
    if not level > 0 or max(abs(value / level - 1.0) for value in ratios.values()) > config.max_deviation:
        return {}
    reference = median(operational[day] for day in ratios)
    result = {}
    for day in targets:
        lead = (day - last_commercial).days
        value = operational.get(day)
        if value is None or lead < 1 or lead > config.max_lead_days:
            continue
        if abs(value / reference - 1.0) > config.max_day_change:
            continue
        group = _group_level(commercial, operational, last_commercial, day, holidays, config)
        estimated = value * (level if group is None else group)
        if not _plausible_for_type(estimated, commercial, last_commercial, day, holidays, config):
            continue
        result[day] = estimated
    return result
