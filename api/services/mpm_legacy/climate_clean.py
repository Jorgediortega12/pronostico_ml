"""Limpieza pura del clima horario para la ruta MPM (sin BD ni FastAPI).

Entrada: el formato de ``ClimateService.get_climate_per_city`` (``lista_fechas`` y, por fecha, 24 valores de
temperaturas, humedades y velocidades; los faltantes llegan como 0.0).

Reglas:

* se descartan ceros, ``None`` y NaN;
* si en un día la humedad es igual a la temperatura en 8 o más horas (fallo del proveedor desde 2026-04), solo
  son reales las horas p3, p6, ..., p24 y las demás se descartan en las tres variables; entre esas también se
  descartan las que repiten humedad == temperatura;
* un día cuyas temperaturas válidas no cubren el día (menos de ``MIN_HOURS`` horas o algún tramo de seis horas
  sin dato) o que tiene las 24 temperaturas idénticas (día plano) no tiene clima: todo ``None``;
* una sola fila por fecha (la que tenga más datos válidos);
* ``repeated`` marca los días cuyo perfil de 24 temperaturas es idéntico al del día anterior (relleno copiado,
  no medición): en un tramo de días iguales se conserva el primero (el original) y se anulan los siguientes.
  Esos días quedan sin clima (todo ``None``) en cualquier ruta: lo que se publica y lo que reciben los cuatro
  métodos.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from math import isfinite
from typing import Mapping, Sequence

#: clave del contrato -> ``ucp`` en ``datos_clima``.
CITY_UCP = {"bolivar": "Bolivar", "cesar": "Cesar", "cordoba_sucre": "CordobaSucre"}

HOURS = 24
SAMPLED_HOURS = tuple(range(2, HOURS, 3))  # índices de p3, p6, ..., p24
JUNK_MIN_HOURS = 8
MIN_HOURS = 6  # horas de temperatura válidas mínimas para dar un día por medido
BLOCK_HOURS = 6  # cada tramo de seis horas (madrugada, mañana, tarde, noche) debe tener al menos una

VARIABLES = (("temp", "temperaturas"), ("hum", "humedades"), ("vel", "velocidades"))
FIELDS = tuple(f"{prefix}_{stat}" for prefix, _ in VARIABLES for stat in ("max", "min", "avg"))


def _valid(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    if not isfinite(number) or number == 0.0:
        return None
    return number


def _hours(values: Sequence | None) -> list[float | None]:
    cleaned = [_valid(value) for value in list(values or ())[:HOURS]]
    return cleaned + [None] * (HOURS - len(cleaned))


def _same(temperature: float | None, humidity: float | None) -> bool:
    """Hora con humedad == temperatura (valor copiado por el proveedor)."""

    return temperature is not None and humidity is not None and abs(temperature - humidity) < 1e-6


def is_junk_day(temps: Sequence, hums: Sequence) -> bool:
    """True si humedad == temperatura en ``JUNK_MIN_HOURS`` o más horas."""

    equal = sum(_same(t, h) for t, h in zip(_hours(temps), _hours(hums)))
    return equal >= JUNK_MIN_HOURS


def is_flat_day(temps: Sequence) -> bool:
    """True si las 24 temperaturas son idénticas (relleno, no medición)."""

    series = _hours(temps)
    return all(value is not None for value in series) and len(set(series)) == 1


def covers_day(hours: Sequence[int]) -> bool:
    """True si ``hours`` son suficientes y están repartidas por el día."""

    if len(hours) < MIN_HOURS:
        return False
    blocks = {hour // BLOCK_HOURS for hour in hours}
    return len(blocks) == HOURS // BLOCK_HOURS


def _usable_hours(temps: Sequence, hums: Sequence) -> list[int]:
    """Horas que se dan por medidas (vacío si el día no tiene clima fiable)."""

    series = _hours(temps)
    if is_flat_day(temps):
        return []
    hours = list(range(HOURS))
    if is_junk_day(temps, hums):
        humidity = _hours(hums)
        hours = [i for i in SAMPLED_HOURS if not _same(series[i], humidity[i])]
    return hours if covers_day([i for i in hours if series[i] is not None]) else []


def clean_day(temps: Sequence, hums: Sequence, vels: Sequence) -> dict[str, float | None]:
    """Agregados diarios (máximo, mínimo y promedio) de un día ya depurado."""

    hours = _usable_hours(temps, hums)
    result: dict[str, float | None] = {}
    for (prefix, _), raw in zip(VARIABLES, (temps, hums, vels)):
        series = _hours(raw)
        valid = [series[i] for i in hours if series[i] is not None]
        result[f"{prefix}_max"] = round(max(valid), 2) if valid else None
        result[f"{prefix}_min"] = round(min(valid), 2) if valid else None
        result[f"{prefix}_avg"] = round(sum(valid) / len(valid), 2) if valid else None
    return result


def date_key(value) -> str:
    """Fecha (``date``, ``datetime`` o texto) como ``AAAA-MM-DD``."""

    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)[:10]


def daily_climate(raw: Mapping | None) -> dict[str, dict]:
    """``{fecha ISO: {temp_max, ..., vel_avg, repeated}}`` a partir de las filas horarias de una ciudad."""

    if not raw:
        return {}
    best: dict[str, tuple[int, tuple]] = {}
    for key, temps, hums, vels in zip(
        raw.get("lista_fechas", []),
        raw.get("temperaturas", []),
        raw.get("humedades", []),
        raw.get("velocidades", []),
    ):
        day = date_key(key)
        score = sum(v is not None for series in (temps, hums, vels) for v in _hours(series))
        if day not in best or score > best[day][0]:
            best[day] = (score, (temps, hums, vels))

    result = {day: {**clean_day(*rows), "repeated": False} for day, (_, rows) in best.items()}
    for day, (_, rows) in best.items():
        following = date_key(date.fromisoformat(day) + timedelta(days=1))
        if following not in best:
            continue
        profile = _hours(rows[0])
        if any(v is not None for v in profile) and profile == _hours(best[following][1][0]):
            # El primer día del tramo es el original (medido); los siguientes son copias.
            result[following].update({field: None for field in FIELDS}, repeated=True)
    return result


def align(daily: Mapping[str, Mapping], dates: Sequence[str]) -> dict[str, list[float | None]]:
    """Series del contrato (``temp_max`` ... ``vel_avg``) alineadas por fecha."""

    return {field: [daily.get(day, {}).get(field) for day in dates] for field in FIELDS}


def model_temperatures(daily: Mapping[str, Mapping]) -> dict[date, float]:
    """Temperatura media utilizable por el modelo climático (los días sin clima no aparecen)."""

    return {
        date.fromisoformat(day): float(values["temp_avg"])
        for day, values in daily.items()
        if values.get("temp_avg") is not None
    }
