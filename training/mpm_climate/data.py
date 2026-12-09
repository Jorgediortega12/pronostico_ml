"""Lectura (solo SELECT) de demanda diaria y clima horario para calibrar y evaluar el modelo MPM.

Conexión: ``--database-url`` o ``ML_DATABASE_URL`` para la demanda; el clima sale de las variables
``POSTGRES_*2`` si están definidas (como en la API) y si no, de la misma base.
"""
from __future__ import annotations

import os
from datetime import date

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from api.services.mpm_legacy import climate_clean, weather_norm
from training.common import data as common_data

CITIES = {
    city: climate_clean.CITY_UCP[city]
    for cities in weather_norm.METHOD_CITIES.values() for city in cities
}


def _read_only(engine):
    return engine.execution_options(postgresql_readonly=True)


def engines(database_url: str | None = None):
    demand = common_data.get_engine(database_url)
    if os.getenv("POSTGRES_HOST2"):
        url = URL.create(
            "postgresql+psycopg2",
            username=os.getenv("POSTGRES_USER2"),
            password=os.getenv("POSTGRES_PASSWORD2"),
            host=os.getenv("POSTGRES_HOST2"),
            port=int(os.getenv("POSTGRES_PORT2", "5433")),
            database=os.getenv("POSTGRES_DATABASE2"),
        )
        climate = create_engine(url)
    else:
        climate = demand
    return _read_only(demand), _read_only(climate)


def load_demand(engine) -> pd.Series:
    """Demanda diaria (kWh), una fila por fecha."""
    with engine.connect() as connection:
        raw = common_data.read_raw_daily(connection=connection)
    daily, _ = common_data.deduplicate_daily(raw)
    series = daily["demanda_kwh"]
    series.index = pd.to_datetime(series.index)
    return series.sort_index().astype(float)


def load_raw_climate(engine) -> dict[str, dict]:
    """Por ciudad, el mismo formato que ``ClimateService.get_climate_per_city``."""
    columns = ", ".join(f"p{h}_{k}" for k in "thv" for h in range(1, 25))
    query = text(f"SELECT fecha, {columns} FROM datos_clima WHERE ucp = :ucp ORDER BY fecha")
    result = {}
    with engine.connect() as connection:
        for key, ucp in CITIES.items():
            frame = pd.read_sql(query, connection, params={"ucp": ucp}).fillna(0.0)
            result[key] = {
                "lista_fechas": [climate_clean.date_key(value) for value in frame["fecha"]],
                "temperaturas": frame[[f"p{h}_t" for h in range(1, 25)]].to_numpy(float).tolist(),
                "humedades": frame[[f"p{h}_h" for h in range(1, 25)]].to_numpy(float).tolist(),
                "velocidades": frame[[f"p{h}_v" for h in range(1, 25)]].to_numpy(float).tolist(),
            }
    return result


def clean_climate(raw: dict[str, dict]) -> dict[str, dict]:
    """``{ciudad: {fecha: °C}}`` limpio, tal como lo recibe el modelo."""
    return {city: climate_clean.model_temperatures(climate_clean.daily_climate(rows)) for city, rows in raw.items()}


def full_day_climate(raw: dict[str, dict]) -> dict[str, dict]:
    """Como :func:`clean_climate`, pero solo con días medidos completos (para calibrar)."""
    result = clean_climate(raw)
    for city, rows in raw.items():
        for day, temps, hums in zip(rows["lista_fechas"], rows["temperaturas"], rows["humedades"]):
            if climate_clean.is_junk_day(temps, hums):
                result[city].pop(date.fromisoformat(day), None)
    return result
