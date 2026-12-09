"""Modelo MPM "días similares normalizados por clima" para los métodos 2 y 3 (puro: sin BD ni FastAPI).

``Teff_d = Σ_ciudad Σ_L=0..2 beta[ciudad][L] * T_{ciudad, d-L}``  (beta en log-demanda por °C)

Cada día observado se lleva a temperatura neutra, ``z_r = ln(P_r) - Teff_r - cal_r``, y el pronóstico es
``P_d = exp(nivel_tipo + Teff_d + cal_d)``. ``cal`` son efectos de calendario (víspera de festivo, fin de año y
festivo entre semana). La constante ``Teff0`` del diseño se cancela y por eso no aparece.

Nivel (``grouping="mixto"``, el de producción; valores en :class:`Design`):

* diferencia de cada tipo de día (hábil, sábado, domingo-festivo) frente a los hábiles de su semana, con los
  últimos 91 días observados;
* un único nivel común con los últimos 42, ya descontada esa diferencia: media robusta ponderada por recencia
  (vida media 5 días).

``grouping="tipo"`` (un nivel por tipo de día) queda como alternativa de la rejilla del backtest.

Temperatura: la de la base; si falta, la mediana del mes y, en días posteriores al último con demanda observada,
además la anomalía reciente (media de ``T - mediana`` de los últimos 30 días), que se desvanece como
``exp(-h / 30)``.

Escenario: solo en los días posteriores al último con demanda observada se suma ``offset[mes][ciudad]``:
caluroso = P80 y fresco = P20 de las anomalías de la temperatura **media mensual** (soleado = 0). Los días
observados, incluidos los rezagos que caen en ellos, usan la temperatura real sin offset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from math import exp, isfinite, log
from pathlib import Path
from typing import AbstractSet, Mapping, Sequence

from .day_types import TipoDia, day_type

ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "mpm_clima_v1.json"

METHOD_CITIES = {2: ("bolivar",), 3: ("bolivar", "cordoba_sucre")}
#: escenario -> campo de la climatología con su offset (soleado no desplaza la temperatura).
SCENARIO_OFFSET = {0: "offset_caluroso", 1: None, 2: "offset_fresco"}
CALENDAR_TERMS = ("pre_holiday", "year_end", "weekday_holiday")
GROUPINGS = ("tipo", "mixto")
ESTIMATORS = ("mediana", "media_robusta")
LAGS = 3
OUTLIER_LOG = 0.08  # |z - mediana| máximo en "media_robusta"
WEEK_SPAN = 3  # "mixto": hábiles a +-3 días contra los que se compara cada día


@dataclass(frozen=True)
class Design:
    """Parámetros del estimador de nivel; los valores por defecto son los de producción.

    Se eligieron con ``training/mpm_climate/backtest.py`` (2022-2025) y viajan en el artefacto.
    """

    window_days: int = 42
    half_life_days: float = 5.0
    grouping: str = "mixto"
    estimator: str = "media_robusta"
    calendar: bool = True
    offset_window_days: int = 91  # solo "mixto"
    anomaly_days: int = 30  # 0 = sin persistencia de la anomalía de temperatura
    anomaly_decay_days: float = 30.0

    def __post_init__(self):
        if self.grouping not in GROUPINGS or self.estimator not in ESTIMATORS:
            raise ValueError("grouping o estimator no reconocido")
        if self.window_days < 1 or self.half_life_days <= 0:
            raise ValueError("window_days y half_life_days deben ser positivos")
        if self.anomaly_days < 0 or self.anomaly_decay_days <= 0:
            raise ValueError("anomaly_days o anomaly_decay_days inválido")

    @property
    def history_days(self) -> int:
        """Días observados que el modelo necesita."""

        return max(self.window_days, self.offset_window_days if self.grouping == "mixto" else 0)


@dataclass(frozen=True)
class ClimateModel:
    design: Design
    beta: Mapping[int, Mapping[str, tuple[float, ...]]]
    calendar_effects: Mapping[int, Mapping[str, float]]
    climatology: Mapping[str, Mapping[int, Mapping[str, float]]]

    def offset(self, city: str, month: int, scenario: int) -> float:
        key = SCENARIO_OFFSET[scenario]
        return self.climatology[city][month][key] if key else 0.0


def model_from_dict(data: Mapping) -> ClimateModel:
    """Construye y valida el modelo; lanza si el artefacto está incompleto o no es físico."""

    beta, effects = {}, {}
    for method_id, cities in METHOD_CITIES.items():
        entry = data["methods"][str(method_id)]
        beta[method_id] = {city: tuple(float(v) for v in entry["beta"][city]) for city in cities}
        values = [v for series in beta[method_id].values() for v in series]
        if any(len(s) != LAGS for s in beta[method_id].values()) or not all(isfinite(v) and v >= 0 for v in values):
            raise ValueError(f"beta inválido para el método {method_id}")
        if sum(series[0] for series in beta[method_id].values()) <= 0:
            raise ValueError(f"beta del mismo día nulo para el método {method_id}")
        effects[method_id] = {term: float(entry["calendar"][term]) for term in CALENDAR_TERMS}

    climatology = {}
    for city in {c for cities in METHOD_CITIES.values() for c in cities}:
        months = {}
        for month in range(1, 13):
            entry = data["climatology"][city][str(month)]
            row = {k: float(entry[k]) for k in ("p50", "offset_caluroso", "offset_fresco")}
            if not (all(map(isfinite, row.values())) and row["offset_fresco"] < 0.0 < row["offset_caluroso"]):
                raise ValueError(f"climatología inválida: {city} mes {month}")
            months[month] = row
        climatology[city] = months

    return ClimateModel(Design(**data["design"]), beta, effects, climatology)


def load_model(path: Path | str = ARTIFACT_PATH) -> ClimateModel:
    return model_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


_GROUP_NAMES = {
    TipoDia.ORDINARIO: "ordinario",
    TipoDia.SABADO: "sabado",
    TipoDia.DOMINGO_FESTIVO: "domingo_festivo",
}


def day_group(day: date, holidays: AbstractSet[date]) -> str:
    return _GROUP_NAMES[day_type(day, holidays)]


def calendar_flags(day: date, holidays: AbstractSet[date]) -> dict[str, bool]:
    holiday = day in holidays
    return {
        "pre_holiday": not holiday and day + timedelta(days=1) in holidays,
        "year_end": (day.month == 12 and day.day >= 20) or (day.month == 1 and day.day <= 8),
        "weekday_holiday": holiday and day.weekday() != 6,
    }


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    pairs = sorted(zip(values, weights))
    half = sum(w for _, w in pairs) / 2.0
    total = 0.0
    for index, (value, weight) in enumerate(pairs):
        total += weight
        if total > half + 1e-12:
            return value
        if abs(total - half) <= 1e-12 and index + 1 < len(pairs):
            return (value + pairs[index + 1][0]) / 2.0
    return pairs[-1][0]


def _level(values: Sequence[float], weights: Sequence[float], estimator: str) -> float:
    median = weighted_median(values, weights)
    if estimator == "mediana":
        return median
    kept = [(v, w) for v, w in zip(values, weights) if abs(v - median) <= OUTLIER_LOG]
    if not kept:
        return median
    return sum(v * w for v, w in kept) / sum(w for _, w in kept)


def _group_offsets(neutral: Mapping[date, float], groups: Mapping[date, str]) -> dict[str, float]:
    """Diferencia de cada tipo de día frente a los hábiles de su misma semana.

    Comparar dentro de la semana evita que un cambio de nivel (división de mercado) contamine la diferencia.
    """

    weekdays = {d: z for d, z in neutral.items() if groups[d] not in ("sabado", "domingo_festivo")}
    differences: dict[str, list[float]] = {}
    for day, value in neutral.items():
        week = [
            weekdays[day + timedelta(days=shift)]
            for shift in range(-WEEK_SPAN, WEEK_SPAN + 1)
            if day + timedelta(days=shift) in weekdays
        ]
        if len(week) >= 3:
            differences.setdefault(groups[day], []).append(value - weighted_median(week, [1.0] * len(week)))
    return {group: weighted_median(v, [1.0] * len(v)) for group, v in differences.items()}


def forecast(
    model: ClimateModel,
    method_id: int,
    *,
    targets: Sequence[date],
    observed: Mapping[date, float],
    temperatures: Mapping[str, Mapping[date, float]],
    holidays: AbstractSet[date],
    scenario: int,
) -> list[float]:
    """Pronóstico para ``targets`` (mismas unidades que ``observed``).

    ``observed`` es la demanda conocida hasta el corte; ``temperatures`` es ``{ciudad: {fecha: °C media}}`` con
    lo que haya en la base (histórico y, opcionalmente, futuro). Los ``targets`` no pueden estar en ``observed``.
    """

    if method_id not in METHOD_CITIES:
        raise ValueError("method_id debe ser 2 o 3")
    if scenario not in SCENARIO_OFFSET:
        raise ValueError("scenario debe ser 0, 1 o 2")
    history = {d: float(v) for d, v in observed.items() if v is not None and isfinite(float(v)) and float(v) > 0}
    if not history:
        raise ValueError("No hay datos históricos para realizar la predicción")

    design = model.design
    beta = model.beta[method_id]
    effects = model.calendar_effects[method_id]
    last_observed = max(history)

    def measured(city: str, day: date) -> float | None:
        value = temperatures.get(city, {}).get(day)
        return float(value) if value is not None and isfinite(float(value)) else None

    def recent_anomaly(city: str) -> float:
        values = []
        for back in range(design.anomaly_days):
            day = last_observed - timedelta(days=back)
            value = measured(city, day)
            if value is not None:
                values.append(value - model.climatology[city][day.month]["p50"])
        return sum(values) / len(values) if values else 0.0

    anomaly = {city: recent_anomaly(city) for city in beta}

    def temperature(city: str, day: date) -> float:
        value = measured(city, day)
        if value is None:
            value = model.climatology[city][day.month]["p50"]
            if day > last_observed:
                value += anomaly[city] * exp(-(day - last_observed).days / design.anomaly_decay_days)
        if day > last_observed:
            value = float(value) + model.offset(city, day.month, scenario)
        return float(value)

    def effective(day: date) -> float:
        return sum(
            coefficient * temperature(city, day - timedelta(days=lag))
            for city, coefficients in beta.items()
            for lag, coefficient in enumerate(coefficients)
        )

    def calendar_term(day: date) -> float:
        if not design.calendar:
            return 0.0
        return sum(effects[term] for term, active in calendar_flags(day, holidays).items() if active)

    ordered = sorted(history)
    neutral = {d: log(history[d]) - effective(d) - calendar_term(d) for d in ordered[-design.history_days:]}
    groups = {d: day_group(d, holidays) for d in neutral}
    recent = ordered[-design.window_days:]

    def weight(day: date) -> float:
        return 0.5 ** ((last_observed - day).days / design.half_life_days)

    def level_of(days: Sequence[date], shift: Mapping[str, float] | None = None) -> float:
        values = [neutral[d] - (shift or {}).get(groups[d], 0.0) for d in days]
        return _level(values, [weight(d) for d in days], design.estimator)

    levels: dict[str, float] = {}

    offsets = _group_offsets(neutral, groups) if design.grouping == "mixto" else {}
    if offsets:
        # Diferencia entre tipos de día con la ventana larga; un solo nivel con la reciente.
        known = [d for d in recent if groups[d] in offsets] or recent
        fallback = level_of(known, offsets)
        levels = {group: fallback + value for group, value in offsets.items()}
        for group in {groups[d] for d in recent} - set(offsets):
            levels[group] = level_of([d for d in recent if groups[d] == group])
    else:
        for group in {groups[d] for d in recent}:
            levels[group] = level_of([d for d in recent if groups[d] == group])
        fallback = level_of(recent)

    return [
        exp(levels.get(day_group(day, holidays), fallback) + effective(day) + calendar_term(day))
        for day in targets
    ]
