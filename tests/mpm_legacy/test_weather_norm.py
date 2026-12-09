"""Modelo climático MPM (métodos 2 y 3) y su artefacto."""

import json
from dataclasses import asdict
from datetime import date, timedelta
from math import exp, log

import pytest

from api.services.mpm_legacy import weather_norm as wn
from training.mpm_climate import calibrate

LAST = date(2025, 6, 10)
TARGETS = [LAST + timedelta(days=i) for i in range(1, 21)]
HOLIDAYS = {date(2025, 6, 23), date(2025, 6, 30)}


@pytest.fixture(scope="module")
def model():
    return wn.load_model()


def _history(days=120, level=2.4e7):
    factor = {5: 0.92, 6: 0.85}
    return {
        LAST - timedelta(days=i): level * factor.get((LAST - timedelta(days=i)).weekday(), 1.0)
        for i in range(days)
    }


def _temps(value=28.0, until=TARGETS[-1]):
    days = [date(2025, 1, 1) + timedelta(days=i) for i in range((until - date(2025, 1, 1)).days + 1)]
    return {city: {d: value for d in days} for city in ("bolivar", "cordoba_sucre")}


def _run(model, method, scenario, temps=None, observed=None, targets=TARGETS):
    return wn.forecast(
        model, method, targets=targets, observed=observed or _history(),
        temperatures=_temps() if temps is None else temps, holidays=HOLIDAYS, scenario=scenario,
    )


def test_artifact_is_physical(model):
    for method in (2, 3):
        betas = model.beta[method]
        assert all(b >= 0 for series in betas.values() for b in series)
        assert 0.03 < sum(sum(series) for series in betas.values()) < 0.09
    for city in ("bolivar", "cordoba_sucre"):
        for month in range(1, 13):
            assert model.offset(city, month, 0) > model.offset(city, month, 1) == 0.0 > model.offset(city, month, 2)


@pytest.mark.parametrize("method", [2, 3])
@pytest.mark.parametrize("with_future_temps", [True, False])
def test_hot_above_sunny_above_cool_on_every_future_day(model, method, with_future_temps):
    temps = _temps() if with_future_temps else _temps(until=LAST)
    hot, sunny, cool = (_run(model, method, s, temps=temps) for s in (0, 1, 2))
    assert all(h > s > c > 0 for h, s, c in zip(hot, sunny, cool))


@pytest.mark.parametrize("method", [2, 3])
@pytest.mark.parametrize("scenario", [0, 2])
def test_scenario_magnitude_is_beta_times_offset(model, method, scenario):
    base = _run(model, method, 1)
    changed = _run(model, method, scenario)
    for index, day in enumerate(TARGETS):
        expected = sum(
            coefficient * model.offset(city, (day - timedelta(days=lag)).month, scenario)
            for city, series in model.beta[method].items()
            for lag, coefficient in enumerate(series)
            if day - timedelta(days=lag) > LAST  # los rezagos observados van sin offset
        )
        assert log(changed[index] / base[index]) == pytest.approx(expected, abs=1e-12)


def test_flat_history_and_temperature_reproduce_the_level(model):
    observed = {LAST - timedelta(days=i): 2.4e7 for i in range(60)}
    temps = _temps()
    prediction = _run(model, 2, 1, temps=temps, observed=observed, targets=[date(2025, 6, 11)])
    assert prediction[0] == pytest.approx(2.4e7, rel=1e-9)


def test_hotter_reference_days_lower_the_neutral_level(model):
    temps = _temps(28.0)
    hot_past = _temps(28.0)
    for day in _history():
        for city in hot_past:
            hot_past[city][day] = 30.0
    target = [date(2025, 6, 17)]
    assert _run(model, 2, 1, temps=hot_past, targets=target)[0] < _run(model, 2, 1, temps=temps, targets=target)[0]


def test_missing_temperature_falls_back_to_month_median(model):
    empty = {"bolivar": {}, "cordoba_sucre": {}}
    median = {
        city: {d: model.climatology[city][d.month]["p50"] for d in _temps()[city]}
        for city in empty
    }
    assert _run(model, 3, 0, temps=empty) == pytest.approx(_run(model, 3, 0, temps=median))


def test_recent_anomaly_persists_and_fades_without_future_temperature(model):
    hot = _temps(until=LAST)
    for city in hot:
        for day in hot[city]:
            hot[city][day] = model.climatology[city][day.month]["p50"] + 1.0
    neutral_future = {
        city: {**hot[city], **{d: model.climatology[city][d.month]["p50"] for d in TARGETS}} for city in hot
    }
    ratio = [p / n for p, n in zip(_run(model, 2, 1, temps=hot), _run(model, 2, 1, temps=neutral_future))]
    assert ratio[0] > ratio[-1] > 1.0


def test_prediction_scales_with_demand_units(model):
    full = _run(model, 3, 1)
    split = _run(model, 3, 1, observed={d: v * 0.7 for d, v in _history().items()})
    assert split == pytest.approx([v * 0.7 for v in full])


def test_outlier_and_non_positive_demand_do_not_break_the_level(model):
    observed = _history()
    observed[LAST - timedelta(days=1)] = 1.0e5  # carga incompleta
    observed[LAST - timedelta(days=2)] = 0.0
    clean = _run(model, 2, 1)
    assert _run(model, 2, 1, observed=observed) == pytest.approx(clean, rel=0.01)


def test_weekend_and_holiday_levels_are_separate(model):
    by_day = dict(zip(TARGETS, _run(model, 2, 1)))
    assert by_day[date(2025, 6, 18)] > by_day[date(2025, 6, 21)] > by_day[date(2025, 6, 22)]
    assert by_day[date(2025, 6, 23)] < by_day[date(2025, 6, 16)] * 0.9


def test_short_history_still_predicts(model):
    values = _run(model, 2, 1, observed={LAST: 2.4e7})
    assert len(values) == len(TARGETS) and all(v > 0 for v in values)


@pytest.mark.parametrize("grouping", wn.GROUPINGS)
@pytest.mark.parametrize("estimator", wn.ESTIMATORS)
def test_every_design_keeps_the_scenario_order(model, grouping, estimator):
    variant = wn.ClimateModel(
        wn.Design(grouping=grouping, estimator=estimator), model.beta, model.calendar_effects, model.climatology
    )
    hot, sunny, cool = (_run(variant, 2, s) for s in (0, 1, 2))
    assert all(h > s > c for h, s, c in zip(hot, sunny, cool))
    ratio = exp(log(hot[5] / cool[5]))
    assert 1.01 < ratio < 1.12


def test_invalid_inputs_raise(model):
    with pytest.raises(ValueError):
        _run(model, 1, 1)
    with pytest.raises(ValueError):
        _run(model, 2, 7)
    with pytest.raises(ValueError):
        wn.forecast(model, 2, targets=TARGETS, observed={}, temperatures=_temps(), holidays=set(), scenario=1)


def test_artifact_with_negative_beta_is_rejected():
    data = json.loads(wn.ARTIFACT_PATH.read_text(encoding="utf-8"))
    data["methods"]["3"]["beta"]["cordoba_sucre"][0] = -0.01
    with pytest.raises(ValueError):
        wn.model_from_dict(data)


def test_weighted_median():
    assert wn.weighted_median([1.0, 2.0, 3.0], [1, 1, 1]) == 2.0
    assert wn.weighted_median([1.0, 2.0], [1, 1]) == 1.5
    assert wn.weighted_median([1.0, 2.0, 3.0], [1, 1, 10]) == 3.0


@pytest.mark.parametrize("days_after_break", [10, 45, 46, 60, 85])
def test_market_split_does_not_distort_weekend_levels(model, days_after_break):
    observed = {
        d: v * (0.7 if (LAST - d).days < days_after_break else 1.0) for d, v in _history(200).items()
    }
    expected = _run(model, 2, 1, observed={d: v * 0.7 for d, v in _history(200).items()})
    assert _run(model, 2, 1, observed=observed) == pytest.approx(expected, rel=0.01)


def _daily_series(first=date(2011, 1, 1), last=date(2025, 12, 31)):
    """Media mensual = 28 + efecto del año (-1..1) y ruido diario grande que no debe contar."""
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    return {d: 28.0 + ((d.year % 5) - 2) * 0.5 + (3.0 if d.day % 2 else -3.0) for d in days}


def test_scenario_offsets_follow_monthly_mean_variability():
    row = calibrate.climatology({"bolivar": _daily_series()}, date(2025, 12, 31))["bolivar"]["6"]
    assert 0.3 < row["offset_caluroso"] < 1.2 and -1.2 < row["offset_fresco"] < -0.3
    assert row["n_meses"] == 45


def test_scenario_offsets_keep_the_order_without_variability():
    flat = {d: 28.0 for d in _daily_series()}
    row = calibrate.climatology({"bolivar": flat}, date(2025, 12, 31))["bolivar"]["1"]
    assert row["offset_caluroso"] == calibrate.MIN_SCENARIO_OFFSET == -row["offset_fresco"]


def test_climatology_ignores_data_after_the_end_and_short_months():
    series = _daily_series()
    end = date(2021, 12, 31)
    altered = {d: (v + 10.0 if d > end else v) for d, v in series.items()}
    altered.update({date(2010, 6, d): 60.0 for d in range(1, 20)})  # 19 días: no cuenta
    assert (calibrate.climatology({"bolivar": altered}, end)["bolivar"]["6"]["offset_caluroso"]
            == calibrate.climatology({"bolivar": series}, end)["bolivar"]["6"]["offset_caluroso"])


def test_production_design_has_a_single_source(model):
    assert model.design == wn.Design()
    assert calibrate.DESIGN == asdict(wn.Design())


def test_past_gaps_do_not_receive_the_scenario(model):
    observed = _history()
    gap = LAST - timedelta(days=4)
    del observed[gap]
    hot, cool = (_run(model, 3, s, observed=observed, targets=[gap]) for s in (0, 2))
    assert hot == cool
