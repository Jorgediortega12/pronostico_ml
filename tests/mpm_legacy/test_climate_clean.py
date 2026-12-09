"""Limpieza del clima horario de la ruta MPM."""

from datetime import date

import pytest

from api.services.mpm_legacy import climate_clean

SAMPLED = climate_clean.SAMPLED_HOURS


def _day(base=28.0):
    return [base + (hour % 5) * 0.2 for hour in range(24)]


def _raw(rows):
    return {
        "lista_fechas": [r[0] for r in rows],
        "temperaturas": [r[1] for r in rows],
        "humedades": [r[2] for r in rows],
        "velocidades": [r[3] for r in rows],
    }


def test_zeros_and_nan_are_ignored():
    temps = [0.0, float("nan"), None] + [30.0] * 21
    result = climate_clean.clean_day(temps, [80.0] * 24, [2.0] * 24)
    assert result["temp_avg"] == 30.0
    assert result["temp_min"] == 30.0


def test_day_without_values_gives_none_not_error():
    result = climate_clean.clean_day([0.0] * 24, [0.0] * 24, [0.0] * 24)
    assert result["temp_avg"] is None and result["vel_max"] is None


def test_junk_day_keeps_only_every_third_hour():
    temps = [26.0] * 24
    hums = [26.0] * 24
    vels = [9.0] * 24
    for hour in SAMPLED:
        temps[hour], hums[hour], vels[hour] = 30.0, 80.0, 2.0
    assert climate_clean.is_junk_day(temps, hums)
    result = climate_clean.clean_day(temps, hums, vels)
    assert result["temp_avg"] == 30.0
    assert result["hum_avg"] == 80.0
    assert result["vel_avg"] == 2.0


def test_junk_threshold_is_eight_hours():
    temps, hums = [28.0] * 24, [80.0] * 24
    hums[:7] = temps[:7]
    assert not climate_clean.is_junk_day(temps, hums)
    hums[7] = temps[7]
    assert climate_clean.is_junk_day(temps, hums)


def test_missing_hours_do_not_count_as_junk():
    assert not climate_clean.is_junk_day([0.0] * 24, [0.0] * 24)


def test_duplicated_rows_give_one_value_per_date_and_prefer_the_complete_one():
    partial = [29.0] * 6 + [0.0] * 18
    raw = _raw([
        ("2026-05-01", partial, [80.0] * 24, [1.0] * 24),
        ("2026-05-01", _day(31.0), [80.0] * 24, [1.0] * 24),
        ("2026-05-02", _day(), [80.0] * 24, [1.0] * 24),
    ])
    daily = climate_clean.daily_climate(raw)
    assert list(daily) == ["2026-05-01", "2026-05-02"]
    assert daily["2026-05-01"]["temp_avg"] == pytest.approx(sum(_day(31.0)) / 24, abs=0.01)


def test_copied_profiles_are_flagged_and_hidden_from_the_model_only():
    copied = _day(24.0)
    raw = _raw([
        ("2026-12-01", _day(28.0), [80.0] * 24, [1.0] * 24),
        ("2026-12-02", copied, [80.0] * 24, [1.0] * 24),
        ("2026-12-03", copied, [80.0] * 24, [1.0] * 24),
    ])
    daily = climate_clean.daily_climate(raw)
    # El primer día del tramo repetido es el original y se conserva; solo se anulan las copias.
    assert [daily[d]["repeated"] for d in daily] == [False, False, True]
    assert list(climate_clean.model_temperatures(daily)) == [date(2026, 12, 1), date(2026, 12, 2)]
    # También lo que se publica (y recibe el método 1): las copias salen sin clima.
    aligned = climate_clean.align(daily, ["2026-12-02", "2026-12-03", "2026-12-09"])
    assert aligned["temp_avg"][0] is not None and aligned["temp_avg"][1:] == [None, None]
    assert all(aligned[field][1] is None for field in climate_clean.FIELDS)
    assert all(aligned[field][0] is not None for field in ("temp_avg", "hum_avg", "vel_avg"))
    assert set(aligned) == set(climate_clean.FIELDS)


def test_long_run_of_copies_keeps_only_the_first_day():
    copied = _day(24.0)
    raw = _raw([(f"2026-05-{d:02d}", copied, [80.0] * 24, [1.0] * 24) for d in range(4, 9)])
    daily = climate_clean.daily_climate(raw)
    assert [daily[d]["repeated"] for d in daily] == [False, True, True, True, True]
    assert list(climate_clean.model_temperatures(daily)) == [date(2026, 5, 4)]


def _junk(good_hours):
    """Día con el fallo del proveedor: humedad == temperatura salvo en ``good_hours``."""
    temps = [26.0 + (h % 4) * 0.5 for h in range(24)]
    hums = list(temps)
    for hour in good_hours:
        hums[hour] = 85.0
    return temps, hums, [2.0] * 24


def test_equal_humidity_is_discarded_even_among_the_sampled_hours():
    # 28-nov-2026: de p3,...,p24 solo p3, p6, p9 y p24 tienen humedad real; el resto repite la temperatura.
    temps, hums, vels = _junk([2, 5, 8, 23])
    assert climate_clean.is_junk_day(temps, hums)
    assert climate_clean.clean_day(temps, hums, vels)["temp_avg"] is None  # sin horas de la tarde

    temps, hums, vels = _junk([2, 5, 8, 11, 14, 17, 20, 23])
    assert climate_clean.clean_day(temps, hums, vels)["temp_avg"] is not None
    # Una hora muestreada con humedad == temperatura no entra al promedio.
    hums[8] = temps[8]
    result = climate_clean.clean_day(temps, hums, vels)
    expected = [temps[h] for h in (2, 5, 11, 14, 17, 20, 23)]
    assert result["temp_avg"] == pytest.approx(sum(expected) / 7, abs=0.01)


def test_day_with_every_hour_equal_has_no_climate():
    temps = [27.0 + (h % 3) for h in range(24)]
    assert climate_clean.clean_day(temps, list(temps), [1.0] * 24)["temp_avg"] is None


def test_partial_days_need_enough_hours_spread_over_the_day():
    morning = [28.0 + h * 0.1 for h in range(12)] + [0.0] * 12
    assert climate_clean.clean_day(morning, [80.0] * 24, [1.0] * 24)["temp_avg"] is None
    five = [28.0, 0, 0, 0, 0, 0, 29.0, 0, 0, 0, 0, 0, 30.0, 0, 0, 0, 0, 0, 29.5, 0, 0, 0, 0, 28.7]
    assert climate_clean.clean_day(five, [80.0] * 24, [1.0] * 24)["temp_avg"] is None  # 5 horas
    six = list(five)
    six[1] = 28.2
    assert climate_clean.clean_day(six, [80.0] * 24, [1.0] * 24)["temp_avg"] == pytest.approx(sum([28.0, 28.2, 29.0, 30.0, 29.5, 28.7]) / 6, abs=0.01)
    # Una variable ausente no anula el día (solo cuenta la temperatura).
    assert climate_clean.clean_day(six, [0.0] * 24, [0.0] * 24)["temp_avg"] is not None


def test_flat_day_has_no_climate():
    flat = [28.5] * 24  # 24-abr-2026
    daily = climate_clean.daily_climate(_raw([("2026-04-24", flat, [80.0] * 24, [1.0] * 24)]))
    assert daily["2026-04-24"]["temp_avg"] is None and daily["2026-04-24"]["hum_avg"] is None
    assert climate_clean.model_temperatures(daily) == {}


def test_healthy_days_are_untouched():
    day = _day(28.0)
    result = climate_clean.clean_day(day, [80.0 + h % 3 for h in range(24)], [2.0] * 24)
    assert result["temp_avg"] == pytest.approx(sum(day) / 24, abs=0.01)
    assert result["hum_max"] == 82.0
