"""Limpieza del clima horario de la ruta MPM."""

from datetime import date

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
        ("2026-05-01", [31.0] * 24, [80.0] * 24, [1.0] * 24),
        ("2026-05-02", _day(), [80.0] * 24, [1.0] * 24),
    ])
    daily = climate_clean.daily_climate(raw)
    assert list(daily) == ["2026-05-01", "2026-05-02"]
    assert daily["2026-05-01"]["temp_avg"] == 31.0


def test_copied_profiles_are_flagged_and_hidden_from_the_model_only():
    copied = _day(24.0)
    raw = _raw([
        ("2026-12-01", _day(28.0), [80.0] * 24, [1.0] * 24),
        ("2026-12-02", copied, [80.0] * 24, [1.0] * 24),
        ("2026-12-03", copied, [80.0] * 24, [1.0] * 24),
    ])
    daily = climate_clean.daily_climate(raw)
    assert [daily[d]["repeated"] for d in daily] == [False, True, True]
    assert list(climate_clean.model_temperatures(daily)) == [date(2026, 12, 1)]
    aligned = climate_clean.align(daily, ["2026-12-03", "2026-12-09"])
    assert aligned["temp_avg"][0] is not None and aligned["temp_avg"][1] is None
    assert set(aligned) == set(climate_clean.FIELDS)
