"""Demanda operativa adelantada (``operational.py``): guardas y estimación."""

from datetime import date, timedelta

import pytest

from api.services.mpm_legacy import operational as op

START = date(2026, 6, 1)


def _series(days, value=30e6, ratio=1.05):
    commercial = {START + timedelta(days=i): value + (i % 3) * 1e5 for i in range(days)}
    operational = {d: v / ratio for d, v in commercial.items()}
    return commercial, operational


def _hours(value=20.0):
    return [value] * 24


def test_estimate_uses_the_median_ratio_of_the_window():
    commercial, operational = _series(20)
    last = max(commercial)
    for lead in (1, 2, 3):
        operational[last + timedelta(days=lead)] = 28e6 / 1.05 * (1 + 0.01 * lead)
    targets = [last + timedelta(days=i) for i in (1, 2, 3, 4)]
    result = op.estimate(commercial, operational, targets)
    assert sorted(result) == targets[:3]  # el día 4 no tiene dato operativo
    for lead, day in enumerate(targets[:3], 1):
        assert result[day] == pytest.approx(28e6 * (1 + 0.01 * lead))


def test_unstable_ratio_switches_the_estimate_off():
    commercial, operational = _series(20)
    last = max(commercial)
    for i in range(5):  # cambio de nivel comercial (división de mercado): la razón cae 28 %
        commercial[last - timedelta(days=i)] *= 0.72
    operational[last + timedelta(days=1)] = 28e6
    assert op.estimate(commercial, operational, [last + timedelta(days=1)]) == {}


def test_a_small_noise_keeps_it_on():
    commercial, operational = _series(20)
    last = max(commercial)
    commercial[last - timedelta(days=3)] *= 1.03
    operational[last + timedelta(days=1)] = 28e6
    assert op.estimate(commercial, operational, [last + timedelta(days=1)])


def test_needs_enough_days_in_the_window():
    commercial, operational = _series(20)
    last = max(commercial)
    operational[last + timedelta(days=1)] = 28e6
    for i in range(1, 8):
        del operational[last - timedelta(days=i)]
    assert op.estimate(commercial, operational, [last + timedelta(days=1)]) == {}


def test_lead_limit_and_implausible_days():
    commercial, operational = _series(20)
    last = max(commercial)
    operational[last + timedelta(days=1)] = 28e6
    operational[last + timedelta(days=2)] = 5e6  # dato operativo truncado
    operational[last + timedelta(days=20)] = 28e6
    targets = [last + timedelta(days=i) for i in (1, 2, 20)]
    assert sorted(op.estimate(commercial, operational, targets)) == [targets[0]]


def test_days_not_after_the_last_commercial_day_are_never_estimated():
    commercial, operational = _series(20)
    last = max(commercial)
    assert op.estimate(commercial, operational, [last, last - timedelta(days=2)]) == {}


def test_empty_inputs():
    assert op.estimate({}, {}, [START]) == {}
    commercial, _ = _series(20)
    assert op.estimate(commercial, {}, [START]) == {}


def test_complete_days_requires_every_ucp_and_24_valid_hours():
    day, next_day, third = date(2026, 11, 1), date(2026, 11, 2), date(2026, 11, 3)
    rows = [
        ("A", day, _hours(10)), ("B", day, _hours(5)),
        ("A", next_day, _hours(10)),  # falta B
        ("A", third, _hours(10)), ("B", third, _hours(5)[:23] + [0.0]),  # una hora inválida
        ("A", date(2026, 11, 4), _hours(10)), ("B", date(2026, 11, 4), _hours(5)[:23] + [None]),
    ]
    assert op.complete_days(rows) == {day: (10 + 5) * 24 * 1000.0}


def test_complete_days_ignores_nan_and_short_rows():
    day = date(2026, 11, 1)
    assert op.complete_days([("A", day, _hours(10)[:23])]) == {}
    assert op.complete_days([("A", day, _hours(10)[:23] + [float("nan")])]) == {}
    assert op.complete_days([]) == {}


@pytest.mark.parametrize("value,expected", [("off", False), ("OFF", False), ("0", False), ("false", False),
                                            ("", True), ("on", True)])
def test_environment_switch(monkeypatch, value, expected):
    monkeypatch.setenv(op.ENV_SWITCH, value)
    assert op.enabled() is expected
    monkeypatch.delenv(op.ENV_SWITCH)
    assert op.enabled() is True


def _history(days=30, bad=None):
    """Tres ucp (A grande, B mediana, C pequeña) durante ``days`` días; ``bad`` = {(ucp, día): hora}."""
    rows = []
    for i in range(days):
        day = START + timedelta(days=i)
        for ucp, level in (("A", 500.0), ("B", 400.0), ("C", 20.0)):
            hours = _hours(level)
            if bad and (ucp, day) in bad:
                hours[7] = bad[(ucp, day)]
            rows.append((ucp, day, hours))
    return rows


def test_absurd_hour_of_a_material_ucp_discards_the_whole_day():
    day = START + timedelta(days=10)
    result = op.complete_days(_history(bad={("A", day): 1500.0}))
    assert day not in result and len(result) == 29
    assert op.complete_days(_history(bad={("A", day): 100.0}))  # 0,2x también es absurdo
    assert day not in op.complete_days(_history(bad={("A", day): 100.0}))


def test_noise_in_a_small_ucp_is_not_absurd_for_the_total():
    day = START + timedelta(days=10)
    result = op.complete_days(_history(bad={("C", day): 50.0}))  # 2,5x, pero ~3 % de la hora
    assert day in result and len(result) == 30


def test_moderate_deviation_is_kept():
    day = START + timedelta(days=10)
    assert day in op.complete_days(_history(bad={("A", day): 800.0}))  # 1,6x


def test_estimate_far_from_the_commercial_level_of_its_type_is_dropped():
    commercial, operational = _series(40)
    last = max(commercial)
    day = last + timedelta(days=1)
    operational[day] = 38e6 / 1.05  # +27 % sobre lo habitual y dentro del 40 % de la ventana operativa
    assert op.estimate(commercial, operational, [day]) == {}
    operational[day] = 33e6 / 1.05  # +10 %
    assert day in op.estimate(commercial, operational, [day])
