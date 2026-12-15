"""Postprocesamiento ENSO para ids 1-3 (`api/services/forecast_enso.py`), método de sensibilidad al ONI.

Pruebas puras (historia sintética con sensibilidad conocida) + integración con la BD local (se omite si no hay BD).
El total anual PUEDE cambiar: el factor se multiplica directo sobre cada mes con fase, sin renormalizar.
"""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pandas as pd
import pytest

from api.services import forecast_enso as fe

PHASES = ("NIÑO", "NIÑA", "NORMAL")
_ONI = {"NIÑO": 0.9, "NIÑA": -0.8, "NORMAL": -0.1}
_SEASON = np.array([1.00, 0.97, 1.02, 1.05, 1.08, 1.04, 1.03, 1.06, 1.07, 1.05, 1.01, 0.98])


def _hist(beta=0.02, years=range(2008, 2022), temp_per_oni=0.4, with_temp=True):
    """Historia sintética de años completos: ONI = fase cíclica por año + oscilación mensual; demanda =
    nivel * tendencia * estacionalidad * exp(beta * ONI) (sensibilidad VERDADERA ``beta`` en todos los meses)."""
    rows = []
    for y in years:
        fase = ("NIÑO", "NIÑA", "NORMAL")[(y - 2008) % 3]
        for m in range(1, 13):
            oni = _ONI[fase] + 0.25 * np.sin(m + y)
            demand = 1000.0 * np.exp(0.02 * (y - 2008)) * _SEASON[m - 1] * np.exp(beta * oni)
            rows.append({"year": y, "month": m, "oni_actual": oni, "demand_value": demand,
                         "temp_mean_mes": (27.0 + _SEASON[m - 1] + temp_per_oni * oni) if with_temp else np.nan})
    h = pd.DataFrame(rows)
    h["demand_percentage"] = h["demand_value"] / h.groupby("year")["demand_value"].transform("sum")
    return h


def _monthly(year=2027, value=100.0, start=1):
    fechas = pd.date_range(f"{year}-{start:02d}-01", f"{year}-12-01", freq="MS")
    return pd.DataFrame({"fecha": fechas, "prediccion": value})


def _apply(monthly, fases, model_id=1, hist=None, years=None, ytp=(2027,), **kw):
    years = {2026: 1000, 2027: int(monthly["prediccion"].sum())} if years is None else years
    return fe.apply_enso_adjustment(
        monthly, model_id, fases, _hist() if hist is None else hist,
        years=years, years_to_predict=list(ytp), **kw)


@pytest.mark.parametrize("fases", [None, {}])
def test_identidad_sin_fases(fases):
    m = _monthly()
    out, years, growth, info = _apply(m, fases)
    pd.testing.assert_frame_equal(out, m)
    assert info is None
    assert years == {2026: 1000, 2027: 1200}
    assert growth == {2027: pytest.approx(0.2)}


@pytest.mark.parametrize("mid", [1, 2])
def test_ids_1_2_aplican_por_defecto(mid):
    out, _, _, info = _apply(_monthly(), {"2027-03": "NIÑO"}, model_id=mid)
    assert info["activo"] and out.loc[2, "prediccion"] != 100.0


def test_id3_sarimax_apagado_por_defecto_y_con_interruptor(monkeypatch):
    monkeypatch.delenv("FORECAST_ENSO_POST_SARIMAX", raising=False)
    m = _monthly()
    out, years, growth, info = _apply(m, {"2027-03": "NIÑO"}, model_id=3)
    pd.testing.assert_frame_equal(out, m)
    assert info["activo"] is False and "FORECAST_ENSO_POST_SARIMAX" in info["motivo"]
    assert years == {2026: 1000, 2027: 1200} and growth == {2027: pytest.approx(0.2)}
    assert fe.enso_post_skip_reason(3) and fe.enso_post_skip_reason(1) is None
    monkeypatch.setenv("FORECAST_ENSO_POST_SARIMAX", "on")
    out, _, _, info = _apply(m, {"2027-03": "NIÑO"}, model_id=3)
    assert info["activo"] is True and out.loc[2, "prediccion"] != 100.0


def test_orden_nina_normal_nino_en_el_mismo_mes():
    vals = {}
    for fase in PHASES:
        out, _, _, info = _apply(_monthly(), {"2027-06": fase})
        vals[fase] = float(out.loc[5, "prediccion"])
        assert info["meses"][0]["fase"] == fase
    assert vals["NIÑA"] <= vals["NORMAL"] <= vals["NIÑO"]
    assert vals["NIÑO"] > 100.0  # Niño sube
    assert vals["NIÑA"] < 100.0  # Niña baja


def test_normal_es_neutra_y_nunca_mueve_el_mes():
    m = _monthly()
    out, years, _, info = _apply(m, {f"2027-{mes:02d}": "NORMAL" for mes in range(1, 13)})
    pd.testing.assert_frame_equal(out, m)
    assert years[2027] == 1200
    assert all(r["factor"] == 1.0 and r["efecto_pct"] == 0.0 and not r["tope_aplicado"] for r in info["meses"])
    assert info["total_anual"]["2027"]["delta_pct"] == 0.0


def test_total_anual_cambia_solo_por_los_meses_con_fase():
    m = _monthly()
    out, years, growth, info = _apply(m, {"2027-03": "NIÑO", "2027-07": "NIÑO"})
    cambiados = np.flatnonzero(~np.isclose(out["prediccion"], m["prediccion"]))
    assert list(cambiados) == [2, 6]
    assert (out.loc[[2, 6], "prediccion"] > 100.0).all()          # un mes Niño sube
    delta = float(out["prediccion"].sum() - m["prediccion"].sum())
    assert delta > 0                                               # y el total anual sube (no se renormaliza)
    assert years[2027] == int(1200 + delta)
    assert years[2026] == 1000
    ta = info["total_anual"]["2027"]
    assert ta["antes"] == 1200 and ta["despues"] == years[2027] and ta["delta_pct"] > 0
    assert growth[2027] == pytest.approx((years[2027] - 1000) / 1000)


def test_factor_es_exp_beta_por_delta_oni():
    h = _hist()
    sens = fe.estimate_enso_sensitivity(h)
    assert sens["beta"][5] == pytest.approx(0.02, abs=2e-3)  # recupera la sensibilidad verdadera
    _, _, _, info = _apply(_monthly(), {"2027-05": "NIÑO", "2027-06": "NIÑA"}, hist=h)
    nino, nina = info["meses"]
    assert nino["factor_sin_tope"] == pytest.approx(np.exp(sens["beta"][5] * (0.9 + 0.1)), abs=1e-5)
    assert nina["factor_sin_tope"] == pytest.approx(np.exp(sens["beta"][6] * (-0.8 + 0.1)), abs=1e-5)
    assert nino["sensibilidad_pct_por_oni"] == pytest.approx(sens["beta"][5] * 100, abs=1e-3)
    assert info["modo"] == "sensibilidad_oni_sin_renormalizar_total_anual"


def test_nino_nunca_baja_y_nina_nunca_sube_en_ningun_mes():
    """Regresión del bug de producción (Niño en marzo bajaba marzo con el método de participaciones)."""
    for beta in (0.005, 0.02, 0.06):
        h = _hist(beta=beta)
        for fase, signo in (("NIÑO", 1), ("NIÑA", -1)):
            m = _monthly()
            out, _, _, info = _apply(m, {f"2027-{mes:02d}": fase for mes in range(1, 13)}, hist=h)
            ratio = out["prediccion"].to_numpy() / m["prediccion"].to_numpy()
            assert len(info["meses"]) == 12
            assert (signo * (ratio - 1.0) > 0).all(), (beta, fase, ratio)
            assert all(r["efecto_pct"] * signo > 0 for r in info["meses"])


def test_monotonia_nina_normal_nino_en_todos_los_meses():
    h = _hist(beta=0.03)
    for mes in range(1, 13):
        vals = {}
        for fase in PHASES:
            out, _, _, _ = _apply(_monthly(), {f"2027-{mes:02d}": fase}, hist=h)
            vals[fase] = float(out.loc[mes - 1, "prediccion"])
        assert vals["NIÑA"] <= vals["NORMAL"] <= vals["NIÑO"]
        assert vals["NORMAL"] == 100.0


def test_piso_beta_cero_sensibilidad_negativa_no_baja_nino_ni_sube_nina():
    h = _hist(beta=-0.03)  # demanda que BAJA con el ONI: a priori físico dice que no se aplica
    sens = fe.estimate_enso_sensitivity(h)
    assert sens["beta_pool"] < 0 and all(v == 0.0 for v in sens["beta"].values())
    m = _monthly()
    for fase in ("NIÑO", "NIÑA"):
        out, _, _, info = _apply(m, {f"2027-{mes:02d}": fase for mes in range(1, 13)}, hist=h)
        pd.testing.assert_frame_equal(out, m)
        assert info["activo"] is False and "no es positiva" in info["motivo"]  # M1: no "activo" con efecto 0 %


def test_delta_temp_c_informativo_y_none_sin_temperatura():
    h = _hist(temp_per_oni=0.4)
    _, _, _, info = _apply(_monthly(), {"2027-03": "NIÑO", "2027-04": "NIÑA", "2027-05": "NORMAL"}, hist=h)
    d = {r["fase"]: r["delta_temp_c"] for r in info["meses"]}
    assert d["NIÑO"] == pytest.approx(0.4 * 1.0, abs=0.02)      # ONI_fase - ONI_normal = 0.9 + 0.1
    assert d["NIÑA"] == pytest.approx(0.4 * -0.7, abs=0.02)
    assert d["NORMAL"] == 0.0
    # sin temperatura: ΔT None y el factor NO cambia (no depende de la temperatura)
    sin = _hist(with_temp=False)
    _, _, _, info_sin = _apply(_monthly(), {"2027-03": "NIÑO"}, hist=sin)
    assert info_sin["meses"][0]["delta_temp_c"] is None
    _, _, _, info_con = _apply(_monthly(), {"2027-03": "NIÑO"}, hist=h)
    assert info_sin["meses"][0]["factor"] == info_con["meses"][0]["factor"]
    # sin la columna de temperatura (historia mínima) tampoco falla
    _, _, _, info_col = _apply(_monthly(), {"2027-03": "NIÑO"}, hist=sin.drop(columns=["temp_mean_mes"]))
    assert info_col["meses"][0]["delta_temp_c"] is None and info_col["activo"] is True
    # mes con temperatura NaN solo en ese mes calendario: ΔT None solo allí
    parcial = _hist()
    parcial.loc[parcial["month"] == 3, "temp_mean_mes"] = np.nan
    _, _, _, info_p = _apply(_monthly(), {"2027-03": "NIÑO", "2027-04": "NIÑO"}, hist=parcial)
    assert info_p["meses"][0]["delta_temp_c"] is None and info_p["meses"][1]["delta_temp_c"] is not None


def test_estimate_enso_sensitivity_insuficiente_o_sin_columnas():
    assert fe.estimate_enso_sensitivity(None) is None
    assert fe.estimate_enso_sensitivity(_hist(years=range(2015, 2020))) is None  # 5 años < ENSO_SENS_MIN_YEARS
    assert fe.estimate_enso_sensitivity(_hist().drop(columns=["demand_value"])) is None
    plano = _hist().assign(oni_actual=0.3)  # ONI sin variación: no hay sensibilidad estimable
    assert fe.estimate_enso_sensitivity(plano) is None
    assert fe.estimate_enso_sensitivity(_hist(years=range(2015, 2021))) is not None  # exactamente 6 años


def test_tope_por_mes():
    h = _hist(beta=0.25)  # sensibilidad enorme: factor sin tope fuera de +-8 %
    out, _, _, info = _apply(_monthly(), {"2027-02": "NIÑO", "2027-04": "NIÑA"}, hist=h)
    f = {r["fase"]: r for r in info["meses"]}
    assert f["NIÑO"]["factor"] == pytest.approx(1 + fe.ENSO_POST_MAX_REL_CHANGE) and f["NIÑO"]["tope_aplicado"]
    assert f["NIÑA"]["factor"] == pytest.approx(1 - fe.ENSO_POST_MAX_REL_CHANGE) and f["NIÑA"]["tope_aplicado"]
    assert (out["prediccion"] / 100.0 - 1).abs().max() <= fe.ENSO_POST_MAX_REL_CHANGE + 1e-9
    assert abs(f["NIÑO"]["factor_sin_tope"] - 1) > fe.ENSO_POST_MAX_REL_CHANGE


def test_id4_no_se_aplica_dos_veces():
    m = _monthly()
    out, years, _, info = _apply(m, {"2027-03": "NIÑO"}, model_id=4)
    pd.testing.assert_frame_equal(out, m)
    assert info is None and years[2027] == 1200


def test_mes_fuera_de_rango_o_invalido_se_ignora():
    m = _monthly(start=4)  # pronóstico abr-dic 2027
    out, years, _, info = _apply(
        m, {"2027-02": "NIÑO", "2031-01": "NIÑO", "2027-08": "NIÑO", "xx": "NIÑO", "2027-09": "FOO"},
        years={2026: 1000, 2027: 900}, adjust_from=pd.Timestamp("2027-04-01"))
    assert [r["mes"] for r in info["meses"]] == ["2027-08"]
    assert {r["mes"] for r in info["meses_ignorados"]} == {"2027-02", "2031-01", "xx", "2027-09"}
    assert np.isclose(out["prediccion"], 100.0).sum() == len(m) - 1
    assert years[2027] > 900


def test_adjust_from_protege_meses_previos():
    m = _monthly()
    out, _, _, info = _apply(m, {"2027-02": "NIÑO"}, adjust_from=pd.Timestamp("2027-03-01"))
    pd.testing.assert_frame_equal(out, m)
    assert info["activo"] is False and info["meses_ignorados"][0]["mes"] == "2027-02"


def test_interruptor_off(monkeypatch):
    monkeypatch.setenv("FORECAST_ENSO_POST", "off")
    m = _monthly()
    out, years, _, info = _apply(m, {"2027-03": "NIÑO"})
    pd.testing.assert_frame_equal(out, m)
    assert info["activo"] is False and "FORECAST_ENSO_POST" in info["motivo"] and years[2027] == 1200
    monkeypatch.setenv("FORECAST_ENSO_POST", "on")
    assert _apply(m, {"2027-03": "NIÑO"})[3]["activo"] is True


def test_historia_insuficiente_no_ajusta():
    m = _monthly()
    for h in (None, _hist().iloc[0:0]):
        out, _, _, info = _apply(m, {"2027-03": "NIÑO"}, hist=h) if h is not None else \
            fe.apply_enso_adjustment(m, 1, {"2027-03": "NIÑO"}, None)
        pd.testing.assert_frame_equal(out, m)
        assert info["activo"] is False


def test_motivos_separados_historia_vs_oni_plano_vs_sensibilidad_no_positiva():
    m = _monthly()
    _, _, _, corta = _apply(m, {"2027-03": "NIÑO"}, hist=_hist(years=range(2016, 2021)))
    assert corta["activo"] is False and corta["motivo"].startswith("historia insuficiente")
    _, _, _, plano = _apply(m, {"2027-03": "NIÑO"}, hist=_hist().assign(oni_actual=0.3))
    assert plano["activo"] is False and "ONI no varía" in plano["motivo"] and "historia insuficiente" not in plano["motivo"]
    out, years, _, neg = _apply(m, {"2027-03": "NIÑO"}, hist=_hist(beta=-0.05))
    assert neg["activo"] is False and "no es positiva" in neg["motivo"] and "meses" not in neg
    pd.testing.assert_frame_equal(out, m)
    assert years[2027] == 1200


def test_exponente_acotado_no_da_inf_y_el_tope_se_aplica():
    sens = {"beta": {mm: 1e6 for mm in range(1, 13)}, "beta_pool": 1e6, "n_anios": 12, "meses_en_piso": 0,
            "temp_c_por_oni": {mm: None for mm in range(1, 13)}, "temp_c_por_oni_pool": None}
    import unittest.mock as um
    with um.patch.object(fe, "estimate_enso_sensitivity", lambda hist, *a, **k: sens):
        out, _, _, info = _apply(_monthly(), {"2027-03": "NIÑO", "2027-04": "NIÑA"})
    f = {r["fase"]: r for r in info["meses"]}
    assert len(info["meses"]) == 2 and not info.get("meses_ignorados")
    assert np.isfinite(f["NIÑO"]["factor_sin_tope"]) and f["NIÑO"]["factor"] == pytest.approx(1 + fe.ENSO_POST_MAX_REL_CHANGE)
    assert f["NIÑA"]["factor"] == pytest.approx(1 - fe.ENSO_POST_MAX_REL_CHANGE)
    assert np.isfinite(out["prediccion"]).all()


def test_diagnostico_y_texto_generado_desde_la_constante():
    _, _, _, info = _apply(_monthly(), {"2027-03": "NIÑO"})
    d = info["diagnostico"]
    assert d["n_anios"] == 14 and d["meses_en_piso"] == 0 and d["beta_pool"] == pytest.approx(0.02, abs=2e-3)
    _, _, _, neg_piso = _apply(_monthly(), {"2027-03": "NIÑO"}, hist=_hist(beta=0.02))
    texto = next(a["texto"] for a in info["advertencias"] if a["codigo"] == "mejora_con_fase_real")
    for k, v in fe.BACKTEST_MAPE_DELTA_PT.items():
        assert f"{fe._MODEL_NAMES[k]} {v + 0.0001:+.2f}".replace(".", ",") in texto  # cifra del texto = constante
    assert "no una mejora de precisión demostrada" in texto


def test_historia_con_pocos_anios_para_estimar_no_ajusta():
    corta = _hist(years=range(2016, 2021))  # 5 años completos < ENSO_SENS_MIN_YEARS
    m = _monthly()
    out, years, _, info = _apply(m, {"2027-03": "NIÑO"}, hist=corta)
    pd.testing.assert_frame_equal(out, m)
    assert info["activo"] is False and "historia insuficiente" in info["motivo"] and years[2027] == 1200


def test_nan_en_el_factor_no_contamina_la_prediccion(monkeypatch):
    sens_nan = {"beta": {m: float("nan") for m in range(1, 13)}, "beta_pool": float("nan"), "n_anios": 12, "meses_en_piso": 0,
                "temp_c_por_oni": {m: None for m in range(1, 13)}, "temp_c_por_oni_pool": None}
    monkeypatch.setattr(fe, "estimate_enso_sensitivity", lambda hist, *a, **k: sens_nan)
    m = _monthly()
    out, years, _, info = _apply(m, {"2027-03": "NIÑO", "2027-04": "NORMAL"})
    assert np.isfinite(out["prediccion"]).all()
    assert out.loc[2, "prediccion"] == 100.0 and years[2027] == 1200
    assert [r["mes"] for r in info["meses_ignorados"]] == ["2027-03"] and "no finito" in info["meses_ignorados"][0]["motivo"]
    assert [r["mes"] for r in info["meses"]] == ["2027-04"]  # NORMAL es neutra y no usa participaciones


def test_claves_duplicadas_del_mismo_mes_se_aplican_una_vez():
    m = _monthly()
    _, _, _, simple = _apply(m, {"2027-03": "NIÑO"})
    out, _, _, info = _apply(m, {"2027-3": "NIÑO", "2027-03": "NIÑO"})
    assert len(info["meses"]) == 1
    assert info["meses"][0]["factor"] == simple["meses"][0]["factor"]
    assert out.loc[2, "prediccion"] == pytest.approx(100.0 * simple["meses"][0]["factor"])
    assert [r["mes"] for r in info["meses_ignorados"]] == ["2027-3"]
    assert "duplicada" in info["meses_ignorados"][0]["motivo"]


def test_advertencias_validacion_y_total_sin_ajuste(monkeypatch):
    for mid, codigos in ((1, {"mejora_con_fase_real", "ipc_total"}),
                         (2, {"mejora_con_fase_real", "ipc_total"}),
                         (3, {"mejora_con_fase_real"})):
        monkeypatch.setenv("FORECAST_ENSO_POST_SARIMAX", "on")
        _, _, _, info = _apply(_monthly(), {"2027-03": "NIÑO"}, model_id=mid)
        assert {a["codigo"] for a in info["advertencias"]} == codigos
        assert "signo_difiere_id4" not in {a["codigo"] for a in info["advertencias"]}
        assert all(a["texto"] for a in info["advertencias"])
        assert info["validacion"]["mejora_demostrada"] is False
        assert info["validacion"]["evidencia"] and info["validacion"]["nota"]
        assert info["validacion"]["backtest_mape_delta_pt"] == {"1": 0.405, "2": 0.538, "3": 0.248}
    _, years, _, info = _apply(_monthly(), {"2027-03": "NIÑO"})
    assert info["total_anual_sin_ajuste_enso"] == {"2027": 1200}
    assert info["total_anual"]["2027"]["antes"] == 1200 and years[2027] != 1200


def test_total_sin_ajuste_incluye_anios_sin_cambio():
    m = _monthly(2027)
    _, _, _, info = _apply(m, {"2028-03": "NIÑO"}, years={2026: 1000, 2027: 1200, 2028: 1300}, ytp=(2027, 2028))
    assert info["total_anual_sin_ajuste_enso"] == {"2027": 1200, "2028": 1300}
    assert info["total_anual"] == {} and info["activo"] is False


def test_info_serializable_a_json_con_tipos_numpy():
    years = {np.int64(2026): np.int64(1000), np.int64(2027): np.int64(1200)}
    _, years_out, growth, info = _apply(_monthly(), {"2027-03": "NIÑO"}, years=years)
    json.dumps(info)  # np.int64 / np.float64 en el resultado rompen la serialización de la respuesta
    assert type(info["total_anual"]["2027"]["antes"]) is int and type(info["total_anual"]["2027"]["despues"]) is int
    assert all(type(v) is int for v in info["total_anual_sin_ajuste_enso"].values())


def test_build_enso_hist_excluye_anios_atipicos():
    idx = pd.date_range("2012-01-01", "2023-12-01", freq="MS")
    serie = pd.Series(np.linspace(100.0, 150.0, len(idx)), index=idx)
    h = fe.build_enso_hist(serie, atypical_years=[2020, 2021])
    assert not {2020, 2021} & set(h["year"].unique()) and 2022 in set(h["year"])
    assert fe.build_enso_hist(serie, atypical_years=list(range(2012, 2024)))["year"].empty  # sin años completos


def test_build_enso_hist_solo_anios_completos_y_cutoff():
    idx = pd.date_range("2012-01-01", "2023-06-01", freq="MS")
    serie = pd.Series(np.linspace(100.0, 150.0, len(idx)), index=idx)
    h = fe.build_enso_hist(serie)
    assert h["year"].max() == 2022 and h.groupby("year")["month"].count().eq(12).all()
    assert {"year", "month", "oni_actual", "demand_value", "temp_mean_mes"} <= set(h.columns)
    assert fe.build_enso_hist(serie, cutoff_year=2018)["year"].max() == 2018
    assert fe.build_enso_hist(serie, cutoff_year=2013)["year"].nunique() == 2  # sin umbral propio: lo valida estimate


# ---------------------------------------------------------------- integración (BD local)

@pytest.fixture(scope="module")
def session_factory():
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    from training.common.config import database_url

    try:
        eng = create_engine(database_url())
        with eng.connect() as c:
            c.execute(text('SELECT 1 FROM "PRONOSTICO_demands" LIMIT 1'))
    except Exception as exc:
        pytest.skip(f"BD no disponible: {type(exc).__name__}")
    return sessionmaker(bind=eng)


def _predict(session_factory, **kw):
    from api.config.schemas import ForecastSchema
    from api.services.forecast import ForecastService

    db = session_factory()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return ForecastService().predict(ForecastSchema(user_id=1, session_id=1, **kw), db)
    finally:
        db.close()


@pytest.mark.integration_db
@pytest.mark.parametrize("mid", [1, 2, 3])
def test_servicio_ids_1_3_con_y_sin_fases(session_factory, mid, monkeypatch):
    monkeypatch.setenv("FORECAST_ENSO_POST_SARIMAX", "on")  # el id 3 está apagado por defecto
    kw = dict(id=mid, start_date="2027-01-01", end_date="2027-12-31")
    base = _predict(session_factory, **kw)
    vacio = _predict(session_factory, enso_phase_by_month={}, **kw)
    assert "ajuste_enso" not in base and "ajuste_enso" not in vacio
    assert base["monthly_predictions"]["valores_pronostico"] == vacio["monthly_predictions"]["valores_pronostico"]
    assert base["annual_predictions"] == vacio["annual_predictions"]

    r = _predict(session_factory, enso_phase_by_month={"2027-03": "NIÑO"}, **kw)
    assert "message" not in r, r.get("message")
    mes = r["ajuste_enso"]["meses"][0]
    b, a = base["monthly_predictions"]["valores_pronostico"], r["monthly_predictions"]["valores_pronostico"]
    assert mes["mes"] == "2027-03" and mes["efecto_pct"] != 0
    assert a[2] == pytest.approx(b[2] * mes["factor"], rel=1e-6)
    assert all(x == y for i, (x, y) in enumerate(zip(a, b)) if i != 2)
    assert abs(mes["factor"] - 1) <= fe.ENSO_POST_MAX_REL_CHANGE + 1e-9
    assert r["annual_predictions"][-1] == int(base["annual_predictions"][-1] + (a[2] - b[2]))


@pytest.mark.integration_db
def test_servicio_id3_apagado_por_defecto(session_factory, monkeypatch):
    monkeypatch.delenv("FORECAST_ENSO_POST_SARIMAX", raising=False)
    kw = dict(id=3, start_date="2027-01-01", end_date="2027-12-31")
    base = _predict(session_factory, **kw)
    r = _predict(session_factory, enso_phase_by_month={"2027-03": "NIÑO"}, **kw)
    assert r["ajuste_enso"]["activo"] is False and "FORECAST_ENSO_POST_SARIMAX" in r["ajuste_enso"]["motivo"]
    assert r["monthly_predictions"]["valores_pronostico"] == base["monthly_predictions"]["valores_pronostico"]
    assert r["annual_predictions"] == base["annual_predictions"]


@pytest.mark.integration_db
def test_servicio_id4_sin_ajuste_posterior(session_factory):
    r = _predict(session_factory, id=4, start_date="2027-01-01", end_date="2027-12-31",
                 enso_phase_by_month={"2027-03": "NIÑO"})
    assert "message" not in r, r.get("message")
    assert "ajuste_enso" not in r


# ------------------------------------- ENSO DESPUÉS del tope de error (2026-12-15)

def test_plan_apply_finalize_valores_finales_sobre_base_topada():
    """El ENSO se aplica sobre el valor ya topado: valor_antes = base dada, valor_despues = base * factor."""
    m = _monthly()
    plan, info = fe.plan_enso_adjustment(m, 1, {"2027-03": "NIÑO", "2027-04": "NIÑA", "2027-05": "NORMAL"}, _hist(),
                                         years_to_predict=[2027])
    assert info is None and plan is not None
    base = {pd.Period(f, "M"): 100.0 for f in m["fecha"]}
    base[pd.Period("2027-03", "M")] = 90.0  # mes con real: el tope lo dejó en 90
    topada = m.copy()
    topada["prediccion"] = [base[pd.Period(f, "M")] for f in m["fecha"]]
    nuevo = fe.apply_enso_factors(topada, plan)
    years, growth, info = fe.finalize_enso_info(plan, base, years={2026: 1000, 2027: 1190}, years_to_predict=[2027])
    por_mes = {r["mes"]: r for r in info["meses"]}
    assert por_mes["2027-03"]["valor_antes"] == 90.0
    assert por_mes["2027-03"]["valor_despues"] == pytest.approx(90.0 * por_mes["2027-03"]["factor"])
    assert nuevo[2] > 90.0 and nuevo[3] < 100.0 and nuevo[4] == 100.0  # Niño sube, Niña baja, Normal igual
    assert nuevo[2] == pytest.approx(por_mes["2027-03"]["valor_despues"])
    delta = sum(r["valor_despues"] - r["valor_antes"] for r in info["meses"])
    assert years[2027] == int(1190 + delta) and info["orden"] == "despues_del_tope_de_error_y_override"
    assert growth == {2027: pytest.approx((years[2027] - 1000) / 1000)}
    assert "tope_error" not in {a["codigo"] for a in info["advertencias"]}


def test_plan_sin_fases_o_apagado_no_hay_plan():
    m = _monthly()
    assert fe.plan_enso_adjustment(m, 1, None, _hist()) == (None, None)
    assert fe.plan_enso_adjustment(m, 4, {"2027-03": "NIÑO"}, _hist()) == (None, None)
    plan, info = fe.plan_enso_adjustment(m, 3, {"2027-03": "NIÑO"}, _hist())
    assert plan is None and info["activo"] is False


@pytest.mark.integration_db
@pytest.mark.parametrize("mid", [1, 2])
def test_servicio_enso_se_mueve_en_mes_con_real_pese_al_tope(session_factory, mid):
    """Regresión: en meses con demanda real el tope de error re-fijaba el valor y borraba el ENSO."""
    kw = dict(id=mid, start_date="2026-01-01", end_date="2026-12-31")
    base = _predict(session_factory, **kw)
    nino = _predict(session_factory, enso_phase_by_month={"2026-08": "NIÑO", "2026-09": "NORMAL"}, **kw)
    nina = _predict(session_factory, enso_phase_by_month={"2026-08": "NIÑA"}, **kw)
    sin = _predict(session_factory, enso_phase_by_month={}, **kw)
    mp = lambda r, k: r["monthly_predictions"][k]  # noqa: E731
    i = 7  # agosto
    assert mp(base, "valores_reales")[i] is not None  # mes con real
    b, up, dn = (mp(r, "valores_pronostico")[i] for r in (base, nino, nina))
    f_up = nino["ajuste_enso"]["meses"][0]["factor"]
    assert up > b and dn < b
    assert up == pytest.approx(b * f_up, rel=1e-5)
    m0 = nino["ajuste_enso"]["meses"][0]
    assert m0["valor_antes"] == pytest.approx(b) and m0["valor_despues"] == pytest.approx(up)
    # el error del mes se calcula sobre el valor final movido
    real = mp(base, "valores_reales")[i]
    assert mp(nino, "errores_porcentuales")[i] == pytest.approx((up - real) / real * 100.0, rel=1e-6)
    # la cruda lleva el escenario ENSO; los demás meses (y Normal) no cambian; sin fases idéntico
    assert mp(nino, "valores_pronostico_crudos")[i] == pytest.approx(mp(base, "valores_pronostico_crudos")[i] * f_up, rel=1e-5)
    for j in range(12):
        if j != i:
            assert mp(nino, "valores_pronostico")[j] == mp(base, "valores_pronostico")[j]
    assert mp(sin, "valores_pronostico") == mp(base, "valores_pronostico")
    assert sin["annual_predictions"] == base["annual_predictions"] and sin["growth"] == base["growth"]
    # total anual y growth coherentes con el cambio del mes
    assert nino["annual_predictions"][-1] == int(base["annual_predictions"][-1] + (up - b))
    assert nino["growth"] != base["growth"]


@pytest.mark.integration_db
def test_servicio_enso_mes_sin_real_igual_que_antes(session_factory):
    kw = dict(id=1, start_date="2027-01-01", end_date="2027-12-31")
    base = _predict(session_factory, **kw)
    r = _predict(session_factory, enso_phase_by_month={"2027-07": "NIÑO"}, **kw)
    f = r["ajuste_enso"]["meses"][0]["factor"]
    assert r["monthly_predictions"]["valores_pronostico"][6] == pytest.approx(
        base["monthly_predictions"]["valores_pronostico"][6] * f, rel=1e-5)


def test_json_safe_ajuste_enso_con_nan_inf():
    info = {"activo": True, "meses": [{"mes": pd.Period("2027-03", "M"), "valor_antes": float("nan"),
                                       "valor_despues": np.float64("inf"), "factor": np.float64(1.01),
                                       "n": np.int64(3), "ok": np.bool_(True), "delta_temp_c": None}],
            "total_anual": {"2027": {"delta_pct": float("-inf")}}, "x": (1.0, float("nan"))}
    out = fe.json_safe(info)
    m = out["meses"][0]
    assert m["valor_antes"] is None and m["valor_despues"] is None and m["delta_temp_c"] is None
    assert m["mes"] == "2027-03" and m["factor"] == 1.01 and m["n"] == 3 and m["ok"] is True
    assert out["total_anual"]["2027"]["delta_pct"] is None and out["x"] == [1.0, None]
    json.dumps({"ajuste_enso": out}, allow_nan=False)
    # un info real sin valores raros queda igual
    _, _, _, real = _apply(_monthly(), {"2027-03": "NIÑO"})
    assert fe.json_safe(real) == json.loads(json.dumps(real))
