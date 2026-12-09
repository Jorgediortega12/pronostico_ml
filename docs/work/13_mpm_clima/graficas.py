"""Gráficas antes/después del MPM climático.

Uso: python docs/work/13_mpm_clima/graficas.py <antes.json> <despues.json> <panel.csv>
  antes/despues: respuestas del servicio MPM por corte, método y escenario (kWh por día).
  panel.csv: demanda y temperatura diarias (columnas total, t_Bol, tipo, ym).
Los backtests salen de resumen_backtest.csv, en esta misma carpeta.
"""
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "graficas"
OUT.mkdir(exist_ok=True)
CAL, SOL, FRE = "#e34948", "#eda100", "#2a78d6"
ANTES, NUEVO, REF = "#a5a49c", "#2a78d6", "#4a3aa7"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
ESC = [("0", "Caluroso", CAL), ("1", "Soleado", SOL), ("2", "Fresco", FRE)]
METODOS = {1: "Método 1 · demanda simple", 2: "Método 2 · demanda múltiple (BAQ)",
           3: "Método 3 · climático (BOL+COR)", 4: "Método 4 · combinado"}

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
    "font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def titulo(fig, t, s):
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.18 / h, t, fontsize=15, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.52 / h, s, fontsize=10, color=MUTED, va="top")


def guardar(fig, nombre, top):
    fig.tight_layout(rect=(0, 0, 1, 1 - top / fig.get_figheight()))
    fig.savefig(OUT / nombre, dpi=150)
    plt.close(fig)


def cargar(path):
    return {(r["corte"], r["id"]): r for r in json.load(open(path))}


def escenarios_diarios(antes, despues, corte):
    fig, ax = plt.subplots(4, 2, figsize=(12, 11.5), sharex=True, sharey=True)
    for fila, m in enumerate((1, 2, 3, 4)):
        for col, (nombre, data) in enumerate((("Antes (producción)", antes), ("Ahora", despues))):
            r = data[(corte, m)]
            a = ax[fila, col]
            n = len(r["1"]["pred"])
            x = np.arange(n) + date.fromisoformat(corte).day + 1
            for k, lab, c in ESC:
                y = np.array(r[k]["pred"]) / 1e6
                a.plot(x, y, color=c, lw=2, label=lab, marker="o", ms=3)
            tot = [sum(r[k]["pred"]) / 1e3 for k, *_ in ESC]
            dif = tot[0] - tot[2]
            a.set_title(f"{METODOS[m]} · {nombre}", fontsize=10)
            a.text(0.01, 0.04, f"caluroso − fresco: {dif:,.0f} MWh ({100 * dif / tot[1]:+.1f} %)".replace(",", "."),
                   transform=a.transAxes, fontsize=9.5, color=INK)
    for a in ax[:, 0]:
        a.set_ylabel("GWh por día")
    for a in ax[-1]:
        a.set_xlabel("día del mes")
    ax[0, 0].legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    lo, hi = ax[0, 0].get_ylim()
    ax[0, 0].set_ylim(lo - (hi - lo) * 0.12, hi + (hi - lo) * 0.2)
    titulo(fig, f"Los tres escenarios, mismas entradas (corte {corte})",
           "Antes las tres líneas se superponen. Ahora los métodos 2 y 3 responden; 1 y 4 no ofrecen escenario en Sphere.")
    guardar(fig, "1_escenarios_antes_despues.png", 0.85)


def brecha_por_corte(antes, despues):
    cortes = sorted({c for c, _ in antes if antes[(c, 2)]["1"]["pred"]})
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x = np.arange(len(cortes))
    for a, m in zip(ax, (2, 3)):
        for off, data, lab, c in ((-0.2, antes, "Antes", ANTES), (0.2, despues, "Ahora", NUEVO)):
            v = [100 * (sum(data[(k, m)]["0"]["pred"]) - sum(data[(k, m)]["2"]["pred"]))
                 / sum(data[(k, m)]["1"]["pred"]) for k in cortes]
            bars = a.bar(x + off, v, 0.38, color=c, label=lab)
            for b, val in zip(bars, v):
                a.annotate(f"{val:.1f}", (b.get_x() + b.get_width() / 2, val), ha="center", va="bottom",
                           fontsize=8, color=INK)
        a.set_title(METODOS[m])
        a.set_xticks(x, [c[2:] for c in cortes], rotation=45, ha="right")
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("caluroso − fresco (% de la energía pronosticada)")
    ax[0].legend(frameon=False, loc="upper left")
    ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.15)
    titulo(fig, "Brecha entre caluroso y fresco, por fecha de corte",
           "Antes era 0,0 % en todas las fechas probadas (2024-2026).")
    guardar(fig, "2_brecha_por_corte.png", 0.85)


def sensibilidad(panel):
    d = pd.read_csv(panel, index_col=0, parse_dates=True)
    d = d.loc["2021":"2026-04-23"].dropna(subset=["t_Bol", "total"]).copy()
    med = d.groupby("tipo").total.transform(lambda s: s.rolling(11, center=True, min_periods=3).median())
    d = d[(d.total / med - 1).abs() < 0.12]
    d["ly"] = np.log(d.total)
    # quita día de semana/festivo y nivel de cada mes (dos pasadas de medias)
    y, t = d.ly.copy(), d.t_Bol.copy()
    for _ in range(25):
        for g in (d.dt, d.ym):
            y = y - y.groupby(g).transform("mean")
            t = t - t.groupby(g).transform("mean")
    q = pd.qcut(t, 20, duplicates="drop")
    pts = pd.DataFrame({"t": t, "y": y * 100}).groupby(q, observed=True).mean()
    pendiente = float(np.polyfit(t, y * 100, 1)[0])

    art = json.load(open(HERE.parents[2] / "api/services/mpm_legacy/artifacts/mpm_clima_v1.json"))
    modelo = 100 * sum(art["methods"]["2"]["beta"]["bolivar"])
    viejo = json.load(open(HERE.parents[2] / "api/services/mpm_legacy/artifacts/rn_baq_v1.json"))
    nivel = float(d.total.mean()) / 1e6

    fig, a = plt.subplots(figsize=(10, 6))
    xs = np.linspace(pts.t.min(), pts.t.max(), 100)
    a.scatter(pts.t, pts.y, s=60, color=INK, zorder=3, label=f"Datos reales (mismo día: {pendiente:.1f} %/°C)")
    a.plot(xs, modelo * xs, color=NUEVO, lw=2.5, label=f"Modelo nuevo, calor sostenido 3 días: {modelo:.1f} %/°C")
    old = (np.interp(xs, viejo["dT_knots"], viejo["dD_values"]) - np.interp(0, viejo["dT_knots"], viejo["dD_values"])) / nivel * 100
    a.plot(xs, old, color=ANTES, lw=2.5, label="Corrección anterior (solo algunos días hábiles)")
    a.axhline(0, color=CAL, lw=1.5, ls="--", label="Efecto real del selector antes: 0")
    a.set_xlabel("temperatura de Barranquilla respecto al promedio del mes (°C)")
    a.set_ylabel("demanda respecto a lo esperado (%)")
    a.legend(frameon=False, loc="upper left", fontsize=9)
    titulo(fig, "Sensibilidad real contra la del modelo (Afinia, 2021 a abr-2026)",
           "Cada punto resume ~5 % de los días, descontando día de la semana, festivos y nivel de cada mes.")
    guardar(fig, "3_sensibilidad_real_vs_modelo.png", 0.8)


def error():
    r = pd.read_csv(HERE / "resumen_backtest.csv")
    periodos = ["2022-2025", "2026 ene-ago", "2026 oct-nov"]
    series = [("Antes · método 2", 2, "anterior", ANTES), ("Ahora · método 2", 2, "nuevo", NUEVO),
              ("Antes · método 3", 3, "anterior", "#d3d2cb"), ("Ahora · método 3", 3, "nuevo", "#86b6ef"),
              ("Método 4 (sin cambios)", 4, "anterior", REF)]
    modos = [("climatologia", "Sin conocer la temperatura futura"), ("conocida", "Con la temperatura futura conocida")]
    metricas = [("mape_diario", "Error diario (MAPE, %)"), ("error_total_mes", "Error del total del mes (%)")]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), sharey="row")
    x = np.arange(len(periodos))
    for fila, (met, ml) in enumerate(metricas):
        for col, (modo, tl) in enumerate(modos):
            a = ax[fila, col]
            for i, (lab, m, v, c) in enumerate(series):
                vals = [r[(r.periodo == p) & (r.modo == modo) & (r.metodo == m) & (r.version == v)][met].iloc[0]
                        for p in periodos]
                bars = a.bar(x + (i - 2) * 0.17, vals, 0.155, color=c, label=lab)
                for b, val in zip(bars, vals):
                    a.annotate(f"{val:.1f}", (b.get_x() + b.get_width() / 2, val), ha="center", va="bottom",
                               fontsize=7.5, color=INK)
            a.set_title(f"{tl}" if fila == 0 else "", fontsize=10.5)
            a.set_xticks(x, periodos)
            a.grid(axis="x", visible=False)
        ax[fila, 0].set_ylabel(ml)
    ax[0, 0].set_ylim(0, ax[0, 0].get_ylim()[1] * 1.25)
    ax[0, 0].legend(frameon=False, ncol=2, fontsize=8.5, loc="upper left")
    titulo(fig, "Error fuera de muestra (menor es mejor)",
           "Cada periodo se evalúa con coeficientes ajustados solo con años anteriores. Sep-2026 (cambio de mercado) va aparte.")
    guardar(fig, "4_error_fuera_de_muestra.png", 0.85)


if __name__ == "__main__":
    antes, despues = cargar(sys.argv[1]), cargar(sys.argv[2])
    escenarios_diarios(antes, despues, "2026-07-10")
    brecha_por_corte(antes, despues)
    sensibilidad(sys.argv[3])
    error()
    print("ok", sorted(p.name for p in OUT.iterdir()))
