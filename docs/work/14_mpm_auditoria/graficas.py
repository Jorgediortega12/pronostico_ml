"""Gráfica de la ronda 2 con las cifras medidas en los backtests de la auditoría (ver PLAN.md y RESUMEN.md)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ANTES, AHORA, INK = "#9aa5b1", "#1f6feb", "#222222"
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

def barras(a, etiquetas, antes, ahora, titulo, unidad):
    x = range(len(etiquetas)); w = 0.36
    b1 = a.bar([i - w / 2 for i in x], antes, w, color=ANTES, label="Antes")
    b2 = a.bar([i + w / 2 for i in x], ahora, w, color=AHORA, label="Ahora")
    for b in list(b1) + list(b2):
        a.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9, color=INK)
    a.set_xticks(list(x)); a.set_xticklabels(etiquetas, fontsize=9)
    a.set_title(titulo, fontsize=11, loc="left", color=INK); a.set_ylabel(unidad)
    a.spines[["top", "right"]].set_visible(False); a.set_ylim(0, max(antes) * 1.18)

barras(ax[0], ["2022-24", "2025", "2026 ene-ago"], [1.18, 0.80, 1.07], [1.13, 0.77, 0.88],
       "Días con dato operativo adelantado:\nerror del total del mes", "error del total del mes (%)")
barras(ax[1], ["2022-24", "2025", "2026 ene-ago"], [1.96, 1.66, 3.11], [1.63, 1.43, 1.22],
       "Esos mismos días:\nerror diario (MAPE)", "MAPE (%)")
barras(ax[2], ["2022-24", "2025 y 2026\nene-ago"], [2.37, 1.68], [1.84, 1.23],
       "Método 4: error del total del mes\n(total = observado + pronóstico restante)", "error del total del mes (%)")
ax[0].legend(frameon=False, loc="upper right")
fig.suptitle("MPM, ronda 2: lo que cambió fuera de muestra (parámetros elegidos con 2022-24)", fontsize=12, color=INK)
fig.savefig("graficas_ronda2.png", dpi=140)
