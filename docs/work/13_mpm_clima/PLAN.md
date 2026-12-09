# PLAN — MPM sensible a los escenarios climáticos (2026-12-08)

## Objetivo
MPM (`/v1/mpm/predict`) casi no cambia entre Caluroso (type=0), Soleado/templado (type=1) y Fresco (type=2).
Corregirlo con sensibilidad respaldada por datos y validación fuera de muestra. Autorizado: commit y push a `develop`
(NO `main`), sin force-push, sin desplegar, sin escribir en bases reales.

## Diagnóstico (medido, ver sessions/2026-12-08-mpm-clima.md)
1. El escenario solo rellena días SIN temperatura (`mpm_legacy/climate_fill.py`). Si la base ya tiene clima, no hace nada.
2. Aun con relleno, la corrección (`assemble.py`) solo toca días ordinarios sin "match exacto", contra un único día de
   referencia, con surrogate de ~2 %/°C (BAQ). Sábados/domingos/festivos y métodos 1 y 4 no responden.
3. `datos_clima` no tiene la ciudad `Cesar`: la tercera señal del método 3 es siempre sintética.
4. Desde 2026-04-24 las filas traen basura: en 16 de 24 horas humedad == temperatura (solo las horas p3,p6,...,p24 son
   reales). La media diaria queda ~1,7 °C baja. Además hay filas duplicadas por (fecha, ucp).
5. Sensibilidad real (efectos fijos mes-año + tipo de día, 2021-2026abr, t media Bolívar/CórdobaSucre):
   +5,3 %/°C mismo día; con rezagos t +4,45, t-1 +1,19, t-2 +0,47 (total +6,1 %/°C). Igual en sábado y domingo.
   2011-2019: ~3,6-4,1 %/°C (coincide con el 3,33 %/°C que comenta el MATLAB original).

## Diseño
- Métodos 1 y 4: sin cambios de algoritmo (Sphere no ofrece escenario para ellos: `modeloUsaEscenario = id 2|3`, y
  manda type=0 para el método 1). Solo se benefician de la limpieza de clima.
- Métodos 2 (BAQ = `bolivar`) y 3 (`bolivar` + `cordoba_sucre`): modelo "días similares normalizados por clima".
  - `Teff_d = Σ_ciudad Σ_L=0..2 beta[ciudad][L] * T_{ciudad,d-L}` (beta en log-demanda por °C).
  - Demanda observada (<= last_date, puede cruzar meses) a temperatura neutra: `z_r = ln(P_r) - Teff_r - cal_r`.
  - Nivel (elegido por validación fuera de muestra, 2022-2025): diferencias de sábado y domingo-festivo frente a
    los hábiles de su semana con 91 días; nivel común con 42 días, media robusta, vida media 5.
  - `cal`: efectos de calendario (víspera de festivo, fin de año, festivo entre semana).
  - Pronóstico: `P_d = exp(nivel + diferencia_tipo + Teff_d + cal_d)`.
- Temperatura: `base_d` = la de la base (limpia) si existe; si no, la mediana climatológica del mes más (días
  posteriores al último con demanda observada) la anomalía media de los últimos 30 días, decayendo `exp(-h/30)`.
- Escenario: `T_d = base_d + offset[mes][ciudad][escenario]` solo en días posteriores al último con demanda
  observada. caluroso = P80, fresco = P20 de las anomalías de la temperatura MEDIA MENSUAL (media del mes menos la
  mediana de ese mes calendario), mes ±1, 15 años, meses con >= 20 días válidos, mínimo ±0,1 °C; soleado = 0.
  Rezagos que caen en días observados usan la real, sin offset. (Antes: P80/P20 de temperaturas diarias, que
  exageraba el diferencial al aplicarse a todo el resto del mes.)
- Excel: si el modelo seleccionado no es 2 ni 3, los métodos 2 y 3 van en soleado (1 y 4 siempre type=0, como en pantalla); la celda A6 rotula el escenario.
- Coeficientes y climatología en `api/services/mpm_legacy/artifacts/mpm_clima_v1.json`, generados por
  `training/mpm_climate/calibrate.py` (solo lectura). En log, así sirven para Afinia (70 %) y Atenea (30 %).
- Rollback: `MPM_CLIMATE_MODEL=legacy` vuelve al motor anterior para 2 y 3.
- Limpieza de clima SOLO en la ruta MPM (no cambiar `ClimateService` que usan otros módulos): quitar ceros/NaN; si en un
  día `h == t` en >= 8 horas, usar solo p3,p6,...,p24; una fila por fecha. `get_demand` debe alinear clima por fecha (hoy
  corta por índice y las duplicadas lo desalinean; además `temp/max_temp/min_temp` salen None por `"Bolivar"` vs `"bolivar"`).

## Contrato (no cambiar)
Respuesta de predict: historic_demands, prediction (solo días no observados), dates (mes completo), day_types, temp,
max_temp, min_temp, total_predictions (observado + pronosticado, mismas unidades que hoy), clima{bolivar,cesar,
cordoba_sucre}{temp_*,hum_*,vel_*}. Request: id, last_date, previous_days, type (+database_url).

## Terminado
- type cambia el pronóstico de 2 y 3 en sentido físico (caluroso > soleado > fresco) en todos los días futuros.
- Backtest rolling-origin (beta ajustado solo con datos anteriores al periodo evaluado): error de 2 y 3 no peor que hoy.
- Pruebas nuevas + suite completa (línea base: 405 passed, 2 failed preexistentes:
  test_clima_growth_anio_previo_todo_post_division, test_execute_id4_y_baseline_con_historia_real).
- Gráficas antes/después, RESUMEN.md, revisión multiángulo, commit y push.

## Entorno
Postgres temporal con afinia2.backup: 127.0.0.1:55432 db afinia (usuario postgres, sin clave). Para el clima:
POSTGRES_HOST2=127.0.0.1 POSTGRES_PORT2=55432 POSTGRES_DATABASE2=afinia POSTGRES_USER2=postgres POSTGRES_PASSWORD2=x.
`.env` ya trae ML_DATABASE_URL local. Scripts de exploración en el scratchpad de la sesión (sens.py, baseline.py).
Corte de nivel: desde 2026-09-01 la demanda de esta base es ~70 % (división de mercado); evaluar sep-2026 aparte.
