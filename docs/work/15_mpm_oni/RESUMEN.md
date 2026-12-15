# MPM: factor ONI (El Niño) en los métodos 2 y 3 (2026-12-14)

## En corto
- Implementé el término `gamma * ONI_d` en el log-demanda del modelo climático (sin LightGBM):
  `P_d = exp(nivel + dif_tipo + Teff_d + cal_d + gamma*ONI_d)`.
- **Resultado del backtest: el efecto es de ~0,01 a 0,02 puntos porcentuales, dentro del ruido, y en 2025 y 2026 empeora
  o mejora por centésimas según el modo. Por la regla acordada (adoptar solo si no empeora el error del total ni el MAPE)
  NO se adopta: el interruptor queda apagado por defecto** (`oni.DEFAULT_ENABLED = False`). Con `MPM_ONI=on` se puede
  probar; con `MPM_ONI=off` (o sin definir) el comportamiento es idéntico al de hoy (v1).
- Los escenarios siguen en orden caluroso > soleado > fresco en el 100 % de los días futuros, con y sin ONI.

## Qué se hizo
| Pieza | Archivo |
|---|---|
| Término ONI en el modelo (`ClimateModel.oni_gamma`, `forecast(..., oni=)`); sin gamma, sin tabla o con un mes sin dato: término 0 y aviso en log | `api/services/mpm_legacy/weather_norm.py` |
| Tabla mensual de ONI: observado (dataset del modelo id 4 + NOAA) hasta el mes anterior al corte; después `project_oni_future`. Interruptor `MPM_ONI` | `api/services/mpm_legacy/oni.py` (nuevo) |
| Calibración de gamma (`fit_oni`, `add_oni`, `--oni`) y artefacto nuevo `mpm_clima_v2.json` (v1 intacto, verificado byte a byte) | `training/mpm_climate/calibrate.py`, `api/services/mpm_legacy/artifacts/mpm_clima_v2.json` |
| Backtest `--oni` (sin ONI contra con ONI, cortes 1/10/15) | `training/mpm_climate/backtest.py` |
| Servicio: carga v2 solo con ONI activo (si falla, v1 con aviso) y pasa la tabla a `forecast` | `api/services/mpm.py` |
| Pruebas | `tests/mpm_legacy/test_oni.py` (nuevo) |

Contrato de `/v1/mpm/predict` sin cambios; métodos 1 y 4 sin tocar (hay prueba de que ignoran `MPM_ONI`).

## Calibración de gamma
Los efectos mes-año de la regresión de beta absorben cualquier variable mensual, así que gamma se estima aparte, con
beta y calendario de v1 fijos: `ln(demanda) - X·beta ~ día de semana + víspera + fin de año + año + mes del año + ONI`
(ventana de v1: 2021-01-01 a 2026-05-03; errores estándar por conglomerado mes-año).

| Método | gamma (ln-demanda por unidad de ONI) | EE | Lectura |
|---|---|---|---|
| 2 | 0,0062 | 0,0031 | +0,6 % por unidad de ONI, t ~ 2 |
| 3 | 0,0083 | 0,0031 | +0,8 % por unidad de ONI, t ~ 2,7 |

Como el nivel se re-estima con los últimos 42 días, solo importa la diferencia de ONI entre el mes objetivo y los meses
recientes (décimas): el término mueve el pronóstico por debajo de 0,3 %.

## Backtest (rolling-origin, gamma ajustado solo con años anteriores; ONI publicado al corte con 1 mes de rezago)
Métodos 2 y 3, escenario soleado, cortes día 1/10/15. MAPE diario / error del total del mes (%), promedio de los dos métodos.

| Periodo | Modo | MAPE sin ONI | MAPE con ONI | Total sin ONI | Total con ONI |
|---|---|---|---|---|---|
| 2022-2025 | sin temp. futura | 3,840 | 3,817 | 1,699 | 1,679 |
| 2022-2025 | temp. conocida | 2,057 | 2,058 | 0,923 | 0,927 |
| 2026 ene-ago | sin temp. futura | 3,754 | 3,754 | 1,823 | 1,827 |
| 2026 ene-ago | temp. conocida | 2,985 | 2,974 | 1,456 | 1,438 |

Por año (promedio de métodos y cortes), error del total, sin ONI contra con ONI:
2025 climatología 1,067 contra 1,072 y conocida 0,702 contra 0,710 (MAPE 3,443 contra 3,445 y 1,734 contra 1,739);
2026 climatología 1,823 contra 1,827 y conocida 1,455 contra 1,438.
Detalle: `oni_resumen.csv`, `oni_resumen_por_corte.csv`, `oni_resumen_por_anio.csv`, `oni_resultados_backtest.csv`.

Decisión: 2025 empeora por milésimas en ambos modos (y 2026 en el modo sin temperatura futura, que es el de producción),
así que no cumple "no empeora, especialmente 2025-2026". La mejora de 2022-2025 sin temperatura futura (0,02 pt) viene de
2023 y no se sostiene en el último año.

## Cuidado al leerlo
- La señal ONI es real pero chica una vez controlada la temperatura (el efecto El Niño ya entra por el calor); con 5 años
  de ajuste hay pocos ciclos ENSO, por eso gamma tiene t ~ 2 y no se sostiene fuera de muestra.
- Los datos observados de ONI en el repo llegan a mayo de 2026; de ahí en adelante todo es proyección (`decay_rate` 0,182).
- Si se quisiera reabrir: más ciclos (ajustar con 2011-2020 en una ventana más larga) o ONI rezagado 3-6 meses; no probé
  ninguno porque el plan pedía el término simple.
- Prueba contra Afinia local (Postgres temporal 127.0.0.1:55432, base de afinia2.backup, que tuve que levantar); no probé Atenea
  ni la pantalla de Sphere.

## Cómo activarlo si se decide
`MPM_ONI=on` en el entorno (o `DEFAULT_ENABLED = True` en `oni.py`). Para volver: `MPM_ONI=off`.
Recalibrar: `python -m training.mpm_climate.calibrate --oni` (escribe v2 a partir de v1) y
`python -m training.mpm_climate.backtest --oni`.
