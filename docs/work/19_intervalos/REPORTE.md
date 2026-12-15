# REPORTE: banda de incertidumbre `intervalo_confianza` (ids 1-4) - 2026-12-15

Rama `feat/intervalos-confianza` (apilada sobre `fix/clima-nivel-ventana`; ambas tocan `forecast.py`).
Código: `training/common/intervalos.py` (genera `api/models/intervalos.json`), `api/services/forecast_intervalos.py`, un gancho al final de `predict` en `api/services/forecast.py`. Pruebas: `tests/test_forecast_intervalos.py`. Humo: `humo.py` / `humo_salida.txt`.

## Contrato (campo nuevo en la respuesta de predict, ids 1-4)
`intervalo_confianza = { nivel: 0.8, metodo, aviso, horizonte: (int|null)[], rel_inferior: (num|null)[], rel_superior: (num|null)[] }`, alineado con `monthly_predictions.fechas`. Errores RELATIVOS sobre el pronóstico final (`rel_inferior < 0 < rel_superior`); el front multiplica por el valor mostrado: banda = valor × (1 + rel). Sale también en los meses con demanda real; `null` solo donde `valores_pronostico` no es finito. Horizonte = meses desde el primer mes del rango pedido (1 = primero). Con `FORECAST_INTERVALOS=off` la respuesta es idéntica a la anterior y sin el campo. Un fallo interno se registra y no rompe el pronóstico; se sanea con `json_safe`.

## Cómo se calcula
Cuantiles 10 % y 90 % del error `real/pron - 1` fuera de muestra, por tramo de horizonte (1-3, 4-6, 7-12, 13+), de los walk-forward ya existentes (orígenes mensuales, ventana expansiva, sin fuga), sin COVID (2020-03..2021-02):

| id | modelo | fuente | n / orígenes |
|---|---|---|---|
| 1 | RF v2 | docs/work/02_rfxgb/walkforward_final_detalle.csv.gz (`rf_v2`) | 1911 / 97 |
| 2 | XGB v2 | idem (`xgb_v2`) | 1911 / 97 |
| 3 | SARIMAX v2 | docs/work/03_sarimax/report_dev_mensual_detalle.csv.gz | 1716 / 96 |
| 4 | Clima + ONI v3 | docs/work/09_clima_v3/resultados/walkforward_v3_final.csv.gz (`v3`) | 1953 / 104 |

No hizo falta un backtest propio: los cuatro modelos tienen muestra fuera de muestra amplia. Tramos con n < 30 heredarían el vecino (marcado en `metodo`/`aviso`); hoy ninguno lo necesita (n >= 237). Los anchos se fuerzan no decrecientes con el horizonte (los crudos quedan en el JSON).

Valores (rel_inferior / rel_superior):

| tramo | id 1 RF | id 2 XGB | id 3 SARIMAX | id 4 Clima |
|---|---|---|---|---|
| 1-3 | -6,7 / +6,4 % | -7,3 / +5,7 % | -4,7 / +3,9 % | -5,3 / +4,6 % |
| 4-6 | -7,7 / +7,3 % | -8,2 / +7,3 % | -7,0 / +4,8 % | -6,9 / +5,7 % |
| 7-12 | -9,1 / +7,9 % | -9,3 / +8,4 % | -8,3 / +5,1 % | -7,6 / +6,0 % |
| 13+ | -9,8 / +9,3 % | -9,4 / +9,0 % | -8,4 / +5,1 % | -9,0 / +6,0 % |

Id 4: la banda sale del modelo v3 base. La corrección de nivel dentro de la ventana (`fix/clima-nivel-ventana`) reduce el error en h1-6 (docs/work/18), así que para id 4 la banda es algo conservadora en esos tramos; no se mezcló con `backtest_futuro.csv` porque su horizonte se mide desde el último real, no desde el inicio del rango.

## Humo (BD local, ids 1-4, 2026-01-01..2026-12-31 y 2027)
Presente en los 8 casos, largo 12 = largo de `fechas`, `json.dumps(allow_nan=False)` OK, se ensancha con el horizonte (valores de la tabla), flag off: resto de la respuesta idéntico y sin el campo (ver `humo_salida.txt`). Muestra id 4, 2026-07 (h=7, con real): -7,64 % / +6,01 % sobre el pronóstico de 807,8 M kWh; 2026-12 (h=12): igual tramo.

## Pruebas
`tests/test_forecast_intervalos.py` (forma/alineación, ensanche, null sin pronóstico, meses con real, herencia de tramos sin muestra en servicio y generador, flag off, id no aplicable/vacío, JSON estricto) + `tests/test_forecast_enso_post.py` + `tests/forecast_climate/`: 142 passed. No se corrió la suite completa (la corre otro agente).

## Límites (dichos también en el aviso)
- Un solo mercado (Afinia); observaciones solapadas, el n efectivo es menor que el n nominal.
- Mide el error del modelo base; no cubre cambios de nivel/mercado posteriores (mayo-2026) ni re-estima el efecto de ENSO, nivel, IPC o ediciones manuales: la banda es relativa al pronóstico final.
- Horizonte desde el inicio del rango: coincide con el `h` del walk-forward solo si el rango arranca justo tras el último dato; para rangos que empiezan antes, la banda de los últimos meses queda algo ancha.
- Cobertura nominal 80 % no verificada formalmente (no se calculó cobertura por bloques).
- Los meses con real muestran cómo habría quedado el pronóstico; no es un pronóstico independiente.
