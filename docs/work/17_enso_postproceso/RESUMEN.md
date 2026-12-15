# 17 — Postproceso ENSO para ids 1, 2 y 3 (2026-12-14)

## Qué se hizo
Selector "Escenario ENSO (mes a mes)" disponible en el backend para RF (1), XGBoost (2) y SARIMAX (3) como ajuste
POSTERIOR a la predicción mensual (id 4 sigue aplicándolo dentro del modelo y NO se vuelve a ajustar).

- `api/services/forecast_enso.py` (nuevo): `apply_enso_adjustment` (función pura), `build_enso_hist`, `base_month_shares`.
  Reutiliza `forecast._isotonic_phase_month_shares` (import diferido, sin duplicar PAVA/shrinkage).
- `api/services/forecast.py`: import + bloque justo después del ajuste IPC (antes de topes/overrides/guardado). Un fallo del
  postproceso nunca rompe el pronóstico (se registra y `ajuste_enso = {"activo": false, "motivo": ...}`).
- Respuesta: campo opcional `ajuste_enso` (solo si se enviaron fases en ids 1-3). Contrato previo intacto.
- Pruebas: `tests/test_forecast_enso_post.py` (19: 16 puras + 4 integración con BD local, se omiten sin BD).

## Decisión (usuario, prevalece sobre el plan): el total anual PUEDE cambiar
`f(m, fase) = share_fase(m, fase) / share_base(m)`, multiplicado directo sobre cada mes con fase, SIN renormalizar al total
anual. `share_base` = promedio de los últimos 2 años completos (igual que `month_avg_share` de id 4); `share_fase` =
shrinkage leve + PAVA (Niña <= Normal <= Niño) sobre años completos anteriores al año de inicio pedido (honesto).
- Mes sin fase: factor 1. Sin fases = resultado idéntico (verificado con BD, ids 1-3).
- Tope `|f-1| <= 8 %` por mes (`ENSO_POST_MAX_REL_CHANGE`). Con menos de 3 años completos de historia no se ajusta.
- Interruptor `FORECAST_ENSO_POST=off|0|false|no` (se lee en cada llamada).
- `ajuste_enso`: `activo`, `modo`, `tope_abs_factor_pct`, `meses[]` (mes, fase, factor, factor_sin_tope, tope_aplicado,
  efecto_pct, valor_antes, valor_despues), `total_anual{año: antes, despues, delta_pct}`, `meses_ignorados[]` (fuera de rango /
  antes del inicio / clave o fase inválida).
- `valores_pronostico_crudos` ya incluye el ajuste ENSO (igual que el escenario IPC); topes/overrides se aplican después.
- NORMAL es NEUTRA (factor 1, ronda 1 de revisión): elegirla nunca mueve un mes; solo Niño/Niña aplican factor.

## Backtest hindcast 2022-2026 (fase REAL = ONI observado, modo crudo sin tope/override)
Script `backtest_enso.py`; datos `backtest_enso*.csv`. 56 meses con real por modelo (2026: ene-ago). MAPE %:

| Modelo | base | fase real en todos los meses | mejora (pt) | solo meses Niño/Niña |
|---|---|---|---|---|
| RF | 4.879 | 4.804 | +0.075 | 4.888 (-0.010) |
| XGB | 5.435 | 5.151 | +0.284 | 5.357 (+0.078) |
| SARIMAX | 3.754 | 4.118 | **-0.363** | 3.939 (-0.184) |

Meses que mejoran/empeoran (todas): RF 22/29, XGB 26/25, SARIMAX 22/29. Por año: 2023 mejora en los 3 (+1.0 a +2.3 pt), 2024
empeora en los 3 (-1.1 pt), 2022 y 2025 mixto. Por fase real: Niño mejora algo (+0.03/+0.56/+0.44 pt en RF/XGB/SARIMAX), Niña
empeora en los 3 (-0.06/-0.25/-1.06 pt), Normal mixto. **Conclusión honesta: no mejora el error por sí solo** (efecto dentro del
ruido; SARIMAX empeora). Queda como control del usuario para escenarios, no como mejora de precisión.

## Humo con Postgres local (Afinia 127.0.0.1:55432), 2027 completo, Niño mar y jul + Niña nov
- ids 1-3: `{}` == sin campo (idéntico); factores mar 0.9585 (-4.15 %), jul 1.0035 (+0.35 %), nov 1.0229 (+2.29 %); total anual
  -0.13 % / -0.14 % / -0.13 % (RF/XGB/SARIMAX). Ningún tope activado.
- id 4: sin `ajuste_enso`, comportamiento propio (mar +1.64 %, jul +1.74 %, nov -1.61 %).
- OJO: con datos reales Niño en marzo BAJA la participación (factor < 1) en ids 1-3, mientras id 4 (v3, beta ENSO) la sube; el
  efecto del ajuste posterior no tiene signo uniforme por mes (sale de los datos de la empresa). Revisar si es lo esperado.

## Suite
`pytest tests`: 561 passed, 2 fallos previos (`test_clima_growth_anio_previo_todo_post_division`,
`test_execute_id4_y_baseline_con_historia_real`). Base 543 + 18 nuevas (el archivo nuevo tiene 19 pruebas; una parametrizada ya contaba).

## Ronda 1 de revisión: hallazgos y correcciones (2026-12-14)
1. `ajuste_enso.advertencias` = lista `{codigo, texto}`: `no_mejora_error`, `signo_difiere_id4`, y solo en ids 1-2 `ipc_total` y `tope_error`
   (IPC y tope de error mensual no existen en SARIMAX). `validacion = {backtest_mape_delta_pt: {"1": 0.075, "2": 0.284, "3": -0.363}
   (positivo = mejora), convencion_signo, periodo, mejora_demostrada: false}`.
2. NORMAL neutra (factor 1, sin tope ni efecto). Tests actualizados.
3. `ENSO_POST_MODEL_IDS = (1, 2)`; id 3 solo con `FORECAST_ENSO_POST_SARIMAX=on`. Con fases en id 3 y apagado: `ajuste_enso = {activo: false, motivo}` y el
   pronóstico no cambia (no se construye la historia). `enso_post_skip_reason(id)` centraliza los motivos.
4. `ajuste_enso.total_anual_sin_ajuste_enso = {año: total}` para todos los años pedidos (también los sin cambio). Es el total SIN ENSO pero
   YA con IPC (el ENSO va después). `total_anual[año].antes` es el mismo valor, solo para años con cambio.
5. `build_enso_hist(..., atypical_years=)` excluye los años atípicos (en el camino v2 de ids 1-3 son los `ATIPICO` de la base); `forecast.py` los pasa.
6. Factor no finito: el mes se salta y queda en `meses_ignorados` ("factor no finito").
7. Claves que apuntan al mismo mes (`2027-3` y `2027-03`): se usa la primera (orden alfabético) y las demás van a `meses_ignorados` (duplicada); `pred` se calcula una vez.
8. Sin `phase_shares_fn` / `valid_phases` (import diferido directo de `ENSO_PHASE_ONI` y `_isotonic_phase_month_shares`); `_skip` en línea; enteros/flotantes nativos
   (JSON sin np.int64).
9. Prueba de acoplamiento `base_month_shares` vs réplica literal de `month_avg_share` del id 4 (con y sin atípicos). El camino del id 4 NO se tocó.
10. Fases residuales: si el front manda `enso_phase_by_month` con ids 1-2 (o 3 encendido), AHORA cambian el pronóstico. Sphere solo las manda con modelo base 4
    (`showEnso`); cualquier otro cliente debe enviarlas solo si quiere el escenario. Con id 3 apagado se ignoran (con aviso en `ajuste_enso`).

Smoke (Postgres local Afinia, 2027, Niño mar / Normal jul / Niña nov): ids 1-2 factores mar 0,9591, jul 1,0 (Normal neutra), nov 1,0154; id 3 apagado: pronóstico
idéntico y `activo: false`; id 3 con `FORECAST_ENSO_POST_SARIMAX=on`: total anual -0,34 %; id 4 sin `ajuste_enso`.
Suite: ver sessions/2026-12-14-mpm-oni.md.
