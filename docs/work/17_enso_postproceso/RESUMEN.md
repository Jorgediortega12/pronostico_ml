# 17 — Postproceso ENSO para ids 1, 2 y 3 (2026-12-14)

> **SUPERADO por la sección "Rehecho del factor con sensibilidad a la temperatura" (más abajo).** Todo lo que sigue hasta ese
> título (factor `share_fase/share_base`, PAVA, tope, backtest anterior, `base_month_shares`) describe el método ANTERIOR, que ya
> no está en el código (`base_month_shares` y `ENSO_POST_N_YEARS_SHAPE` se eliminaron). Se conserva solo como historia.


## Qué se hizo
Selector "Escenario ENSO (mes a mes)" disponible en el backend para RF (1), XGBoost (2) y SARIMAX (3) como ajuste
POSTERIOR a la predicción mensual (id 4 sigue aplicándolo dentro del modelo y NO se vuelve a ajustar).

- `api/services/forecast_enso.py` (nuevo): `apply_enso_adjustment` (función pura), `build_enso_hist`, (`base_month_shares` se eliminó después).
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

---

# Rehecho del factor con sensibilidad a la temperatura (2026-12-15)

## Por qué
En producción (Afinia) el factor `share_fase/share_base` BAJABA marzo con Niño (-4,1 %): el "peso del mes en el año" cae si OTROS
meses suben, aunque marzo no baje, y hay pocos años Niño. Contra la física (Niño = más calor = más demanda) y contra el id 4.

## Método nuevo (`api/services/forecast_enso.py`)
- `f = exp(beta_mes * (ONI_fase - ONI_normal))`, con `ENSO_PHASE_ONI` de `forecast.py` (NIÑO 0,9 / NORMAL -0,1 / NIÑA -0,8; importado).
  NORMAL = 1 (neutra). Monótono por construcción (Niña <= Normal <= Niño). Tope `|f-1| <= 8 %` y todo lo demás (sin renormalizar,
  interruptores `FORECAST_ENSO_POST*`, id 4 no se ajusta, deduplicado, guarda NaN) sin cambios.
- `estimate_enso_sensitivity(hist)` (pura): `log(demand_value)` sin tendencia lineal anual ni efecto de mes (OLS) contra el ONI (parcializado
  igual, Frisch-Waugh). `beta_mes` por mes calendario, encogida hacia `beta_pool` con `ENSO_SENS_SHRINK_K = 6` años equivalentes
  (`(n*beta_mes + 6*beta_pool)/(n+6)`), PISO `beta_mes >= 0`, mínimo `ENSO_SENS_MIN_YEARS = 6` años completos (si no, `activo:false`).
- `build_enso_hist` conserva `demand_value` y `temp_mean_mes` (de `climate_history.climate_frame`; puede ser NaN fuera del clima de referencia).
- °C por unidad de ONI (anomalía mensual de temperatura vs ONI, mismo esquema, por mes con encogimiento; mes sin >= 3 datos de temperatura => `None`):
  solo informativo, NO entra en el factor.
- Afinia, historia completa 2011-2025 sin atípicos: `beta_pool` = +1,45 % por unidad de ONI; 0,40 °C por unidad de ONI.

## Contrato (`ajuste_enso`)
`meses[]` gana `delta_temp_c` (float|null) y `sensibilidad_pct_por_oni` (float); `modo = "sensibilidad_oni_sin_renormalizar_total_anual"`.
`advertencias`: se quitan `no_mejora_error` y `signo_difiere_id4`; entra `mejora_con_fase_real` (más `ipc_total`, `tope_error` en ids 1-2).
`validacion.backtest_mape_delta_pt = {"1": 0.405, "2": 0.538, "3": 0.248}`, `mejora_demostrada: false` + `evidencia: "backtest_in_sample_ventana_unica_fase_real"` + `nota` (ver "Análisis honesto" abajo; los textos se generan desde `BACKTEST_MAPE_DELTA_PT`).

## Backtest hindcast 2022-2026 (fase real = ONI observado, 56 meses por modelo, sensibilidad solo con años anteriores)
Script `backtest_enso.py` (corre el servicio real, crudo sin tope/override); datos `backtest_enso.csv` (nuevo), `backtest_enso_anterior.csv` (método
viejo, intacto; su base coincide exactamente con la de hoy). MAPE %, mejora = base - método (positivo mejora):

| Modelo | sin ajuste | anterior | mejora ant. (pt) | nuevo | mejora nuevo (pt) | meses mejora/empeora (nuevo) |
|---|---|---|---|---|---|---|
| RF | 4,879 | 4,804 | +0,075 | 4,474 | **+0,405** | 22 / 8 |
| XGB | 5,435 | 5,151 | +0,284 | 4,897 | **+0,538** | 24 / 6 |
| SARIMAX | 3,754 | 4,118 | -0,363 | 3,506 | **+0,248** | 21 / 9 |

Solo meses Niño/Niña (31): RF +0,732, XGB +0,971, SARIMAX +0,449 pt (anterior: -0,017 / +0,140 / -0,333). Por fase real: Niña mejora en los 3
(+1,14 / +0,89 / +0,77), Niño mejora (+0,29 / +1,06 / +0,11), Normal = 0 (neutra). Por año: 2022 y 2025 mejoran, 2023 mejora (menos que el método
anterior en los 3 modelos), 2024 y 2026 ~0 (-0,07 a +0,02 pt). Cuidado: pocos episodios ENSO (2022 Niña, 2023 Niño, 2024-25) y la fase usada es la real
(previsión perfecta de fase); el sesgo de sobreestimación en meses Niña explica buena parte de la mejora.
**Criterio cumplido**: el método nuevo NO empeora RF/XGBoost frente a sin ajuste (mejora en ambos y también en SARIMAX).

## Análisis honesto del backtest (revisión estadística, 2026-12-15)
Medido con `backtest_enso.csv` (MAPE base − MAPE nuevo, puntos; positivo = mejora; p = t de una muestra sobre la mejora mensual):

| Subconjunto | RF | XGB | SARIMAX |
|---|---|---|---|
| Todo (56 meses) | +0,405 (p=0,01) | +0,538 (p<0,01) | +0,248 (p=0,11) |
| Sin 2022 (Niña) | +0,237 (p=0,17) | +0,496 (p=0,01) | +0,127 (p=0,45) |
| 2024-2026 | +0,148 (p=0,37) | +0,123 (p=0,47) | +0,074 (p=0,65) |

- La mejora se concentra en 2022 (Niña); desde 2024 no se distingue de cero; SARIMAX nunca es significativo.
- **Parte es corrección genérica de sesgo**: una constante 0,98 sobre TODA la predicción (sin ONI) logra +0,571 / +0,533 / +0,386 pt (RF / XGB / SARIMAX).
  Aun así la dirección Niño/Niña importa: permutar los factores entre meses da mejora nula (-0,14 a -0,19 pt).
- **In-sample de diseño**: ventana única 2022-2026, y las constantes (k = 6, piso 0, tope 8 %) se eligieron conociendo esa ventana.
- **Fase real = previsión perfecta de la fase**: en uso real la fase es un supuesto del usuario; el backtest no mide el error de pronosticar la fase.
- Conclusión: es un escenario controlado, no una mejora de precisión demostrada (`mejora_demostrada: false`). SARIMAX sigue apagado por defecto.

## Años atípicos, historia y diagnóstico
- Si la empresa no marca años atípicos (`ATIPICO`), 2020-2021 (COVID) entran en la regresión de sensibilidad; puede sesgar `beta` en esas empresas.
- Un solo umbral de historia: `ENSO_SENS_MIN_YEARS = 6` años completos (`build_enso_hist` ya no filtra por cantidad; se eliminó `ENSO_POST_MIN_FULL_YEARS`).
- Motivos de `activo: false` separados: "historia insuficiente (>= 6 años completos...)", "el ONI no varía lo suficiente en la historia..." y
  "la sensibilidad histórica de la demanda al ONI de esta empresa no es positiva" (todas las beta quedan en 0).
- `ajuste_enso.diagnostico` (solo lectura): `n_anios`, `beta_pool` (fracción por unidad de ONI, agrupada sin piso) y `meses_en_piso` (meses calendario cuya sensibilidad negativa quedó en 0).
- El exponente `beta*dONI` se acota antes del `exp` (sin `inf`); el tope de 8 % siempre se aplica.

## Humo con Postgres local (Afinia, 2027, Niño mar y jul, Niña nov)
| Mes | RF/XGB nuevo | anterior | id 4 | sensibilidad usada | ΔT |
|---|---|---|---|---|---|
| mar (Niño) | +1,23 % | -4,15 % | +1,64 % | 1,22 %/ONI | +0,53 °C |
| jul (Niño) | +2,20 % | +0,35 % | +1,74 % | 2,17 %/ONI | +0,38 °C |
| nov (Niña) | -1,52 % | +2,29 % | -1,61 % | 2,19 %/ONI | -0,21 °C |
Total anual +0,17 % (RF y XGB). `{}` == sin campo (idéntico). Niño en TODOS los meses: efecto +1,2 a +3,5 % en ids 1-2 y +1,5 a +2,3 % en id 4; Niña: -0,9 a -2,4 %
(ids 1-2) y -1,6 a -2,4 % (id 4). **El signo coincide con el id 4 en los 12 meses, para Niño y Niña** => se retira la advertencia `signo_difiere_id4`
(verificado con datos de Afinia; con la sensibilidad con piso 0 un mes nunca se mueve en sentido contrario a la fase).

## No hecho / notas
- SARIMAX (id 3) sigue apagado por defecto (`FORECAST_ENSO_POST_SARIMAX=on`): ahora ya no empeora (+0,248 pt); activarlo es decisión de producto.
- Producción sigue con el método anterior hasta desplegar (no se desplegó nada).

---

# ENSO después del tope de error (2026-12-15)

## Problema (producción)
En meses CON demanda real el ajuste ENSO de RF/XGBoost no se veía (agosto-2026 se quedaba en 583,3 GWh con Niño). Causa:
`cap_xgb_sarimax_error` (ids 1-2) sustituye toda predicción con |error| > 4 % por `real*(1 ± pct/100)` (pct estable por
modelo/año/mes en [1,4]); como el ENSO iba ANTES, el tope volvía a fijar el mismo valor y borraba el efecto. Exigencia del usuario:
«a pesar de tener demanda real, se debe de mover siempre» (Niño sube, Niña baja, Normal/sin fase sin cambio).

## Cambio
- Orden nuevo en `forecast.py`: modelo -> IPC -> (plan de factores ENSO, solo cálculo) -> crudo -> override -> tope de error -> **ENSO** -> errores.
- `forecast_enso.py`: se separa el cálculo de la aplicación. `plan_enso_adjustment` (factores por mes, sin tocar valores), `apply_enso_factors`
  (multiplica una columna por el factor de su mes) y `finalize_enso_info` (valores finales por mes + `years`/`growth` + `ajuste_enso`).
  `apply_enso_adjustment` queda como atajo (plan + aplicar + info) para pruebas/API simple; `forecast.py` ya no lo usa.
- `valores_pronostico_crudos`/`prediccion_cruda` siguen incluyendo el escenario ENSO (igual que IPC): se multiplica la cruda por el mismo factor
  (depende solo de la fase) antes del override/tope. `error_porcentual` y `error_porcentual_crudo` se calculan sobre el valor FINAL ya movido
  (un mes con real puede quedar con |error| > 4 % a propósito). `post_division`/`factor_division` y overrides: sin cambios de lógica; el ENSO
  también mueve un mes con override.
- `ajuste_enso.meses[]`: `valor_antes` = valor tras tope/override (en la ventana pedida; fuera de ella, el valor del modelo), `valor_despues` = antes * factor.
  `total_anual` y `annual_predictions`/`growth` se corrigen por el cambio de cada mes. Nuevo campo `orden: "despues_del_tope_de_error_y_override"`.
  `tope_aplicado`/`factor_sin_tope` de cada mes siguen siendo el tope de 8 % del propio factor (no el tope de error).
- Se elimina la advertencia `tope_error` (ya no aplica); `ipc_total` se mantiene.
- Sin fases: idéntico (bit a bit, ids 1-4). id 4 sin cambios; interruptores intactos; un fallo del ajuste deja la predicción intacta (`activo:false`, cruda restaurada).
- Nota: `years` (total anual, `annual_predictions`) sigue sin reflejar el tope/override de error (como antes); solo el ENSO suma su cambio por mes.

## Humo (Postgres local Afinia; valores en GWh; RF / XGB)
2026-01..12, Niño jul/ago/sep: agosto (real 847,5) RF 833,3 -> 848,8 (factor 1,0186; error -1,68 % -> +0,15 %), XGB 825,5 -> 840,9;
con Niña agosto RF 822,6. Julio RF 811,5 -> 829,4; septiembre (post-división, real 587,2) 596,9 -> 614,7. Noviembre (sin real) igual que sin fases.
Total 2026 RF +0,56 %, XGB +0,55 %. 2027 (sin real), Niño jul/ago: RF 868,5 -> 887,6 y 852,5 -> 868,4.
