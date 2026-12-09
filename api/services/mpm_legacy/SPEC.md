# SPEC — MPM legacy engine (surrogate calibrado)

## Objetivo
Reimplementar en Python el núcleo del fragmento MATLAB en
`references/npm_legacy.md` como motor puro (sin FastAPI/BD).

## Qué motor atiende cada método (API)
| id | Motor en `/v1/mpm/predict` |
|----|----------------------------|
| 1, 4 | motor legacy (esta especificación) |
| 2, 3 | modelo climático `weather_norm.py` (ver abajo) |

Con `MPM_CLIMATE_MODEL=legacy`, o si `artifacts/mpm_clima_v1.json` falta o es inválido, los métodos 2 y 3
vuelven al motor legacy. `predict_month` no cambió: lo que sigue describe f5/f6 tal como quedan en ese
modo.

## Paridad
Estado: **calibrated-surrogate** (no `matlab-rn`).

- Completo: TipoDia, Prom_Dia (medianas), barrido de días similares
  (`for i = 1:3 / switch i`), lineal BAQ `dD = 1.099*dT - 0.01963`,
  AssembledData 10xn, PronosticoTotal `[f3, f5, f6, Prom_Dia]/1e6`.
- Desviaciones deliberadas del fragmento: el total del método 4 suma la demanda observada y `Prom_Dia` solo en los
  días que faltan (el fragmento lo aplicaba al mes entero); y el barrido de sábados ancla en el primer sábado
  no festivo.
- Adaptativo: f5 y f6 usan correctores residuales calibrados con datos
  históricos; no reproducen las redes MATLAB ausentes.
- Parcial: relleno climático por perfiles sintéticos (no `ClimaRef.mat`).

## Contrato del corrector climático
`ClimateAdjuster` opera exclusivamente sobre diferencias de temperatura y
devuelve diferencias de demanda en GW:

- `adjust_baq(dT) -> dD`
- `adjust_3c(dT_baq, dT_car, dT_sm) -> dD`

`CalibratedCurveAdjuster` carga los artefactos versionados
`artifacts/rn_baq_v1.json` y `artifacts/rn_3c_v1.json`. BAQ es una curva
piecewise-linear monótona; 3C es una regresión residual con coeficientes no
negativos. Cada entrada se recorta a `[-5, 5] °C` y la salida a `[-3, 3] GW`.
`FallbackChainAdjuster` usa el lineal legacy
`1.099*dT - 0.01963` si falta el artefacto o su salida no es finita/válida.
`MPM_CLIMATE_ADJUSTER=linear|calibrated` permite fijar el modo; por defecto
se intenta `calibrated`.

**Clipping asimétrico, a propósito.** `CalibratedCurveAdjuster` recorta
entrada y salida; `LinearFallbackAdjuster` **no** recorta ninguna de las dos:
evalúa la recta cruda para conservar la paridad exacta con `f4` del fragmento
MATLAB, que tampoco satura. Por eso, cuando la cadena cae al fallback, el
ajuste devuelto puede salirse de `[-3, 3] GW`.

Los artefactos se generaron offline con
`scripts/calibrate_mpm_climate_adjusters.py` desde
`Combined_Demanda_Clima.csv`. El calibrador empareja días ordinarios del mismo
weekday con referencias de las nueve semanas previas y temperaturas
auxiliares cercanas; excluye sábados, domingos y festivos colombianos
(`holidays_co`), y a igual cercanía climática desempata por la referencia más
reciente. El target es `(P_day-P_ref)/1e6`. BAQ usa isotonic con prior lineal;
3C usa ridge no negativo hacia ese mismo prior.

## Barrido de días similares (`similar_days.py`)
`AssembledData(3,:)` **no** se rellena día a día con la temperatura de cada
día futuro: se hace un barrido por tipo que escribe el mismo valor en todas
las columnas que comparten `(weekday, TipoDia)`.

| Case | Pool | Anclaje `PairDays` | Columnas escritas |
|------|------|--------------------|-------------------|
| 1 Ordinarios | `TipoDia == 0` | primer día del mes con `weekday ∈ 2:6` y tipo 0 | todas con ese `(weekday, tipo)` |
| 2 Sábados | `TipoDia == 1` | primer día del mes con `weekday == 7` y tipo 1 (primer sábado no festivo) | todas con ese `(7, 1)` |
| 3 Dom/festivos | `TipoDia == -1` | — (sin temperatura) | todas con `tipo == -1`, valor = media del pool |

Criterio de desviación, idéntico en case 1 y 2:

- `Desv = mean(DemandaActual) - Demanda(similar)`; sin día similar, `Desv = 8e5`.
- `Desv > 7e5` → media del mes actual (o media del pool si el mes actual está vacío).
- En otro caso → demanda del día similar.
- Si hay día similar pero el mes actual está vacío, `mean([])` es `NaN` y
  `NaN > 7e5` es falso: gana el día similar (no el baseline).

Case 2 sustituye `DemandaActual = Demanda` cuando no hay sábados del mes
actual, así que su baseline nunca cae al pool por la rama de vacío.

El anclaje de sábados exige tipo 1 (el MATLAB no lo exigía): con el primer sábado festivo (ene-2022, may-2027,
ene-2028) anclaba en tipo -1, no había match y los demás sábados del mes salían en 0. El sábado festivo sigue
siendo domingo-festivo (case 3). Domingos y festivos entre semana no tienen el problema: case 3 escribe todas las
columnas de tipo -1 sin anclaje, y case 1 ya exigía tipo 0.

Al final, la demanda real observada pisa sus columnas, igual que
`AssembledData(3,1:size(DemandaActual,1)) = DemandaActual(:,2)'`.

## Fallback climático (`find_climate_reference`)
`pos = f - ProData(i,1)` usa `f` **1-based** sobre `RefData`, así que la
distancia se calcula como `(idx + 1) - target_weekday`. Prioridad:
`pos == -1`, luego `pos == 1`, luego `min|pos|`; siempre se toma la última
fila candidata (`f = f(end)`).

## Mapa de ciudades (provisional)
| Legacy | Serie app        |
|--------|------------------|
| Baq    | bolivar          |
| Car    | bolivar (misma)  |
| Mon    | cordoba_sucre    |
| SM     | cesar            |

## Modelo climático de los métodos 2 y 3 (`weather_norm.py`)
No es paridad MATLAB: reemplaza a f5/f6 en la API porque el escenario casi no movía el pronóstico.

- `Teff_d = Σ_ciudad Σ_L=0..2 beta[ciudad][L]·T(d-L)`, con beta en ln(demanda)/°C y >= 0. Método 2:
  `bolivar`; método 3: `bolivar` y `cordoba_sucre`.
- Cada día observado hasta `last_date` (puede ser de meses anteriores) se lleva a temperatura neutra:
  `z_r = ln(P_r) − Teff_r − cal_r`.
- Diferencias de sábado y domingo-festivo: frente a los hábiles de su misma semana, con los últimos 91 días.
- Nivel común: media robusta de los últimos 42 días (ya descontada esa diferencia), ponderada por recencia
  con vida media de 5 días.
- Pronóstico: `P_d = exp(nivel + diferencia_tipo + Teff_d + cal_d)`; `cal` = efectos de calendario (víspera
  de festivo, fin de año y festivo entre semana).
- Temperatura: la de la base; si falta (o es un perfil copiado de un día contiguo), la mediana del mes y, en
  días posteriores al último con demanda observada, además la anomalía media de los últimos 30 días, que
  decae `exp(-h/30)`.
- Escenario: solo en los días posteriores al último con demanda observada se suma un offset por mes y
  ciudad: caluroso (type=0) = P80 y fresco (type=2) = P20 de las anomalías de la temperatura **media
  mensual** (media del mes menos la mediana de ese mes calendario), agrupando el mes y sus dos vecinos, con
  los últimos 15 años y meses de 20 o más días válidos (mínimo ±0,1 °C). Soleado (type=1) = 0.
- Excel de comparación: los métodos 2 y 3 usan `type` solo si el modelo seleccionado es 2 o 3; si no,
  soleado. El escenario usado se rotula en la celda A6.
- División de mercado en el Excel (`_apply_demand_split`): la demanda real con fecha <= `fecha_limite` se multiplica
  por el porcentaje, la real posterior no, y el pronóstico siempre. El total (`total_predictions`) se rearma como la
  suma de esas dos series ya divididas, porque en los cuatro métodos es observado + pronóstico.
- Demanda duplicada: con dos filas del mismo tipo en una fecha (oct-dic 2020: dos `txf`, una ~10 veces menor) se
  elige la fila de escala coherente con los días vecinos, el mismo criterio de la calibración
  (`training.common.data.deduplicate_daily`); la prioridad txf > txr > tx2 se mantiene.
- Parámetros y climatología: `artifacts/mpm_clima_v1.json`, generado con
  `python -m training.mpm_climate.calibrate`; validación con `python -m training.mpm_climate.backtest`.

## Limpieza de clima (`climate_clean.py`)
Aplica a toda la ruta MPM (los cuatro métodos): descarta ceros y NaN; si en un día humedad == temperatura
en 8 o más horas, usa solo p3, p6, ..., p24 y de esas descarta también las que repiten humedad == temperatura; una
fila por fecha. Un día queda sin clima (todo `None`) si sus temperaturas válidas son menos de 6 o dejan un tramo de
seis horas sin dato, si las 24 temperaturas son idénticas (día plano, 24-abr-2026) o si su perfil de 24 temperaturas
es idéntico al del día anterior (relleno copiado, 29-nov a 5-dic-2026; en un tramo se conserva el primer día, que es el original, y se anulan los siguientes): también en lo que se publica y en lo que
recibe el método 1 (que rellena esos huecos con el perfil sintético). `ClimateService` no cambia. Efecto sobre la
base de respaldo: solo cambian días de 2026 (16 por ciudad de 297) y uno de 2010 (5 horas); 2011-2025 no cambia.

## Demanda operativa adelantada (`operational.py`, métodos 2 y 3)
`actualizaciondatos` (`ucp`, `fecha`, `p1..p24`, MWh/h) de la MISMA base de la petición llega unos 5 días por
delante de `PRONOSTICO_demands`. `(suma de todas las ucp) * 1000 * mediana de la razón comercial/operativa de los
14 días previos` estima la demanda con MAPE ~1,4 % en los días con dato. Para las fechas sin demanda comercial pero
con dato operativo completo, `prediction` es esa estimación (el resto se pronostica como antes, y la respuesta
conserva sus campos). Guardas: `MPM_OPERATIONAL_NOWCAST` distinto de `off` (también apagan `0`, `false`, `no` y `apagado`); la última demanda comercial de la base
no puede ser posterior a `last_date` (si no, sería mirar el futuro); solo días con todas las ucp y 24 horas > 0;
ventana de 14 días con >= 10 razones y ninguna a más de 10 % de la mediana (se apaga sola ante un cambio de nivel
comercial: del 1 al 13 de sep-2026); hasta 14 días después del último comercial; el día operativo debe estar a
menos de 40 % de la mediana de la ventana, la estimación a menos de 25 % de la mediana comercial reciente de su tipo
de día, y ninguna hora de una ucp puede salirse de [0,5x, 2x] de su mediana pesando más de 5 % de esa hora (descarta
el día). Afinación: la razón del mismo tipo de día (hábil, sábado, domingo-festivo)
con 56 días, si hay >= 5 y su dispersión es <= 6 %. Si la tabla no existe o la consulta falla se sigue sin ella,
sin error (savepoint, la transacción de la petición no se aborta).

Backtest (walk-forward, demanda comercial cortada 3, 5 y 7 días antes que la operativa; parámetros elegidos con
2022-2024): MAPE de esos días 1,96 -> 1,63 % (22-24), 1,66 -> 1,43 % (25), 3,11 -> 1,22 % (26 ene-ago); MAPE del
mes 3,03 -> 2,93, 2,77 -> 2,65, 3,26 -> 2,56; error del total del mes 1,18 -> 1,13, 0,80 -> 0,77, 1,07 -> 0,88.
Descartado: alimentar el nivel de los días siguientes con la estimación (empeora 2022-2025: MAPE del mes
2,93 -> 3,05 y 2,65 -> 2,86; solo ayuda tras el cambio de sep-2026, que no es validación independiente) y mezclar
50/50 con el modelo (mejora 2022-2025 pero empeora 2026). Límite conocido: un cambio de nivel comercial entre el
último día comercial y los operativos no se puede detectar hasta que llegan datos comerciales nuevos (el cambio de
mercado de sep-2026 daría +38 a +44 % medido con el 1 al 14 de sep). Probado y descartado: tope de 15-20 % por tipo
de día (empeora ene-ago 2026) y ventana de 7 días (peor en 2022-24; el sesgo de nov-2026 es -1 % con 7 o 14 días).

## Días especiales (no incluido)
Factores por festivo, Semana Santa y fin de año ajustados con 2022-2024 bajan el MAPE de esos días ~0,5 puntos
en 2025 y 2026, pero el MAPE global solo baja 0,04-0,06 y el error del total del mes cambia -0,015 +- 0,013 (2025) y
-0,004 +- 0,015 (2026): sin diferencia distinguible, con categorías de 3 a 33 días. No se incluyó.

## method_id → legacy
| id | Fuente                         |
|----|--------------------------------|
| 1  | sum(f3) días similares         |
| 2  | sum(f5) surrogate calibrado BAQ |
| 3  | sum(f6) surrogate calibrado 3C  |
| 4  | observado + Prom_Dia × [NLab,NSáb,NFestDom] de los días que faltan |

f4 (lineal) se calcula pero **no** entra en los 4 totales.

## Limitaciones conocidas
Diferencias aceptadas frente al fragmento MATLAB, por falta de datos o de
alcance del motor puro:

1. **Redes neuronales de ajuste climático.** No existen
   `RN_AjusteClimaBAQ.mat` ni `RN_AjusteClima3C.mat`. f5/f6 son surrogates
   residuales calibrados y conservan monotonía/sensibilidad, pero no prometen
   igualdad numérica con las RN MATLAB.
2. **`ClimaRef.mat` / perfiles sintéticos.** El relleno de días sin clima usa
   perfiles deterministas por escenario y día de semana (`climate_fill.py`)
   en lugar de las series de referencia Caluroso/Soleado/Fresco del legacy.
3. **Baq ≡ Car.** La app solo expone tres series climáticas
   (`bolivar`, `cordoba_sucre`, `cesar`), de modo que Barranquilla y
   Cartagena comparten `bolivar`. En calibración, `t_CTG` se duplica para
   Baq/Car y `t_VDP` representa SM; `t_MON` solo restringe el matching. Por
   tanto el modelo 3C degenera de forma explícita a dos señales independientes.
4. **Exclusión de días atípicos (columna 107).** El legacy hace
   `DataBaseED(DataBaseED(:,107) == 0,:) = []` antes de calcular. Aquí el
   filtro vive en la capa de datos: el motor recibe `demand_by_date` y
   `previous_days_demand` ya depurados.
5. **Días previos sin temperatura.** `previous_days_demand` admite dos
   contratos: `(fecha, demanda)` y `(fecha, demanda, temp_baq)`. Con la
   3-tupla el día previo entra al match por temperatura de `RefDays` igual que
   en MATLAB. Con la 2-tupla se marca `temp_baq = NaN`: alimenta las medias de
   los pools pero queda fuera del match, porque `round_temp` propaga NaN y
   `NaN != NaN`. La brecha es solo de disponibilidad de datos en la capa que
   llama al motor, no del motor.
6. **Pools vacíos.** MATLAB devuelve `NaN` al promediar un pool vacío; aquí se
   devuelve `0.0` para no propagar NaN a `PronosticoTotal`.
7. **Observados fuera del prefijo.** El legacy asume que los días observados
   son el prefijo `1..N` del mes. La versión Python pisa con demanda real
   cualquier día presente en `demand_by_date`, aunque haya huecos; el ajuste
   climático sí sigue usando el conteo de prefijo.
