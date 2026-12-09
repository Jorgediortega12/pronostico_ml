# MPM: auditoría crítica y mejoras, ronda 2 (2026-12-09)

## En corto
- Medí MPM contra la demanda real y contra referencias simples con dos auditores independientes. **Sin temperatura
  futura, MPM 2 y 3 empatan con una regresión sencilla** (MAPE 3,99 contra 4,00; total del mes 1,39 contra 1,31 %). El
  clima ayuda cuando se conoce (MAPE 2,30), pero en producción casi nunca se conoce.
- Encontré y corregí **dos errores reales** (método 4 y método 1) y datos de clima falsos que entraban al pronóstico.
- Sumé un cambio con ganancia medida: usar la demanda operativa que va varios días por delante.
- Gráfica: `graficas_ronda2.png`.

## Qué se corrigió
| # | Cambio | Resultado medido |
|---|---|---|
| 1 | **Método 4**: el total del mes ignoraba lo observado | error del total 2,37 a 1,84 % (2022-24) y 1,68 a 1,23 % (2025 y 2026 ene-ago) |
| 2 | **Método 1**: si el primer sábado del mes es festivo, los demás sábados salían en 0 (pasó en ene-2022; volvía en may-2027 y ene-2028) | sábados normales; probado en esas tres fechas |
| 3 | Demanda duplicada (92 fechas de oct-dic 2020, una fila 10 veces menor): sin desempate | elige la fila coherente; 0 diferencias frente a la calibración |
| 4 | Clima falso o parcial entraba al pronóstico (28-nov parcial, 29-nov a 5-dic repetido, 24-abr plano) | descarta esos días en todas las rutas; 2011-2025 sin cambios, 2026 16 días por ciudad |
| 5 | **Excel**: el total con división de mercado multiplicaba también los días reales posteriores a la fecha límite | total = suma de las columnas; en una prueba con 60 % antes no coincidía |
| 6 | **Demanda operativa adelantada** (métodos 2 y 3): `actualizaciondatos` llega varios días antes que `PRONOSTICO_demands` | ver tabla de abajo |

Demanda operativa adelantada, MAPE de esos días / error del total del mes (antes a ahora, parámetros elegidos con 2022-24):

| Periodo | MAPE de esos días | Total del mes |
|---|---|---|
| 2022-24 | 1,96 a 1,63 | 1,18 a 1,13 |
| 2025 | 1,66 a 1,43 | 0,80 a 0,77 |
| 2026 ene-ago | 3,11 a 1,22 | 1,07 a 0,88 |

Con datos reales: con `last_date` 2026-11-17 reemplaza 5 días (18 a 22 de nov) y baja el método 2 de 592,4 a 587,9 GW.
Esos días llevan el dato operativo y por eso no cambian con caluroso/fresco.

Guardas: solo si `last_date` no es anterior a la última demanda comercial, con todas las ucp y 24 horas, con razón
estable (se apaga sola del 1 al 13 de sep-2026), descartando horas absurdas, y sin error si la tabla falta.
Interruptor: `MPM_OPERATIONAL_NOWCAST=off`.

## Gráfica de Sphere (rama aparte)
El total con división de mercado en pantalla tenía el mismo error del Excel. Parche en la rama
`fix/mpm-total-division-mercado` de Sphere (commit `080ee06`, desde `origin/main`; sin PR ni merge). Con él, pantalla y
Excel coinciden también en el mes de la fecha límite. La alineación del pronóstico por fecha ya estaba corregida en
`origin/main`.

## Lo que probé y NO entró
- Factores para festivos y Semana Santa: bajan el error de esos días ~0,5 puntos pero el total no cambia de forma
  distinguible (±0,015).
- Vida media de 10 días y mezcla con la regresión: mejoran un periodo y empeoran otro.
- Usar las estimaciones operativas para el nivel de los días siguientes: empeora 2022-25.
- Tope por tipo de día de 15-20 % y razón de 7 días en el nowcast: no mejoran.

## Cuidado al leerlo
- **Cambio de mercado sin avisar:** si el nivel comercial cambia entre el último día comercial y los días operativos
  (como el 1-sep-2026), el dato operativo no lo ve y la estimación se pasa +38 a +44 %. Es un límite conocido (SPEC).
- Asumí que `actualizaciondatos` no se corrige después de cargarse y que en producción mantiene su adelanto.
- Con 2 y 3 sin temperatura futura, MPM no supera a la regresión; sigue siendo el factor que más pesa.
- Calibración con la limpieza nueva: 5 de 87 parámetros cambian más de 2 % (diferencias de milésimas). No reemplacé el
  artefacto; conviene recalibrar al cierre del año.
- Excel y la suma de series de los métodos 2 y 3 pueden separarse ~0,1 % si falta un día de demanda dentro del mes.
- No probé la pantalla de Sphere ni otras empresas (Atenea), solo la base de Afinia.
- Pruebas: 511 pasan; fallan solo los 2 que ya fallaban antes (`tests/retrain` tiene fallos intermitentes ajenos a MPM).

## Pendiente (no hecho)
- Pronóstico de temperatura real para los 7 a 15 días siguientes: es la mayor palanca (MAPE 3,99 a ~2,3).
- Mostrar una banda empírica de incertidumbre en pantalla (necesita interfaz). Hoy fresco-caluroso cubre 47-57 % del
  total real sin temperatura futura; una banda del 80 % sería -2,7/+4,3 % con el corte el día 1.
- Los cambios de mercado conocidos deberían poder declararse (el corte 1 de sep bajaría de 34 % a ~3 %).
- Corregir en el origen la carga de clima (jano-proxy: 1 de cada 3 horas real, resto relleno).
- Quitar los métodos 1 y 4 del promedio del Excel: decisión de producto.
