# MPM y los escenarios climáticos: resultado (2026-12-08)

## En corto
- **Antes:** caluroso, soleado y fresco daban exactamente el mismo número (0,0 % en 10 fechas de 2024-2026, 4 métodos).
- **Ahora:** en los métodos 2 y 3, caluroso > soleado > fresco en todos los días pronosticados. La brecha
  caluroso-fresco es de 3,5 % a 5 % (9.000 a 29.000 MWh según cuántos días queden por pronosticar).
- Los métodos 1 y 4 no cambian de algoritmo: Sphere no ofrece escenario para ellos.
- **Sin desplegar.** Está en `develop`.

## Por qué no respondía
1. El escenario solo se usaba para rellenar días **sin** temperatura. Con clima en la base, no hacía nada.
2. La corrección por temperatura era débil (~2 %/°C) y solo tocaba algunos días hábiles.
3. La base no tiene la ciudad `Cesar` que pide el método 3.
4. **Dato dañado:** desde el 24-abr-2026, en 16 de cada 24 horas la humedad es igual a la temperatura y la media
   diaria queda ~1,7 °C baja. MPM ahora limpia eso al leer, pero **la carga de clima sigue escribiendo mal**.

## Qué dicen los datos (Afinia)
La demanda sube ~5 % por °C el mismo día y ~6 % si el calor se sostiene tres días (2021 a abr-2026), igual en
hábiles, sábados y domingos. En 2011-2019 era 3,6-4 %, parecido al 3,33 % que comenta el MATLAB original.

## Gráficas (`graficas/`)
1. `1_escenarios_antes_despues.png` — los tres escenarios por método, antes y ahora.
2. `2_brecha_por_corte.png` — brecha caluroso-fresco en 9 fechas.
3. `3_sensibilidad_real_vs_modelo.png` — datos reales contra el modelo.
4. `4_error_fuera_de_muestra.png` — error antes y ahora.

## Error fuera de muestra (métodos 2 / 3)
MAPE diario, %:

| Periodo | Sin temperatura futura: antes -> ahora | Con temperatura futura: antes -> ahora |
|---|---|---|
| 2022-2025 | 5,0 / 4,9 -> 3,8 / 3,8 | 4,3 / 4,3 -> 2,0 / 2,0 |
| 2026 ene-ago | 4,1 / 4,1 -> 3,8 / 3,8 | 4,0 / 4,0 -> 3,2 / 2,9 |
| 2026 oct-nov | 8,3 / 8,1 -> 6,2 / 6,4 | 6,5 / 6,5 -> 3,9 / 3,8 |
| 2026 sep (cambio de mercado) | 37,1 / 37,0 -> 10,2 / 9,9 | 35,8 / 35,8 -> 10,3 / 10,4 |

## Léase con cuidado
- La columna "sin temperatura futura" es la que se parece a producción. La otra es optimista.
- **En 2026, sin temperatura futura, la mejora no viene del clima** sino de cómo se calcula el nivel reciente. El
  clima sí aporta en 2022-2025.
- **Septiembre 2026 no es una validación independiente:** la mejora viene de adaptarse más rápido al cambio de nivel.
- Hay casos peores que antes: error del total en ene-ago 2026 con corte día 10 (1,2-1,4 % -> 1,7-2,0 %); sep-2026 con
  corte día 1 (29-31 % -> 32-34 %). En ene-ago 2026 el método 4 tiene menor error del total (1,46 %).
- **La banda fresco-caluroso no es un intervalo de confianza:** el total real cayó dentro solo ~39 % de las veces.
- La sensibilidad cambia según el periodo (3-5 %/°C antes de 2021, 6-7 % después). Conviene recalibrar cada año.

## Decisiones mías que puedes cambiar
- "Caluroso" y "fresco" = un mes cálido o fresco de cada cinco (P80/P20 de la temperatura media mensual), sumado a
  la temperatura disponible. Para una brecha mayor habría que usar meses más extremos.
- "Soleado" = temperatura de la base si existe; si no, la normal del mes ajustada por los últimos 30 días.
- En el Excel, si el modelo elegido es 1 o 4, los métodos 2 y 3 salen en "soleado" (Sphere mandaba "caluroso" sin
  que nadie lo eligiera). La celda A6 dice qué escenario se usó.
- Volver atrás: `MPM_CLIMATE_MODEL=legacy` (la limpieza de clima se mantiene).

## Otros cambios que se notan
- Un pronóstico baja de 9-11 s a 0,5-1,3 s; el Excel de 37 s a 2,5-3,5 s.
- La tabla de demanda ya trae `temp/max_temp/min_temp` y el clima queda alineado por fecha.
- Por la limpieza del clima, el método 1 también se mueve en sep-nov 2026 (algún día hasta +12 % o más).

## Pendiente fuera de este cambio
- **Sphere (`Mpm.tsx`):** la gráfica pinta el pronóstico desde el día 1 del mes, aunque `prediction` solo trae los
  días no observados. Defecto anterior, no tocado.
- **Carga de clima:** corregir el origen de las horas dañadas y las filas duplicadas.
- **División de mercado:** Sphere y el Excel aplican el porcentaje a las predicciones; confirmar que no descuente dos
  veces después de la fecha límite.

## Sin verificar
- La pantalla de Sphere de punta a punta y las bases reales (todo se midió sobre `afinia2.backup`).
- Atenea u otra empresa: los coeficientes son comunes.
- Semana Santa no tiene tratamiento propio.

## Pruebas y revisión
Dos rondas de revisión (8 ángulos + regresión). Quedan menores aceptados: días de clima parciales sin mínimo de
horas, un día plano (24-abr-2026) no detectado, código XGBoost sin uso en `mpm.py` y duplicaciones pequeñas.
