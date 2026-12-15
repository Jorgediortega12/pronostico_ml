# REPORTE: nivel dentro de la ventana, Climático + ONI (id 4) — 2026-12-15

Rama `fix/clima-nivel-ventana`. Código: `api/services/forecast_nivel_ventana.py` (funciones puras), integración en `api/services/forecast.py` (bloque post-proceso sobre `result_df`, tras `prediccion_cruda` y el override, antes de los errores). Pruebas: `tests/forecast_climate/test_nivel_ventana.py`. Backtest: `backtest.py` (+ `backtest_futuro.csv`).

## Qué hace
Solo id 4, por petición. Con los meses de demanda real de la propia ventana:
1. Residuos `log(real / pronóstico_crudo)` en escala del front (post-división: `real / (pred * factor_division)`), sin meses con override manual ni COVID.
2. Detecta un quiebre de nivel (dos niveles por mínimos cuadrados). Solo actúa si hay ≥6 meses observados, ≥3 a cada lado, diferencia de nivel ≥3 % y reducción del SSE ≥50 %. Si no, identidad. Umbrales fijados antes de correr nada (no se tocaron tras ver 2026).
3. Factor = media de residuos desde el quiebre × n/(n+1), acotado a ±12 %. Completo en los meses desde el quiebre hasta el último real (re-anclaje); en meses futuros se amortigua `0.5^((h-1)/6)`.
4. `valores_pronostico_crudos` / `errores_porcentuales_crudos` quedan SIN la corrección. Campo nuevo `ajuste_nivel_ventana` {activo, mes_quiebre, factor, motivo, aviso, + diagnóstico}, saneado con `json_safe`. `years` se corrige con el delta mensual y `growth` se recalcula.
5. `CLIMA_NIVEL_VENTANA=off` lo apaga (respuesta idéntica, sin el campo). Un fallo interno deja el pronóstico intacto con `activo=false, motivo=error`.
6. Orden: nivel → ENSO. El id 4 aplica ENSO dentro del modelo y ambos factores son multiplicativos, por lo que conmutan.
7. Guarda de escala: con `factor_division != 1`, si el quiebre cae justo en la frontera pre/post-división no se ajusta (el escalón sería el % de división, no la demanda); queda dicho en `motivo`. Con % = 100 no hay forma de distinguirlos.

## Caso 2026 (BD local Afinia, % de división simulado a 70 como en producción; la BD local tiene 100)
Rango 2026-01-01..2026-12-31, id 4. Quiebre detectado en **2026-05** (no fijado a mano), factor 1,051 (nivel pre −2,0 %, post +6,0 %, reducción SSE 0,80).

| mes | real (M) | pron. antes | pron. después | pron/real antes | después |
|---|---|---|---|---|---|
| 2026-05 | 829,3 | 796,2 | 837,2 | 0,960 | 1,010 |
| 2026-06 | 780,6 | 750,3 | 788,9 | 0,961 | 1,011 |
| 2026-07 | 837,9 | 807,8 | 849,4 | 0,964 | 1,014 |
| 2026-08 | 847,5 | 790,3 | 830,9 | 0,932 | 0,980 |
| 2026-09 | 587,2 | 762,9 | 802,1 | 0,909 | 0,956 |
| 2026-10 | 576,9 | 768,9 | 808,4 | 0,933 | 0,981 |
| 2026-11 | sin real | 735,5 | 773,3 | | +5,1 % |
| 2026-12 | sin real | 790,2 | 826,3 | | +4,6 % |

MAPE de la ventana (en la escala del front): 8,75 % → 8,75 % con % = 100 (el quiebre no se detecta porque sep-oct, post-división, ensucian los residuos con el escalón de escala); con % = 70: 4,00 % → 1,77 %. Total 2026 9.209 → 9.524 GWh; growth 2026 +6,8 % → +10,4 %. Ene-abr, rangos sin real (2027: idéntico, campo `activo=false`) e ids 1-3 idénticos; flag off idéntico y sin el campo.

## Honestidad: qué se puede y qué no afirmar
- **Los meses con real (may-oct) ya no son pronóstico independiente.** El MAPE de arriba (4,0 → 1,8) es dentro de muestra por construcción; por eso viaja el aviso y el crudo.
- **Medición fuera de muestra** (`backtest.py futuro`): ventana ene-dic de cada año, real conocido solo hasta el mes m (6..11), error de los meses m+1.. contra su real, misma lógica `compute`. 34 orígenes (2021-2026):
  - 2021-2025 (102 observaciones): MAPE 4,47 % → 3,28 %; mejora en el 52 % de los puntos; con ajuste activo (61 obs.): 5,55 % → 3,56 %, mejora en el 87 %.
  - 2026 (10 obs., 4 orígenes): 7,11 % → 5,26 %.
  - Por horizonte h1..h6: 4,45→2,66, 4,83→3,40, 5,05→3,96, 4,58→3,87, 4,72→4,15, 4,57→4,14.
- **Falsos positivos: NO son ~0.** El ajuste se activó en 23 de 34 orígenes (2021: 4/6, 2022: 6/6, 2023: 4/6, 2024: 6/6, 2025: 0/6, 2026: 3/4). Casi todos con factor chico (≈1 %) o en años donde el modelo sí tuvo un desvío persistente (2022: factor 0,92 y MAPE de ventana 6,9 → 2,5 %); aun así no hay un año «sin quiebre» limpio salvo 2025, y la regla se activa con más frecuencia de la esperada. No se ajustaron umbrales para reducirlo. Ganancia agregada fuera de muestra positiva, pero no uniforme: en los orígenes donde corrige, mejora el 87 % de los puntos futuros; el costo cuando se equivoca no se separó por caso.
- Las ventanas rodantes de 12/9/6 meses (`backtest.py rodante`) muestran el mismo patrón (ver salida; con 6 observados casi nunca se activa).
- Limitaciones: es un solo mercado (Afinia) y pocos orígenes por año, con observaciones solapadas (los IC no son independientes); el quiebre de 2026 es el que motivó el diseño.
- Pendiente: front (chip/ⓘ con `ajuste_nivel_ventana.aviso`), despliegue y comparación en producción con la gráfica del usuario (70 %).

## Actualización (verificación): coherencia de la división y notas
- **Guarda de coherencia de la división** (`DIV_TOL = 0,15`): si en los meses post-división con real la mediana de `real / (pred * factor_division)` sale de [0,85; 1,15], se considera un descuadre de la configuración (p. ej. ~0,7 con % = 100, o ~1,43 con 0,7), NO se ajusta y se informa en `aviso_division` y `motivo`. `ajuste_nivel_ventana` ahora incluye siempre `factor_division` y `primer_mes_post_division`. Con la BD local (% = 100) el humo 2026 pasa a: `activo=false`, cociente post-división 0,76, aviso de descuadre (antes el quiebre simplemente no se detectaba). Con % = 70 no cambia nada: quiebre 2026-05, factor 1,051, mismos valores que la tabla anterior (may-oct pron/real 0,96-1,01 y 0,96-0,98 en sep-oct; nov 773,3 y dic 826,3 millones).
- **Backtest fuera de muestra repetido con PORC=70** (`backtest.py futuro`): resultados idénticos a los de arriba (la guarda no se activa con % = 70 ni en años previos a la división). La corrida anterior ya se había hecho con PORC=70; con % = 100 los orígenes 2026 con sep-oct reales no se ajustarían.
- **Último real excluido:** si el último mes con real tiene override o es COVID, `last_obs` (para el horizonte de la amortiguación) es el mes observado anterior; efecto mínimo, aceptado.
- **Sin meses reales (p. ej. 2027):** el campo sale con `activo=false` y `motivo` explicativo; aceptado y documentado (no es un error).
- **Atomicidad:** en `forecast.py` la nueva `prediccion`, `years` y `growth` se calculan en locales y se asignan juntas al final.
