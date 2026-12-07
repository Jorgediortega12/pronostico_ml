# Sesión 2026-12-07 — Modelo de clima (id=4) con la historia de cada empresa

## Contexto / tarea
- El modelo id=4 toma la demanda de `training/forecast_climate/artifacts/dataset_mensual.csv` (mercado al 100 %),
  no de la base de la petición. Los ids 1-3 sí leen `PRONOSTICO_demands`.
- En las bases, Afinia tiene la historia previa al corte al 70 % y Atenea al 30 % (`demand_split_config`: 2026-08-31, 100 %).
- Evidencia (pronóstico 2027): CSV 9,66 TWh; con historia propia Afinia 6,76 y Atenea 2,90.

## Decisiones confirmadas con el usuario
- Aprobado arreglarlo (2026-12-07). Sin push ni despliegue.
- El usuario pidió NO correr la revisión completa por ángulos: una sola revisión del diff + suite de pruebas.

## Plan
- Inferencia id=4: demanda de la base de la petición (`load_clean_history_session`, cortada en la división); del CSV
  solo clima y ONI. Una sola función compartida con `retrain_service.climate_frame`.
- v3 es invariante de escala; el rollback v2 (pesos a escala 100 %) debe escalarse.
- Sin historia utilizable: error claro, nunca caer en silencio al CSV.
- Pruebas, revisión multiángulo + regresión, verificación contra las bases (solo lectura), commit local.

## Progreso real hasta ahora
- [x] Rama `fix/clima-historia-por-empresa` desde origin/develop (cd8ea55).
- [x] Implementación: `api/services/climate_history.py` (nuevo), `forecast.py` (`usar_historia`), `retrain_service.py`,
  `tests/forecast_climate/test_historia_por_empresa.py`.
- [x] Revisión única del diff (a pedido del usuario). Suite: 346 passed, 60 skipped, 1 failed. El fallo es una prueba
  intermitente de `tests/retrain/test_service.py` (hilo en segundo plano; ya fallaba una antes del cambio; sola pasa).
- [x] Verificación `ForecastService.predict` contra las bases (solo lectura), id=4:
  2027 Afinia 9,66 -> 6,76 TWh; Atenea 9,66 -> 2,90 TWh. MAPE ene-ago 2026: Afinia 42 % -> 4,0 %; Atenea 231 % -> 4,0 %.
  Ids 1 y 3 sin cambios.
- [x] Commit local. Sin push ni despliegue.

## Aceptado / a vigilar
- id=4 ya solo puede iniciar hasta el año siguiente al último mes utilizable de la empresa.
- v3 da error si falta un mes dentro de los últimos 36; se exigen 36 meses (también en v2).
- Rollback v2 con historia más corta que 2011: difiere algo más que la pura escala.

## Otros hallazgos (fuera de este cambio)
- Mesa de ajustes: la API de EPM no tiene `AJUSTES_DATABASE_URL` (503 al crear corrida). Configuración del servidor.
- Reentrenamiento: pantalla aún sin revisar (entrar con Afinia); está en develop, no en main.
