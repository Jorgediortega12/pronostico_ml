# Sesión 2026-12-09 — Revisión en producción de Demanda pronóstico y MPM

## Contexto
Tras desplegar la mesa de ajustes (EPM), el reentrenamiento y el MPM, se revisó todo de punta a punta
en producción (https://sphaerai.jmdatalabs.co, empresa Afinia, usuario admin) con logs del servidor y
pantallas. Servidor: 34.16.159.53, procesos pm2 `pronostico_ml` (rama `develop`, puerto 8004),
`pronosticos_modelo` (EPM, rama `test`), `pronosticos_backend` (Node).

## Cambios hechos
| Qué | Dónde | Commit |
|---|---|---|
| Excel del MPM: el "Total del promedio" se dividía entre 1.000 (salía 0,59 en vez de 590). Ahora es la suma de los promedios diarios, igual que las otras columnas. | `api/services/mpm.py`, test en `tests/mpm_legacy/test_service_demand.py` | bb2602b |
| Perfil Diario (`POST /v1/forecast/day/behavior/`): con periodo futuro y lag 0 fallaba con `'ano'`. Ahora devuelve "No hay demanda histórica entre X e Y con lag de N año(s). Si el periodo es futuro, use un lag de 1 año o más." Mismo tratamiento si falta la demanda mensual. | `api/services/forecast.py` (`get_day_behavior`), `tests/test_day_behavior_sin_demanda.py` (3 pruebas) | 1a38fa7 |
| Clima EPM: descarga siempre los últimos 180 días y conserva el historial (ver repo EPM, commit 62d9b57 en `test` y `main`). | EPM `src/pipeline/update_csv.py` | 62d9b57 |

Ambos commits de este repo están en `develop` y desplegados (pull + `pm2 restart pronostico_ml`).
`main` de este repo quedó en `8e772fe`, sin bb2602b ni 1a38fa7.

## Qué se verificó en producción
- Demanda pronóstico 10–31/12/2026: los modelos Random Forest, XGBoost, SARIMAX y Climático + ONI
  responden 200 (el climático da 556,5 GWh). Perfil Diario carga con lag 1.
- MPM corte 15/11/2026: caluroso 607,3 / soleado 601,5 / fresco 595,7 GWh. El Excel coincide con
  la pantalla (modelo 3: 601,5; promedio: 587,4 tras el fix).
- Pruebas locales: 377 pasan, 58 omitidas (sin `tests/retrain`, que es inestable).

## Pendientes y avisos
- El front muestra siempre "Error cargando el perfil diario"; no enseña el texto del servidor (cambio en Sphere).
- Log de `pronostico_ml`: 3 errores 500 históricos en `/v1/forecast/day/behavior/` por NaN en el JSON
  (`Out of range float values`). No se pudieron reproducir ni fechar.
- `AJUSTES_SERVICE_TOKEN` sin definir en EPM: `/adjustments` queda sin autenticación.
- Clima: la fuente compartida parece traer horas desfasadas (UTC) y repite el día del 13 al 20/12;
  antes del 5/9 solo existe relleno viejo (humedad = temperatura). Lo debe corregir el equipo de la fuente.
- MPM: sin temperatura futura real los modelos 2 y 3 apenas empatan con una regresión simple; la mejora
  grande es un pronóstico de temperatura a 7–15 días. Recalibrar a fin de año (el mercado cambió +38–44%).
- MPM con corte en diciembre da "No hay datos históricos" porque aún no hay demanda de diciembre.
- Exportar en MPM guarda una versión (`predicciones_mpm_20261115`); las pruebas dejaron dos, borrables.
- No probados: Atenea y otras empresas, mesa de ajustes desde la pantalla, versión del front desplegada.
- Servidor: quedan archivos temporales (`/tmp/prueba_clima.py`, `/tmp/refrescar_clima.py`, `/tmp/clima_prueba_*`).
- Test que ya falla antes de estos cambios: `tests/test_holiday_homology.py::...test_christmas_profile_uses_prior_christmases`.

## Referencias
Detalle del trabajo MPM: `docs/work/13_mpm_clima/RESUMEN.md`, `docs/work/14_mpm_auditoria/RESUMEN.md`
y `sessions/2026-12-08-mpm-clima.md`.
