# Endpoint de rendimiento histórico del MPM

`GET /v1/mpm/performance/?months=12&cut_day=1` (JWT como el resto del MPM). Solo backend; la pestaña en Sphere queda pendiente.

## Qué hace
Para cada uno de los últimos `months` meses naturales (terminando en el último mes con demanda real completa) y los métodos 1-4,
reconstruye el pronóstico con corte en `cut_day` llamando a `MPMService._predict_with_legacy_engine` (el mismo código de
`/predict`, contrato intacto) y lo compara con la demanda real. Escenario soleado: type=1 en 2 y 3, type=0 en 1 y 4 (como Sphere).
**Es una reconstrucción con el modelo actual, no los pronósticos guardados en su día** (campo `nota`).

Respuesta: `cut_day`, `scenario`, `nota`, `months[{month, actual_total, methods{"1".."4":{forecast_total, error_total_pct, sesgo_pct, mape_diario}}}]`,
`summary{"1".."4":{meses, error_total_medio, mape_medio, sesgo_medio}}`. Unidades de `total_predictions` (el front divide entre 1e6).
Métricas con la definición de `training/mpm_climate/backtest.score` (copiada, sin importar `training`): error del total del mes
(absoluto y con signo, + = sobreestima) y MAPE diario de los días posteriores al corte.

## Decisiones
- Validación: `months` 1..12 (por defecto 6), `cut_day` 1..28, 422 fuera de rango.
- Se omiten meses con demanda real incompleta, sin demanda en el corte o sin días por pronosticar (febrero con corte 28); un método que falla se omite de ese mes.
- Sin división de mercado, igual que `/predict` (afecta a ambos lados; el % de error no cambia). Respeta `MPM_CLIMATE_MODEL`.
- Caché en memoria por (empresa, mes, corte, método, MPM_CLIMATE_MODEL, suma de demanda real), TTL 6 h (`MPM_PERFORMANCE_CACHE_TTL`); la API es multiempresa, así que la empresa va en la clave.

## Archivos
`api/services/mpm_performance.py` (nuevo), `api/router/mpm.py` (ruta), `tests/mpm_legacy/test_performance.py` (41 pruebas).

## Verificación
- Pruebas nuevas: 27 passed. Suite completa (sin `tests/retrain`): 461 passed, 1 fallo previo (`test_clima_growth_anio_previo_todo_post_division`).
  No se corrió `tests/retrain` (intermitente) ni se tocó `forecast.py`.
- Humo contra Postgres temporal de Afinia (127.0.0.1:55432), servicio con `months=6, cut_day=1`: **17,8 s en frío** (24 predicciones, ~0,74 s cada una), **0,03 s con caché**.
  Meses 2026-05 a 2026-10. Resumen: método 1 error total medio 6,9 % / MAPE 9,6 %; método 2 7,5 / 9,3; método 3 7,4 / 9,2; método 4 9,4 / 11,5.
  Ejemplo (2026-10): actual 576.891.268; método 3 pronóstico 583.936.095, error 1,22 %, sesgo +1,22 %, MAPE 3,53 %; método 1 3,94 %; método 2 2,40 %; método 4 5,16 %.
  Estimado en frío: ~45 s con 12 meses y ~90 s con 24 (el front debería mostrar carga o pedir pocos meses).
- Septiembre 2026 sale con +25 a +33 % de error: el nivel de la demanda cayó ~30 % por la división de mercado (ver `13_mpm_clima/PLAN.md`) y el modelo reconstruido no lo conoce; no es un fallo del endpoint, pero hay que decirlo en la pestaña.
- El humo se hizo llamando al servicio, no por HTTP con JWT; la ruta se prueba con TestClient en las pruebas.

## Ronda 1 de revisión: hallazgos y correcciones (2026-12-14)
- **Marca de división de mercado**: cada mes lleva `afectado_por_division_mercado`. Con división vigente (`demand_split_config`, porcentaje < 100) se marcan los meses
  posteriores a la división (`DivisionMercado.is_post`); sin división se marca el mes con |sesgo| > 20 % en todos los métodos. `summary[m]` ahora trae
  `error_total_mediano` (cifra principal, `cifra_principal`), `error_total_medio`, `error_total_medio_sin_marcados`, `meses_excluidos`, y medianas de MAPE y sesgo.
  Respuesta también: `division_mercado`, `criterio_marcas`.
- **Avisos estructurados**: `tipo_validacion: "reconstruccion_con_modelo_actual"`, `optimista: true`, `avisos[{codigo, texto}]` (temperatura real, coeficientes con los
  mismos años, no son los entregados, nowcast operativo apagado en el backtest, MAPE solo con demanda > 0). `nota` se conserva.
- **Single-flight + límites**: una sola ejecución por clave aunque lleguen peticiones simultáneas (Future en curso; quien espera respeta el presupuesto); `months` default 6,
  máximo 12; presupuesto de tiempo (`MPM_PERFORMANCE_BUDGET_SECONDS`, 40 s): procesa primero los meses recientes y devuelve lo calculado + `meses_pendientes` + `parcial`.
- **Caché**: fallos cacheados 10 min; `metodos_omitidos[{month, method, motivo}]` y `meses_omitidos`; clave con mtime/tamaño de `mpm_clima_v1.json` y `MPM_OPERATIONAL_NOWCAST`;
  sin tenant determinable no se cachea (ya no hay 'default' compartido). Poda FIFO. (`MPM_ONI` no existe en el código actual, no se incluyó.)
- Baja: rollback sin rama muerta, `_last_complete_month` reutiliza `_month_list`.
- **PENDIENTE (no hecho a propósito)**: compartir lecturas de clima/demanda entre los 4 métodos de un mes. Es la causa principal de los ~18 s (en frío ~3 s por mes).
  Humo posterior: ver `sessions/2026-12-14-mpm-oni.md`.
