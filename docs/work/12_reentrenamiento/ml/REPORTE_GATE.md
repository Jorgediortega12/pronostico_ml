# REPORTE DE CORRECCIONES · Gate validador (agente ML)

Nada commiteado. Archivos: `api/services/retrain_service.py`, `api/services/model_registry.py`, `api/router/retrain.py`,
`README.md`, `docs/work/12_reentrenamiento/PLAN.md` (AJUSTES AL CONTRATO), `ml/REPORTE.md`, tests en `tests/retrain/`.

## A2 / A3 (alto) · ranking con base común
- Decisión: `mejor_modelo` se calcula SIEMPRE con métricas de la misma base `refit_por_origen` (marca `base` en las métricas guardadas):
  config vigente reajustada en cada origen con la historia a ese origen, mismo soporte común, para los 4 modelos. Ids 1-3 reutilizan la
  corrida del challenger (tras promover, el champion nuevo tiene la misma config, por lo que su MAPE de ranking no cambia: ya no pierde la insignia);
  id 4 ya era por origen. Los modelos no incluidos en una corrida parcial (p. ej. el front manda [1,2,3]) se evalúan igual solo para el ranking
  (solo lectura, sin promover) -> el id 4 se refresca siempre (nota A3). Coste: hasta 3 reajustes por origen extra en corridas parciales.
- Promoción intacta: champion "como se sirve" vs challenger, `mh < mc*(1-margen)` y holgura de sesgo 1 pp; `resultados[].mape_champion` sigue siendo el servido.
- `compute_ranking(data)` es la única fuente: la usan `execute` (-> `job.mejor_modelo`) y `build_status` (-> `status.mejor_modelo`); también el job "sin cambios".
  Si falta alguno de los 4 con la base común (antes del primer reentreno o un modelo falló) no se mezclan ventanas: todos usan la selección histórica del
  artefacto incluido y `status.base_ranking = "historico"` (nuevo campo; `"reciente"` en caso normal).
- Verificado con la BD local `gmr_smoke`: job real [1,3] -> promovidos, `job.mejor_modelo == status.mejor_modelo == 4`, `base_ranking:"reciente"`.

## M2 · fuga de host/usuario/puerto/BD
`sanitize` ahora además oculta `host=/user=/port=/dbname=...`, `server at "x"`, `host name "x"`, `user "x"`, `role "x"`, `database "x"`, `port N`, IPv4 y `a@b`.
Nuevo `safe_error`: excepciones SQLAlchemy/psycopg2 (o con `__cause__` de BD) devuelven "No se pudo acceder a la base de datos de la empresa."
(el detalle queda solo en el log del servidor). Se usa en el job (`error` y `resultados[].razon`) y en el router (`_fail`).

## M3 · carrera en `get_job`
Antes de marcar "interrumpido" se relee el job bajo `tenant_lock` y solo se marca si sigue `en_cola/corriendo` y no hay hilo activo. Test que simula la carrera.

## M6 · cooldown
`cooldown_dias` en la config del tenant (def. 7, 0-60, en GET/PUT `/config`). `execute` guarda `ultima_corrida:{fecha, sin_mejora}` (sin_mejora = todos
`sin_cambio|descartado`; un `error` o una promoción lo desactivan). `check`: si el enfriamiento está activo suprime `mape_alto`/`degradacion` y añade la razón
informativa `cooldown` (no cuenta para `should_retrain`); `nuevo_mes_txf` nunca se suprime; 0 lo desactiva; `force` (run auto) salta el `check`. Campos nuevos opcionales
en `check`: `cooldown:{activo,dias,hasta}`. Contrato compatible: los consumidores que usan `should_retrain` no cambian; los que iteran `razones` verán el código nuevo `cooldown`
(revisar que Node/Front no asuman solo 3 códigos; el front lo muestra como texto).

## M1 · aceptado (documentado)
`check` mide el error reciente con el champion servido; justo tras entrenar con el último mes la ventana es dentro de muestra y `mape_alto`/`degradacion` no disparan
hasta que lleguen meses nuevos (`nuevo_mes_txf` lo cubre). Arreglarlo exige re-ajustar por origen en cada check (más caro) -> no trivial. En README y aquí. Nota relacionada:
la referencia de `degradacion` ahora es la métrica honesta (refit), mientras el error reciente es del champion servido; puede dar falsos positivos leves en modelos aún no reentrenados.

## Tests
`tests/retrain`: 79 passed, 2 skipped (antes 61+2). Nuevos: sanitize (6 formas + normal), `safe_error`, error de BD en job, carrera `get_job`, ranking base común (y estable al promover),
`job.mejor_modelo == status.mejor_modelo`, status histórico, cooldown (suprime / vence / sin mejora previa / 0 / mes nuevo / force / `ultima_corrida`), validación `cooldown_dias` en el router.
`pytest tests` completo (venv con `scipy==1.15.3`): **330 passed, 62 skipped**. Con `ML_DATABASE_URL` -> `gmr_smoke` (Postgres local arriba): `test_integration_db` 2 passed y job real en proceso OK (arriba).
No se levantó uvicorn; sin procesos residuales. Tests ajustados: `test_router::test_config_get_put` (default `cooldown_dias`), `test_integration_db` (conjunto de claves/códigos de `check`).
