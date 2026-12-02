# REPORTE · Agente ML (reentrenamiento)

Estado: implementado y verificado. Nada commiteado (rama `feat/reentrenamiento-auto`). Contrato final y ajustes: `../PLAN.md`
(sección "AJUSTES AL CONTRATO"). Diseño: `PLAN.md` de esta carpeta. Hitos: `LOG.md`.

## Qué se entregó
- `api/services/model_registry.py`: registry por tenant (`ML_ARTIFACTS_DIR`, def. `api/models_runtime`), `tenant_id` = sha256(host:puerto/db)[:16]
  sin credenciales, versiones, champion, pila de previos para rollback ("incluido" = artefacto base), poda a `max_versiones` (def. 5, el champion nunca
  se borra, huérfanos se limpian), escritura atómica (dir temporal + `os.replace`; `registry.json`/`jobs.json` tmp + replace), `resolve_champion_dir` barato
  (cache por mtime, nunca lanza).
- `api/services/retrain_service.py`: `check`, `execute` (champion vs challenger + ranking), jobs en hilo (uno por tenant, 409, estado en `jobs.json`,
  jobs huérfanos -> error), `build_status`, `rollback`. Reutiliza `training.common.walkforward` (walk_forward/summarize/default_exclusions/BASELINES),
  `load_clean_history_session`, `forecast_rfxgb.fit_model`, `forecast_sarimax.fit_spec/Artifact`, `clima_v3.predict_v3` y `RETRAIN_SEMAPHORE`.
- `api/router/retrain.py` registrado en `api/main.py` (`/v1/retrain/{status,check,run,jobs/{id},rollback,config}`), JWT y `get_db` existentes.
- Hooks (comportamiento idéntico sin registry): `forecast_rfxgb.load_artifact/artifact_fingerprint/predict_monthly(..., tenant_id=)`,
  `forecast_sarimax.load_artifact/predict_monthly(..., tenant_id=)`, `forecast_level.ref_fn_sarimax`, `forecast.predict_v2_full_scale/run_v2_forecast(..., tenant_id=)`;
  `ForecastService.predict` pasa `tenant_id_from_bind(db)` (la base de la petición).
- Dockerfile (`ML_ARTIFACTS_DIR=/data/models_runtime` + `VOLUME`), `.env.example`, `.gitignore` (`api/models_runtime/`), README (sección nueva).
- Tests `tests/retrain/` (61 sintéticos + 2 `integration_db`).

## Correcciones del gate (A2, A3, M1, M2, M3, M6)
Ver `REPORTE_GATE.md`. Resumen A2: el ranking `mejor_modelo` ya NO usa las métricas del champion congelado. Decisión: los 4 modelos
se evalúan siempre con la configuración vigente reajustada por origen (ids 1-3 = la misma corrida del challenger, que tras promover
es el champion; id 4 ya es por origen) sobre el soporte común, incluyendo los modelos no incluidos en una corrida parcial. La promoción
sigue igual (champion servido vs challenger, margen y sesgo). Esto reemplaza el texto previo "el ranking usa el MAPE del champion".

## Decisiones de diseño
- Champion evaluado "como se sirve" (artefacto congelado: optimista en orígenes <= su `entrenado_hasta`, por tanto la regla de promoción es conservadora);
  challenger = misma config reajustada por origen (expanding, sin fuga). Sin búsqueda de hiperparámetros (determinista y rápido: ~15 s para los 4 modelos en
  una base sintética de 15 años, 12 orígenes, n_jobs=2).
- Mismos puntos para todos (soporte común de `summarize`), sin tope, sin COVID ni post-quiebre. id4: ONI del dataset incluido + demanda del tenant; orígenes sin ONI
  contiguo dan NaN y caen del soporte común.
- `check`: `nuevo_mes_txf` (datos definitivos posteriores a la última evaluación/entrenamiento: `datos_hasta` del registry o `entrenado_hasta` del champion),
  `mape_alto` (> umbral, error de los últimos N meses con el champion servido) y `degradacion` (> 1.25x la referencia y > 1 pp). Tras un job, `datos_hasta` evita
  re-disparar `nuevo_mes_txf` cuando el challenger se descartó.
- `trigger:auto` sin `force` hace `check` interno y no reentrena si no hay motivos (red de seguridad doble con el cron de Node).
- `force` = saltarse ese chequeo; la regla de promoción nunca se salta.

## Verificación
- `pytest tests`: **312 passed, 62 skipped** (antes 251 passed + 60 skipped = 311; los skipped son `integration_db` que requieren la BD "afinia", inexistente en esta máquina).
- Smoke real con uvicorn + Postgres local (`gmr_smoke`, datos sintéticos, `seed_smoke.py`): login -> status -> check -> run (202) -> run (409) -> poll -> status con 3 champions tenant
  -> `POST /v1/forecast/predict/` devuelve valores distintos con champion del tenant vs "incluido" -> rollback a "incluido" y de vuelta. Job completo ~14 s.
  Los tests `integration_db` nuevos pasan contra esa BD. (Los `forecast_e2e` integration_db contra `gmr_smoke` fallan por ser datos sintéticos, no por el cambio; con BD sin definir se omiten.)
- Entorno: statsmodels 0.14.4 falla con scipy >= 1.16 (instalado 1.18 por defecto); usar `scipy==1.15.3`. `httpx` es necesario solo para `test_router.py` (no está en requirements; se omite si falta).

## Cómo probar
```
pip install -r requirements.txt pytest httpx "scipy==1.15.3"
python -m pytest tests/retrain tests            # sintéticos
# humo: crear BD local, python docs/work/12_reentrenamiento/ml/seed_smoke.py (ajustar nombre/host), correr uvicorn con
# ML_DATABASE_URL, JWT_SECRET_KEY, ML_SERVICE_USER/PASSWORD y ML_ARTIFACTS_DIR=<tmp>; luego curl a /v1/retrain/* (ver ../PLAN.md)
```
BD de humo creada y dejada en el Postgres local (puerto 5432): `gmr_smoke` (usuario del sistema, sin clave; incluye tablas de forecast vacías excepto demanda).

## Pendientes / riesgos
- Un solo proceso uvicorn: los locks son de proceso. Con varios workers dos jobs del mismo tenant podrían solaparse (el estado en disco no es un lock distribuido).
  Usar 1 worker o añadir lock de archivo si se escala.
- Reentrenar no cambia hiperparámetros ni busca nuevas specs (decisión consciente). id4 no se versiona (sin pesos).
- Rendimiento con la base real no medido (no hay BD afinia aquí): con 12 orígenes esperar 1-3 min por job.
- La promoción compara contra un champion optimista en orígenes <= su `entrenado_hasta`; con un champion recién entrenado casi nunca promoverá hasta que envejezca (intencional).
- Revisión multi-ángulo (code-review/regresión) no ejecutada por este agente: queda para el orquestador.
