# ML · Plan del servicio de reentrenamiento (agente ML)

Contrato y reglas: `../PLAN.md` (fuente de verdad). Aquí solo el diseño de implementación.

## Archivos
- `api/services/model_registry.py`: registry por tenant (`ML_ARTIFACTS_DIR/<tenant_id>/`), versiones, champion, rollback,
  escritura atómica (dir temporal + `os.replace`; `registry.json` y `jobs.json` por tmp+replace), poda a `max_versiones`.
- `api/services/retrain_service.py`: check, run (hilo, uno por tenant), evaluación walk-forward champion vs challenger, ranking.
- `api/router/retrain.py` + registro en `api/main.py` (prefijo `/v1/retrain`).
- Hooks: `forecast_rfxgb.load_artifact/artifact_fingerprint(…, tenant_id=)`, `forecast_sarimax.load_artifact/predict_monthly(…, tenant_id=)`,
  `forecast.py` (`predict_v2_full_scale/run_v2_forecast(…, tenant_id=)`, tenant sale de `db.get_bind().url`), `forecast_level.ref_fn_sarimax`.
- Dockerfile (`ML_ARTIFACTS_DIR` + VOLUME), `.env.example`, `.gitignore`, README.
- Tests `tests/retrain/`.

## Diseño de evaluación
- Historia: `load_clean_history_session` (+ `DemandConfigService` -> división). Entrena con `serie` (con imputados), evalúa contra `reales`.
- Walk-forward reciente: últimos `RETRAIN_EVAL_ORIGINS` (def. 12) orígenes mensuales, horizonte 12, `training.common.walkforward.walk_forward`
  + `summarize` con `default_exclusions` (COVID/post-quiebre) y soporte común. Métricas crudas, sin tope.
- Champion = "como se sirve": artefacto congelado (`predict_from_artifact` / SARIMAX `refit=False`). Optimista para orígenes <= su
  `entrenado_hasta` (regla conservadora para promover). Challenger = misma config del champion reentrenada por origen (expanding, sin fuga),
  n_jobs bajo, bajo `RETRAIN_SEMAPHORE`. Promoción: `mape_ch < mape_champ*(1-margen)` y `|sesgo_ch| <= |sesgo_champ|+1`.
- id4: se evalúa con `predict_v3` (spec de `climate_v3.json`, ONI del dataset incluido, demanda del tenant); no se reentrena.
- Ranking: menor MAPE h1-12 entre ids 1-4; empate (<0.1 pp) -> menor |sesgo|. Baseline naive+drift se muestra, no elegible.
- check: sin ajustar modelos; error de los últimos `meses_monitoreo` meses con champion servido, más "nuevo mes txf".

## Fases
1 registry+tests · 2 retrain_service+tests · 3 router+main · 4 hooks · 5 infra/README · 6 suite completa + smoke.
