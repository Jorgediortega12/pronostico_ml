# GATE de regresion - Reentrenamiento automatico GMR (2026-12-02)

Agente de regresion (solo lectura; no se edito codigo ni se hizo commit/stash/checkout). Base de comparacion: `git archive` de `main` / `HEAD` a un directorio temporal (scratchpad) con `node_modules` enlazado; el arbol de trabajo no se toco.

## Veredicto: PASS en los 3 repos (sin regresion). 1 hallazgo ALTO de integracion en la feature nueva (no regresion) + 2 menores.

## A) gmr_en_sphere (feat/reentrenamiento-auto) - PASS
- Entorno: venv nuevo (py3.12) con `requirements.txt` + `scipy==1.15.3` (necesario para statsmodels 0.14.4; con scipy 1.18 no es compatible) + pytest, pyflakes, httpx.
- `pytest tests` COMPLETO (sin ML_ARTIFACTS_DIR): **312 passed, 62 skipped** (skips = integration_db sin BD).
- Base `main` (mismo venv): **251 passed, 60 skipped** (=311). Con `--ignore=tests/retrain` en la rama: **251 passed, 60 skipped** -> identico a la base; los +61 passed / +2 skipped son solo los tests nuevos de `tests/retrain`. Incluye forecast_e2e, forecast_rfxgb, forecast_sarimax, level_adapt, forecast_climate, mpm_legacy: todos verdes.
- Equivalencia de salida sin registry: script con serie sintetica (2016-01..2026-05), `run_v2_forecast` ids 1, 2, 3 (RF, XGB, SARIMAX; id 4 no toca codigo modificado) en `main` vs rama, sin `ML_ARTIFACTS_DIR`: forecast (20 valores) + `info` **identicos byte a byte**. Tambien identico pasando `tenant_id="tenantX"` sin registry (cae al artefacto incluido). Firma nueva `tenant_id` es opcional con default `None`; en `run_v2_forecast` solo se reenvia si es truthy; `tenant_id_from_bind` nunca lanza.
- `python -c "import api.main"`: limpio (solo warnings de pydantic preexistentes).
- pyflakes en archivos tocados: sin hallazgos nuevos. `forecast.py` conserva sus warnings preexistentes (imports duplicados, variables sin usar); la linea nueva (`model_registry` import) no genera aviso. Unico aviso en codigo nuevo: `tests/retrain/test_registry.py:81` variable `v2` sin usar (cosmetico).
- Dockerfile: define `ML_ARTIFACTS_DIR=/data/models_runtime` por defecto; sin registry/champion el resultado es el de arriba (artefacto incluido). Sin volumen montado el registry se pierde en redeploy (documentado).
- No se modificaron autenticacion.py ni mpm.py (login ML y MPM intactos); `main.py` solo agrega `include_router(retrain)`.

## B) Sphere_Backend (feat/gmr-reentrenamiento) - PASS
- `npm test`: **99 pass / 0 fail** (base HEAD: 95/95; +4 tests nuevos de `gmr_reentreno.test.js`).
- `node --check` OK en los 10 archivos .js tocados/nuevos.
- Import ESM (sin levantar servidor) de router demanda, `demanda.service`, cron service, model y utils: OK (se usaron REDIS_HOST/PORT dummy porque `redis.js` abre conexion al importar; preexistente).
- No hay script de lint. `validatorParamsQuery` existe y se usa en otros routers.
- Loader: `initGmrReentrenoCron()` va en su propio try/catch DESPUES de los crons existentes (cron, alertas, EPM); un fallo no afecta a los demas. Los metodos existentes de `demanda.service` (`#callMlApi`, predict, etc.) no cambian; solo se agregan metodos/campos privados.

## C) Sphere (feat/gmr-reentrenamiento) - PASS
- `npx tsc -b`: **178 errores en rama = 178 en base** (los 178 son preexistentes; diff normalizado solo difiere en rutas absolutas del directorio de comparacion). 0 errores en archivos nuevos (`Reentrenamiento.tsx`, tipos, constantes). Un error preexistente en `DemandaPronostico.tsx(663)` (misma linea logica en base).
- `npx eslint` archivos tocados: constants 0, types 0, `Reentrenamiento.tsx` 0, `DemandaPronostico.tsx` 9 err/2 warn (= base 9/2), `providers/demanda/index.ts` 32 err vs 30 en base (+2 `no-explicit-any` en `retrainCall`; mismo estilo que el resto del archivo). `npm run lint` global no se corrio completo (preexistentemente rojo).
- `vite build` (la parte de bundling de `npm run build`; `tsc -b` ya es rojo en base): **OK, built in 15.8s**. `dist/` esta en .gitignore.
- DemandaPronostico: sigue siendo `export default DemandaPronostico` (ahora contenedor con pestanas), `pages/demanda/index.ts` lo reexporta y `routes/router.tsx:26,258` lo monta igual (`<DemandaPronostico />`). La vista original se renombro a `PronosticoVista` (cuerpo sin cambios) y queda montada siempre, solo oculta con CSS al cambiar de pestana -> su estado no se pierde.

## D) Razonamiento happy-path
- Login ML / MPM / predict ids 1-4: sin cambios de comportamiento sin registry (verificado numericamente arriba). Con registry, solo los ids 1-3 con champion del tenant cambian de artefacto (intencional); `resolve_champion_dir` devuelve None ante cualquier error.
- Crons Node existentes: independientes; el nuevo corre cada 10 min y por tenant omite si `auto_activo=false` (default FALSE) antes de llamar al ML.
- Demanda en el front: el unico cambio visible para TODOS los usuarios de Demanda Pronostico es la barra de pestanas nueva sobre la vista (posible desplazamiento vertical del layout; no verificado visualmente).

## Hallazgos (no son regresion de lo existente)
1. **ALTO (feature nueva, integracion Sphere <-> Backend):** `retrainJob` del front envia `GET /reentrenamiento/jobs/:jobId?_ts=...` y la ruta usa `validatorParamsQuery(schema.reentrenoJobParam)` (Joi.object sin `.unknown()`): reproducido, `"_ts" is not allowed` -> **HTTP 400**. El polling de jobs desde la UI fallaria. Arreglo: quitar `params: { _ts }` en `retrainJob` (Sphere `src/providers/demanda/index.ts:474`) o permitir `_ts` en el schema (`reentrenoJobParam`, y `reentrenoHistorialQuery` por consistencia). `retrainStatus` (`_ts`) no tiene validador de query, OK; `retrainHistorial` envia solo `limit`, OK.
2. **MEDIO/BAJO:** el cron recorre todos los mercados de Redis cada 10 min y `getReentrenoConfig` ejecuta `CREATE TABLE IF NOT EXISTS` + `INSERT` (2 tablas) en la BD de cada tenant, incluso los que no usan GMR (mismo patron que alertas). Un tenant con BD inalcanzable genera un error log cada 10 min. Aceptable si se asume el patron de alertas; si no, filtrar por tenants GMR.
3. **BAJO:** +2 `no-explicit-any` en el provider; variable `v2` sin usar en `tests/retrain/test_registry.py:81`.

## Nada quedo corriendo
No hay servidores ni procesos en background (pytest/node/vite terminaron). Archivos temporales solo en el scratchpad (venv, copias de base).
