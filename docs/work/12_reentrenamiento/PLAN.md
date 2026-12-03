# 12 · Reentrenamiento automático GMR (fuente de verdad)

## ESTADO ACTUAL / COMO RETOMAR
- Fase: contrato fijado, agentes por lanzar. Ver `LOG.md` (hitos) y `sessions/2026-12-01-reentrenamiento-auto.md`.
- Ramas locales (sin push): gmr_en_sphere `feat/reentrenamiento-auto`; Sphere_Backend `feat/gmr-reentrenamiento` (desde origin/test); Sphere `feat/gmr-reentrenamiento` (desde test).
- Reglas: NO push, NO commit hasta revisión limpia; no checkout/clean/stash; sin credenciales en docs.
- Plan aprobado: ~/.claude/plans/unified-waddling-treehouse-of-662bbe80-3f72-4aab-850e-2acacdc2e22a.md

## Objetivo
Monitoreo + reentreno manual + reentreno automático (cron) con promoción segura (champion/challenger) y ranking de "mejor modelo" para los modelos mensuales id1 RF, id2 XGBoost, id3 SARIMAX, id4 Clima+ONI v3, integrado en Sphere (módulo Demanda Pronóstico).

## Reglas de negocio
- Artefactos y registry POR TENANT: `ML_ARTIFACTS_DIR/<tenant_id>/...`, tenant_id = sha256(host:puerto/basededatos)[:16] (sin usuario/clave). Sin registry → artefactos incluidos en `api/models` (comportamiento actual intacto).
- Challenger se entrena con historia limpia (`load_clean_history_session`), se compara con champion con el MISMO walk-forward reciente (métricas crudas, sin tope, sin fuga). Promueve solo si `mape_challenger < mape_champion*(1-margen)` (margen def. 0.02) y `|sesgo|` no peor por > 1 pp. Escritura atómica; conserva últimas 5 versiones; rollback a la versión previa.
- id4 (sin pesos): se evalúa y rankea; "versión" = spec vigente; no se reentrena.
- Ranking `mejor_modelo`: menor MAPE walk-forward reciente (h1-12) entre ids 1-4 (baseline naive+drift se muestra pero no es elegible); empate (<0.1 pp) → menor |sesgo|.
- Un job por tenant a la vez (409 si hay uno corriendo).

## CONTRATO ML (FastAPI, prefijo /v1/retrain, JWT, database_url por petición como el resto)
Todos responden JSON. IDs de modelo: 1,2,3,4.

- `GET /v1/retrain/status` →
```
{ "tenant_id": "...", "mejor_modelo": 3, "criterio": "mape_wf_h1_12",
  "ultimo_entreno": "2026-12-01T03:30:00Z"|null, "job_activo": "<job_id>"|null,
  "modelos": [ { "id":1,"nombre":"Random Forest","version":"v20261201T0330"|"incluido",
     "origen":"tenant"|"incluido","entrenado_hasta":"2026-08","fecha_entrenamiento":"..."|null,
     "mape":5.2,"mape_h1_12":4.9,"sesgo":0.3,"elegible":true,"es_mejor":false,"promovible":true,
     "versiones":[{"version":"...","fecha":"...","mape":5.2,"champion":true}] } ],
  "baseline": {"nombre":"naive+drift","mape":4.24} }
```
- `POST /v1/retrain/check` body `{database_url}` →
```
{ "should_retrain": true, "razones":[ {"codigo":"nuevo_mes_txf|mape_alto|degradacion","detalle":"..."} ],
  "metricas_recientes":[{"id":1,"mape_ult_meses":6.1,"meses":6}], "evaluado_en":"..." }
```
- `POST /v1/retrain/run` body `{database_url, modelos?:[1,2,3,4], trigger:"manual"|"auto", usuario?:string, force?:bool}` → 202 `{ "job_id":"...", "estado":"en_cola" }`; 409 si job activo.
- `GET /v1/retrain/jobs/{job_id}` →
```
{ "job_id":"...","estado":"en_cola|corriendo|completado|error","progreso":0-100,"paso":"texto",
  "trigger":"manual|auto","inicio":"...","fin":"..."|null,"error":null|"msg",
  "resultados":[ {"id":1,"decision":"promovido|descartado|sin_cambio|error",
     "version_nueva":"...","mape_champion":5.6,"mape_challenger":5.1,"razon":"..."} ],
  "mejor_modelo": 3 }
```
- `POST /v1/retrain/rollback` body `{database_url, modelo, version?}` → `{ok:true, modelo, version_activa}`.
- `GET /v1/retrain/config` / `PUT /v1/retrain/config` (database_url en query / body) →
  `{ "margen_promocion":0.02,"umbral_mape":7.0,"meses_monitoreo":6,"modelos":[1,2,3,4],"max_versiones":5 }`
- Errores: `{detail:"..."}` con 4xx/5xx; nunca incluir database_url.

## CONTRATO NODE (/api/v1/admin/dashboard/demanda/reentrenamiento/...)
Todas devuelven el envoltorio estándar de SuccessResponse; `data` = JSON del ML salvo `historial`/`config`.
- `GET status`, `POST check`, `POST run {modelos?}` (trigger manual, usuario = req.user), `GET jobs/:jobId`, `POST rollback {modelo, version?}`, `GET config`, `PUT config {auto_activo, hora, margen_promocion, umbral_mape, meses_monitoreo, modelos}`, `GET historial?limit=`.
- Tablas tenant (ensure perezoso): `gmr_reentreno_config(id=1, auto_activo bool def false, hora text def '03:30', margen_promocion, umbral_mape, meses_monitoreo, modelos int[], updated_at)`; `gmr_reentreno_historial(id serial, job_id, trigger, usuario, estado, inicio, fin, resultados jsonb, mejor_modelo, error)`.
- Cron `gmr_reentreno_cron.service.js`: diario 03:30 America/Bogota, por tenant con auto_activo → check → si should_retrain → run (trigger auto) → poll hasta fin → guardar historial.

## FRONT
Pestaña "Reentrenamiento" en `views/pages/demanda/DemandaPronostico.tsx` (componente nuevo `components/Reentrenamiento.tsx`): estado/leaderboard con insignia Mejor modelo, "Reentrenar ahora" (Swal confirm + polling 3 s a jobs/:id + useProgresoModulo), config auto, historial, rollback. Tipos en `types/demanda.d.ts`.

## Agentes (cada uno: PLAN.md propio en su carpeta, LOG.md por hito, REPORTE.md al cerrar)
- 12_reentrenamiento/ml: gmr_en_sphere (archivos nuevos + hooks mínimos en forecast_rfxgb/forecast_sarimax/main.py).
- 12_reentrenamiento/node: Sphere_Backend. 12_reentrenamiento/front: Sphere.

## AJUSTES AL CONTRATO (agente ML, implementación real; Node y Front: leer esto)
Implementado en `api/router/retrain.py`. Cambios/precisiones respecto al contrato de arriba:
- `database_url`: en el cuerpo (POST/PUT) o query (`?database_url=`, GET) o header `X-Database-Url` (lo resuelve `get_db`). JWT: el login de cuenta de servicio de siempre.
- `GET /status`: `versiones` de cada modelo 1-3 incluye siempre la entrada `{"version":"incluido",...}` (artefacto base) además de las del tenant; `rollback` acepta `version:"incluido"` o sin `version` (= champion anterior; vuelve a "incluido" si no había otro). id 4: `version:"v3"`, `versiones:[{"version":"v3"}]`, `promovible:false`. Antes del primer reentreno las métricas salen de la selección histórica del artefacto incluido (no de la ventana reciente) y `mejor_modelo` se calcula con ellas; tras un job, de la ventana reciente.
- `POST /run`: `trigger` solo `manual|auto`; `modelos` ids 1-4 (si se omite, los de `config.modelos`). Con `trigger:"auto"` y sin `force` el ML ejecuta `check` internamente y, si no hay motivos, el job termina `completado` con todos `sin_cambio` (razón "El monitoreo no encontró motivos…"). 202 `{job_id, estado:"en_cola"}`, 409 `{detail}` si el tenant tiene un job activo. Un job que quedó "corriendo" tras reiniciar el servicio se reporta `estado:"error"` ("interrumpido").
- `GET /jobs/{id}`: 404 si el job no existe en ese tenant. `resultados[].decision`: `promovido|descartado|sin_cambio|error`; `razon` en español, sin URLs.
- `POST /rollback`: errores `409` (nada a lo cual volver / versión ya activa / job activo), `404` (versión inexistente), `422` (modelo 4). Respuesta `{ok:true, modelo, version_activa}` (`"incluido"` si vuelve al artefacto base).
- `GET/PUT /config`: solo guarda `margen_promocion (0-0.5), umbral_mape, meses_monitoreo (1-24), modelos, max_versiones (2-20)`; ignora `auto_activo` y `hora` (viven en las tablas de Node). PUT devuelve la config completa.
- (Correcciones del gate) `GET/PUT /config` incluye `cooldown_dias` (int 0-60, def. 7; opcional en el PUT). `POST /check` añade el campo opcional `cooldown: {activo:bool, dias:int, hasta:iso|null}` y, cuando el enfriamiento suprime `mape_alto`/`degradacion`, una razón `{codigo:"cooldown", detalle}` que NO cuenta para `should_retrain` (codigos posibles ahora: `nuevo_mes_txf|mape_alto|degradacion|cooldown`). `GET /status` añade `base_ranking: "reciente"|"historico"`. El ranking `mejor_modelo` usa una base común (re-ajuste por origen para los 4 modelos, siempre evaluados aunque la corrida sea parcial) y es el mismo en `job.mejor_modelo` y `status.mejor_modelo`; las métricas `mape/mape_h1_12/sesgo` de `modelos[]` salen de esa base (la regla de promoción sigue comparando champion servido vs challenger; `resultados[].mape_champion` es el del champion servido). Los errores de BD llegan como "No se pudo acceder a la base de datos de la empresa." y los mensajes ocultan host/usuario/puerto/nombre de BD. `jobs.json` y `registry.json` ganan campos internos (`ultima_corrida`).
- `POST /check` puede tardar unos segundos (lee la historia y evalúa los 4 modelos): llamarlo con timeout generoso (>= 60 s). `metricas_recientes[].mape_ult_meses` es el error de los últimos `meses_monitoreo` meses pronosticando desde `último-meses` con el champion servido.
- Un job completo (4 modelos, base sintética de ~15 años) tarda ~15 s; con datos reales y 12 orígenes calcular 1-3 min. Variable `RETRAIN_EVAL_ORIGINS` (def. 12) lo acota.
- Errores genéricos del servicio: `{detail}` (422 validación sin `input`, 400 `database_url` inválida, 500 genérico sin detalle de BD).
