# GATE VALIDADOR · Reentrenamiento automático GMR

Validador solo lectura. Diff real de gmr_en_sphere (`feat/reentrenamiento-auto`), Sphere_Backend (`feat/gmr-reentrenamiento`), Sphere (`feat/gmr-reentrenamiento`). Nada commiteado ni modificado.

Veredicto: **NO APTO para entregar** hasta corregir C1 y C2 (dos flujos centrales rotos en la integración Front <-> Node) y A1 (credenciales en logs). El servicio ML y los hooks están bien construidos.

Verificación ejecutada: `node --test tests/gmr_reentreno.test.js` (Sphere_Backend) 4/4 OK; `tsc --noEmit -p tsconfig.app.json` (Sphere) sin errores en archivos de demanda; esquemas Joi probados directamente con `node -e`. Tests Python (`tests/retrain`) NO ejecutados: el entorno de esta máquina no tiene pytest/statsmodels (el reporte ML dice 312 passed, 62 skipped; no verificado por mí).

---

## CRITICO

### C1. "Guardar configuración" siempre responde 400 (Front -> Node)
- Front: `Reentrenamiento.tsx:180` hace `setConfig({ ...CONFIG_DEFECTO, ...r.data })` con TODO lo que devuelve Node, y `:440` envía `{ ...config, hora }`.
- Node: `gmr_reentreno.query.js:33-37` (`getConfig`) devuelve también `updated_at`; tras guardar, `demanda.service.js` (`updateReentrenoConfig`) devuelve además `ml_sincronizado` y `Reentrenamiento.tsx:444` lo vuelve a meter en el estado.
- Node: `schema.js` `reentrenoConfig` es `Joi.object({...})` sin `.unknown()`/`stripUnknown`, y `middleware/validator.js` no usa opciones.
- Evidencia: `reentrenoConfig.validate({...base, updated_at:"..."})` -> `"updated_at" is not allowed` (probado). Lo mismo con `max_versiones`.
- Escenario: usuario abre la pestaña, cambia la hora o activa el automático, pulsa Guardar: Swal "No se pudo guardar". El reentrenamiento automático no se puede activar desde la UI.
- Fix: (a) front: construir el body solo con `auto_activo,hora,margen_promocion,umbral_mape,meses_monitoreo,modelos` (y no meter `updated_at`/`ml_sincronizado` en el estado); (b) opcional defensa: `.unknown(true)` o `stripUnknown` en `reentrenoConfig`.

### C2. El polling del job devuelve 400 (Front -> Node), la UI pierde el seguimiento
- Front: `providers/demanda/index.ts` `retrainJob` envía `params: { _ts: Date.now() }` (también `retrainStatus`, esta última sin problema).
- Node: la ruta `GET /reentrenamiento/jobs/:jobId` usa `validatorParamsQuery(schema.reentrenoJobParam)` (`demanda/index.js`), que valida `{...params, ...query}` con `Joi.object({jobId})` sin `allowUnknown` (`middleware/validatorParamsQuery.js`).
- Evidencia: `Joi.object({jobId}).validate({jobId:"abc",_ts:"1"})` -> `"_ts" is not allowed` (probado).
- Escenario: "Reentrenar ahora" -> 202 OK, el job corre en el ML, pero cada tick de 3 s recibe 400; a los 4 errores (`MAX_POLL_ERRORS`, ~12 s) se corta el polling y se muestra "Se perdió la conexión...". Nunca aparece el Swal de resultado ni la tabla de resultados; "Actualizar" -> `recargarTodo` -> `retrainJob(job_activo)` vuelve a fallar con 400 y la retoma de job activo tampoco funciona. (El historial sí se cierra por el seguidor server-side `seguirJobReentreno`.)
- Fix: quitar `_ts` de `retrainJob` (y de `retrainStatus` por consistencia; el cache-busting no hace falta con axios) y/o `Joi.object({...}).unknown(true)` en `reentrenoJobParam`.

---

## ALTO

### A1. Credenciales de la BD en la URL de las peticiones GET Node -> ML
- `demanda.service.js` `#callMlGet` (~l.683): `?database_url=${encodeURIComponent(postgresql://usuario:clave@host:puerto/db)}` para `status`, `jobs/:id` y (via polling cada 10-15 s de cron y seguidor) muchísimas veces al día.
- uvicorn registra por defecto el access log con path + query (`CMD ["uvicorn", "api.main:app", ...]` en Dockerfile, sin `--no-access-log`): la clave queda en claro (url-encoded) en los logs del ML y en cualquier proxy intermedio. El resto de la API (POST) la manda en el cuerpo.
- Fix: enviarla en el header `X-Database-Url` (ya soportado por `get_db`, `api/config/database.py::_url_de_la_peticion`) en `#callMlGet`. Cambio de ~3 líneas.

### A2. El ranking "Mejor modelo" compara métricas no comparables (champion congelado dentro de muestra vs. honestas)
- `retrain_service.py:612-613` evalúa el champion "como se sirve" (artefacto congelado) sobre los últimos 12 orígenes; para orígenes <= `entrenado_hasta` el champion ya vio esos meses (dentro de muestra). El id 4 (`climate_predictor`, :159-180) y el challenger sí se evalúan honestamente por origen, y el baseline también.
- `:631`/`:637`: si se descarta el challenger el ranking usa el MAPE del champion (optimista); si se promueve usa el del challenger (honesto) -> el modelo que acaba de mejorar "empeora" en el ranking frente a los que no se tocaron.
- `build_status:404` y `fallback_metrics` mezclan métricas históricas de selección (otra ventana) con las de la ventana reciente.
- Escenario: artefacto entrenado hasta el último mes: RF/XGB/SARIMAX salen con MAPE casi de entrenamiento y el id 4 casi nunca gana; tras promover un challenger su MAPE sube y puede perder el badge. El cliente ve un "Mejor modelo" sesgado.
- El agente ML lo documentó como "optimista y conservador para la promoción" (válido para `decide`), pero no es válido para el ranking.
- Fix: para el ranking usar solo puntos fuera de muestra (objetivo > `entrenado_hasta` del champion) o métricas de la misma "config reajustada por origen" para todos los modelos 1-3; y no mezclar `fallback_metrics` con ventana reciente (marcar el origen de la métrica en el status).

---

## MEDIO

### M1. Detección de degradación ciega justo después de promover/entrenar
`recent_error` (:442-453) pronostica la ventana de los últimos `meses_monitoreo` con el champion servido; si el champion se entrenó con datos hasta el último mes (típico tras una promoción) toda la ventana es dentro de muestra, el MAPE sale artificialmente bajo y `mape_alto`/`degradacion` no disparan hasta que lleguen meses nuevos. Solo `nuevo_mes_txf` compensa. Fix: en `check` medir solo meses > `entrenado_hasta` o re-ajustar a `origen` como el challenger.

### M2. Los mensajes de error del job pueden filtrar host/usuario de la BD
`sanitize` (:91-93) solo elimina URLs `esquema://...`. Un `OperationalError` de psycopg2 trae `connection to server at "10.x.x.x", port 5432 failed: FATAL: password authentication failed for user "usuario"`; eso va a `job["error"]` (:585) y a `resultados[].razon` (:640), se devuelve por `GET /jobs/{id}`, Node lo guarda en `gmr_reentreno_historial.error` y el front lo muestra (Swal y tabla). No expone la clave, sí servidor interno y usuario. `redactSecrets` de Node tampoco lo cubre. Fix: para excepciones de SQLAlchemy/psycopg2 devolver un mensaje genérico ("No se pudo acceder a la base de datos de la empresa") y dejar el detalle solo en el log del servidor.

### M3. Carrera en `get_job` puede degradar un job completado a "error"
`retrain_service.py:522-528`: se lee el job (estado `corriendo`), el hilo termina y libera `_ACTIVE`, luego `active_job(...) != job_id` es verdadero y `_save_job(reg, job)` escribe el snapshot viejo con `estado:"error"` pisando el `completado` y sus `resultados`. Ventana de milisegundos (poll cada 3 s del front + 10 s del seguidor), pero el efecto es feo (historial en error aunque se promovió). Fix: dentro de `tenant_lock` releer el job, y solo marcar interrumpido si sigue en `en_cola/corriendo`.

### M4. Carrera al crear las tablas del tenant
`gmr_reentreno.model.js:14-19`: `ensureTables` marca "lista" solo después del `await`; el front dispara `config`, `historial` (y `status`) en paralelo al abrir la pestaña (`Promise.all`, `Reentrenamiento.tsx:256`). En la primera apertura de una empresa dos `CREATE TABLE IF NOT EXISTS` concurrentes pueden fallar con `pg_type_typname_nsp_index` (duplicate key) -> 500 en config o historial. Fix: memoizar la promesa por clave (`Map<key, Promise>`) y borrarla si falla.

### M5. Sincronización de la config Node -> ML es silenciosa y no se reintenta
- `updateReentrenoConfig` empuja la config al ML "mejor esfuerzo" y devuelve `ml_sincronizado`, pero el front lo ignora (no hay referencias) y el cron no la resincroniza. El `check` del ML usa SU config (`umbral_mape`, `meses_monitoreo`, `modelos`, registry.json); si el PUT falló, el cron decide con valores viejos/por defecto.
- Joi acepta `umbral_mape: 0` (`min(0)`) pero el ML exige `gt=0` -> el PUT al ML falla (422) y la config queda desincronizada sin aviso. El front sí valida >0.
- `max_versiones` no es alcanzable desde Node/Front.
- Fix: mostrar aviso si `ml_sincronizado === false`; empujar la config al ML en `procesarTenant` antes del `check`; `Joi.number().greater(0)`.

### M6. Reentrenos diarios innecesarios mientras `mape_alto` persista
En `check` (:486-488) un MAPE reciente > umbral dispara `should_retrain` cada noche aunque el reentrenamiento no pueda mejorarlo (challenger descartado). El cron ejecuta un job completo (1-3 min con datos reales) todas las noches, compitiendo con el semáforo de los forecasts en vivo. Fix: enfriamiento (no volver a disparar por `mape_alto` si el último job ya descartó a todos y `datos_hasta` no cambió).

### M7. El job pesado corre en hilos del mismo proceso web
Un único worker uvicorn atiende forecast y reentrenos; los ajustes (RF/XGB/SARIMAX x 12 orígenes) toman `RETRAIN_SEMAPHORE` (2 cupos) y CPU/GIL. Durante el job los hindcasts en línea (`refit_from_artifact_cached`, `refit_params_cached`) compiten por el mismo semáforo y pueden subir de latencia. Aceptable con ventana nocturna; documentar que un reentreno manual en horario laboral degrada el forecast. (Locks de proceso: ya documentado por el agente ML; no usar varios workers.)

### M8. Historial puede quedar en "en_cola" y `fin` poco fiable
- El seguidor (`#jobsSeguidos`) vive en memoria: si Node se reinicia con un job en curso y nadie consulta el job, la fila queda `en_cola` para siempre (el front la pinta "En cola").
- `cerrarHistorial` hace `fin = NOW()` en cada llamada (idempotente en estado pero pisa `fin` con la hora de la última consulta) en lugar de usar `job.fin` del ML.
- Fix: al arrancar/en cada tick del cron reconciliar filas `en_cola/corriendo` con `GET jobs/:id` (404 -> error "interrumpido"); usar `COALESCE(fin, $fin_ml)`.

---

## BAJO
- B1. `gmr_reentreno_cron.service.js:51`: la regex `/409|activo/i` nunca coincide con el mensaje real del ML ("Ya hay un reentrenamiento en curso...") -> un 409 sí se reintenta en el siguiente tick (comportamiento razonable, pero el comentario dice lo contrario). Además `esperarFinal` devuelve `null` en timeout y `procesarTenant` retorna "completado".
- B2. Cron: `getReentrenoConfig` en cada tick (cada 10 min) para TODOS los tenants dispara `ensureTables` (DDL) en bases que quizá no usan GMR o donde el usuario no puede crear tablas; cada fallo se loguea 144 veces/día por tenant. Fix: no crear tablas desde el cron (si no existen, tratar como `auto_activo=false`).
- B3. Sin control de rol: cualquier usuario autenticado con acceso a Demanda puede ejecutar run/rollback/config (igual que el resto del módulo; evaluar restringirlo a administradores dado que cambia el modelo servido).
- B4. `respuestaMl` (access/index.js): errores del ML 5xx, timeouts y caídas se mapean a HTTP 422; semánticamente debería ser 502/504 (el front solo lee `message`, no rompe).
- B5. `TenantRegistry.rollback` sin versión no comprueba que el directorio del destino exista (`model_registry.py:326-330`); si alguien borra la carpeta a mano, el status dice "versión X" y la inferencia cae silenciosamente al artefacto incluido (`resolve_champion_dir` devuelve None). Fix: validar `is_dir()` también en ese camino.
- B6. Front a11y: `role="tablist"` sin navegación con flechas ni `tabIndex` rotativo; los paneles ocultos usan `display:none` (correcto). El resto (labels, aria-live, tablas con caption/scope, reduced-motion, focus-visible) está bien.
- B7. Front: el selector de "Reentrenar" deshabilita el modelo 4 (correcto: no es reentrenable) pero entonces una corrida manual nunca lo re-evalúa; ver M-A3 abajo.
- B8. Dockerfile: `VOLUME /data/models_runtime` sin `-v` explícito crea un volumen anónimo; en despliegues que recrean el contenedor se pierden los champions. Documentar el volumen nombrado obligatorio.

### Nota A3 (medio-bajo) · id 4 no se refresca en corridas manuales
`execute` solo guarda métricas recientes de los ids ejecutados; el front manda solo [1,2,3] (modelo 4 deshabilitado) y el cron manda `config.modelos`. Tras una corrida manual, `current` (:657) no tiene métricas del 4 (nunca guardadas) y `mejor_modelo` del job/registry se calcula sin él, mientras `build_status` sí lo incluye vía `fallback_metrics` (otra ventana). Resultado: `job.mejor_modelo` puede diferir de `status.mejor_modelo`. Fix: evaluar siempre el id 4 (es solo lectura) en cada `execute`.

---

## Verificado y sin hallazgos (falsos positivos descartados)
- Path traversal: `tenant_id` se deriva de sha256 y además `TenantRegistry.__init__` exige alfanumérico (`model_registry.py:142`); `version` del rollback se busca primero en `entry["versions"]` antes de tocar disco (:333-335), `max_length=64`; `job_id` solo es clave de dict. OK.
- Escritura atómica: tmp en el mismo dir + `os.replace` para `registry.json`, `jobs.json` y versiones; el puntero champion se mueve después de publicar la carpeta; huérfanos podados. Locks por tenant (RLock) cubren read-modify-write. OK para un worker.
- Fuga en walk-forward del challenger: `walk_forward` recorta `train` a `<= origen` (`training/common/walkforward.py`), `climate_predictor` también; el challenger se reajusta por origen. Sin fuga (la fuga está solo en el champion, ver A2).
- Promoción: `mh < mc*(1-margen)` y sesgo `<= sc+1` implementada como el PLAN; mínimo de 6 puntos comunes.
- Hooks (2): sin `tenant_id` o sin registry/champion, `_artifact_dir` y `load_artifact` de sarimax devuelven exactamente el artefacto incluido; `forecast.py` solo añade `tenant_kw` si hay tenant; `artifact_fingerprint` usa la misma ruta; `resolve_champion_dir` nunca lanza. Claves de caché incluyen huella del artefacto. Comportamiento idéntico sin registry.
- Contrato (3) correcto en: nombres de campos y estados (`en_cola|corriendo|completado|error`, decisiones), envoltorio `{success,message,data}` que el provider desenvuelve, 409/404 pasan tal cual por `ML_PASSTHROUGH`, rollback modelo 4 -> 422 (ML) -> 422 (Node), rollback `version:"incluido"` aceptado por Joi y ML, `check` con timeout 120 s en Node (>= 60 s pedido) y sin timeout en axios, `status.job_activo` para retomar. Las dos rupturas reales son C1 y C2.
- Seguridad SQL (5): todas las queries nuevas usan parámetros (`$1..$6`), `limit` validado por Joi (1-200), `jobId` con `encodeURIComponent` y Joi max 100; sin interpolación de strings. XSS: `escapar()` en el HTML de Swal; el resto es JSX. Sin credenciales en docs/seed (`grep` limpio).
- Cron (4): ventana [hora, hora+60 min), tick de 10 min, un intento por día con reintento si falla de forma transitoria, `enCurso` anti-solape por tenant, `procesarTenant(...).catch` por tenant, init envuelto en try/catch en `loaders/index.js`. Un fallo no tumba el proceso. (Reinicio de Node dentro de la ventana puede repetir el intento del día; el ML lo cubre con 409 y su propio `check`.)
- Front (6): timers limpios en el `useEffect` de desmontaje (`detenerPolling`, `montado`), guardas `pollingId`, corte tras 4 errores, estados de carga/vacío/error con reintento, `aria-live`/`role=alert`/`progressbar`.

## Prioridad de corrección sugerida
1. C1, C2 (front/Node; minutos de trabajo, bloquean la entrega).
2. A1 (header `X-Database-Url` en `#callMlGet`).
3. A2 y A3 (decisión de producto: ranking solo sobre puntos fuera de muestra / id 4 siempre evaluado).
4. M2, M3, M4, M5 (robustez y fuga de host/usuario).
5. M1, M6, M8 y los bajos; documentar M7.

Tras corregir C1/C2/A1 conviene una prueba end-to-end real (front -> Node -> ML con BD local `gmr_smoke`) porque estos fallos de contrato no los detectaron los tests unitarios de cada repo.
