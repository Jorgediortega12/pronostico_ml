# MPM: auditoría crítica contra datos reales y mejoras (2026-12-08, sesión nocturna)

## Pedido del usuario
"Revises todo con ojo crítico, compares el rendimiento de MPM vs datos reales, verifiques también los modelos...
tienes permiso de todo para llevar este sistema a lo mejor". Sesión nocturna: no preguntar nada.

## Límites
- Bases en SOLO LECTURA. No imprimir ni guardar credenciales. No desplegar. Sin force-push.
- No tocar `.env` ni `afinia2.backup`. No cambiar el contrato de `/v1/mpm/*`.
- Commit y push solo al final, a `develop`, tras revisión.

## Entorno
- Repo `gmr_en_sphere` (rama develop). Código: `api/services/mpm.py`, `api/services/mpm_legacy/`,
  `training/mpm_climate/`. Antecedentes: `docs/work/13_mpm_clima/{PLAN,RESUMEN}.md`.
- Postgres temporal con el respaldo real: 127.0.0.1:55432, base `afinia`, usuario `postgres`, clave `x`
  (solo lectura). Para clima: POSTGRES_HOST2=127.0.0.1 POSTGRES_PORT2=55432 POSTGRES_DATABASE2=afinia
  POSTGRES_USER2=postgres POSTGRES_PASSWORD2=x.
- Demanda que lee MPM: `PRONOSTICO_demands` (kWh/día, `file_type` txf definitivo / tx2 provisional).
- Demanda operativa horaria: `actualizaciondatos` (ucp Bolivar, CordobaSucre, Planeta; p1..p24).
- Clima: `datos_clima`. `demand_split_config`: corte 2026-09-01.
- Intérprete: `python`. Temporales: `C:/Users/samue/AppData/Local/Temp/claude/s/204368718236/scratchpad/auditoria/`.

## Fases
1. Auditoría (dos agentes en paralelo, sin editar código del producto):
   - A. Calidad de datos.
   - B. Rendimiento de los 4 métodos contra demanda real y referencias simples, medido por fuera de
     `training/mpm_climate/backtest.py`.
2. Mejoras que la evidencia respalde. Ajustar con 2022-2024 y validar en 2025-2026 (no usado para elegir).
3. Revisión multiángulo + regresión, correcciones.
4. Gráficas, RESUMEN.md, commit y push.

## Criterio de terminado
Cada mejora gana fuera de muestra al estado actual (`6536a39`) en error del total del mes y MAPE diario, o no
entra. Se reporta lo que no mejoró.

## Progreso
- [x] Fase 1 · [x] Fase 2 · [x] Fase 3 (ronda 1 sin críticos ni altos; menores corregidos) · [x] Fase 4

## Hallazgos fase 1A (datos), reportados por el auditor
1. `actualizaciondatos` va 5 días por delante; (Bolivar+CordobaSucre+Planeta)×1000×mediana de la razón de 14 días
   estima la demanda con MAPE 1,4-1,8 %.
2. El salto de sep-2026 (-26 %) solo está en `PRONOSTICO_demands`; la carga física no cambió.
3. Clima de relleno entra al pronóstico (28-nov parcial; 29-nov a 5-dic repetido se publica y llega al método 1).
4. Oct-dic 2020: fechas con dos filas txf sin desempate. 2018-2020 ruidoso: no entrenar con datos < 2021.
5. Excel: con split < 100 % descontaría predicciones posteriores al corte (latente).
6. Festivos correctos; Semana Santa y fin de año no justifican tratamiento nuevo.
Aviso: los coeficientes actuales usan datos hasta 2026-05-03; para validar 2025-2026 hay que reajustar con 2022-2024.

## Hallazgos fase 1B (rendimiento; CSV B_*.csv en esta carpeta)
- 2024-2026 sin sep-26, sin temperatura futura (MAPE/total): MPM2 3,99/1,39; regresión 4,00/1,31. Empate.
- Con temperatura observada: MPM2 2,30/0,81. La temperatura futura es la mayor palanca.
- Método 4: total ignora lo observado (2,15 vs 1,51). Método 1: sábados en cero.
- Banda caluroso-fresco no es intervalo (47-57 % de cobertura).

## Decisiones fase 2 (agente implementador)
Corregir métodos 4 y 1, duplicados, clima de relleno, total con división en el Excel, días operativos adelantados
(con guardas) y días especiales solo si ganan.
No se hace: banda empírica (necesita interfaz), quitar métodos 1/4 del promedio del Excel (decisión de producto),
vida media de 10 días / mezcla con regresión (no ganan).
Sphere: parche del total en `side-session-notes/local_bafe01c0-…/mpm-total-division-mercado.patch`; subir a una rama
propia desde origin/main (no a main) tras la revisión.
