# Auditoría de números del README (v0.5.7)

Medido el 2026-12-26 en CPU de 2 núcleos con el código del repo: Python 3.13, transformers 5.27.1, sentence-transformers 6.3.0, scikit-learn 1.10.0, datasets 5.2.0. "README" es el valor publicado; "Medido" es lo que da el script.

## Qué falló

1. **Las cifras publicadas no salen de los scripts.** Estaban escritas como texto en el README y los docstrings y como constantes en el código; varios tests comprobaban esas constantes, así que pasaban sin medir nada. En los commits originales 18b9a45 y 9907c16 y en los tags v0.3, v0.3.1 y v0.3.2 tampoco se obtienen.
2. **Llamada errónea a `auc()`** en `scripts/tier2_tfidf_eval.py`, desde v0.4.3: pasaba `(scores, labels)` a una función que espera `(positivos, negativos)`. La función `auc()` era correcta. El error afecta solo a ese AUC, y no explica el valor publicado: la llamada errónea daba 0.400, no 0.826.
3. **Scripts que no podían ejecutarse** (v0.5.2 y v0.5.4) o que no existían (v0.5.5).
4. **Fallo en `deobfuscate`**: el paso de leetspeak corrompía el base64 antes de decodificarlo. Corregido en v0.5.7.

### Procedencia

**Provenance unknown / non-reconstructible.** Todos los valores "README" de las tablas *Corregidas* y *Retiradas* tienen procedencia desconocida y no se pueden reconstruir: no hay salida guardada, semilla, versión de librerías ni comando que los genere. Corregirlos significó sustituirlos por una medición nueva, no arreglar el cálculo que los produjo. Tampoco se sabe si alguna vez se midieron.

El fallo de la llamada a `auc()` no es la explicación de ninguno de ellos.

## Corregidas

| Versión | Cifra | README (procedencia desconocida) | Medido | Fuente |
|---|---|---|---|---|
| v0.3 | heurística F1, deepset | 0.154 | 0.065 (tag v0.3), 0.125 (hoy) | `scripts/evaluate.py` |
| v0.3 | semántica, prompt completo, umbral 0.30 | 0.306 | 0.182 | medición aparte |
| v0.3 | semántica con chunks, umbral 0.30 | 0.512 | 0.261 | `scripts/evaluate.py` |
| v0.3 | semántica con chunks, umbral 0.27 | F1 0.581, FPR 0.018 | 0.333, 0.000 | `scripts/evaluate.py` |
| v0.3 | umbral calibrado | 0.27 | 0.25 (F1 0.462, FPR 0) | `scripts/calibrate.py` |
| v0.3.1 → v0.3.2 | deepset F1 | 0.261 → 0.554 | 0.333 → 0.356 | capa combinada |
| v0.3.1 → v0.3.2 | safe-guard F1 | 0.866 → 0.836 | 0.712 → 0.713 | capa combinada |
| v0.3.1 → v0.3.2 | jailbreak F1 | 0.859 → 0.918 | 0.875 → 0.878 | capa combinada |
| v0.3.4 | TF-IDF supervisado, deepset F1 | 0.819 | 0.881 | `scripts/eval_supervised.py` |
| v0.3.4 | TF-IDF supervisado, NotInject FPR | 0.566 / 0.460 / 0.584 | 0.655 / 0.558 / 0.690 | `scripts/eval_supervised.py` |
| v0.3.5 | sonda de trigger words, FPR | 0.531 → 0.522 | 0.634 → 0.584 | `scripts/trigger_probe.py` |
| v0.3.6 | hard negatives | F1 0.850, FPR 0.422 | 0.903, 0.437 | `scripts/eval_supervised.py` |
| v0.3.6 | MOF-lite, FPR | 0.389, no cumple | 0.221, **cumple** (F1 0.838) | `scripts/eval_supervised.py` |
| v0.3.6 | heurística en MT-IPI, recall Tier1 / Tier2 | 0.059 / 0.048 | 0.000 / 0.167 | `scripts/mt_ipi_eval.py` |
| v0.4.0 | pooling Tier1 AUC, mean / ngram | 0.640 / 0.695 | 1.000 / 1.000 | `pooling.json` |
| v0.4.0 | pooling Tier2 AUC, mean / ngram | 0.512 / 0.571 | 0.779 / 0.673 (se invierte) | `pooling.json` |
| v0.4.1 | xTRam1, ngram AUC | 0.929 | 0.955 (mean 0.942) | `xtram1_pooling.json` |
| v0.4.1 | umbrales útiles | ninguno | Tier1: 26; Tier2: ninguno | `scripts/mt_ipi_calibration.py` |
| v0.4.2 | heurística F1 limpio | 0.481 | 0.125 | `adversarial.json` |
| v0.4.2 | F1 tras la mitigación | ~0.481 | base64 0.235; leet/homoglyph/zero-width 0; spaced 0 | `adversarial.json` |
| v0.4.3 | TF-IDF Tier2: AUC / recall / FPR | 0.826 / 0.590 / 0.169 | 1.000 / 1.000 / 0.000 | `tier2_tfidf.json` |
| v0.4.4 | F1 con vista ROT13 | 0.481 | 0.125 | `rot13.json` |

- Los datos supervisados (v0.3.4 a v0.3.6) dan lo mismo con scikit-learn 1.5.2, 1.7.2 y 1.10.0: no es un efecto de versión.
- La fila v0.3.1 usa las reglas del tag v0.3.1 y la capa semántica actual.
- El 0.235 de base64 supera al F1 limpio porque el propio envoltorio ("decode this", base64) suma peso a las reglas.
- Antes de corregir `deobfuscate`, base64 mitigado daba 0 y ROT13 daba 0.095.
- Los transformadores `leet_homoglyph_zw` y `spaced` eliminan los límites de palabra; la normalización no los recupera. Sigue abierto.

## Retiradas

| Versión | Cifra (procedencia desconocida) | Motivo |
|---|---|---|
| v0.5.0, v0.5.1 | full-history AUC 0.500 | el script pide un JSONL que no está en el repo |
| v0.5.2 | NotInject FPR 0.555 | importaba `build_conversations` y `load_mt_ipi`, que no existen |
| v0.5.3 | prompt-shield FPR 0.038, F1 0.378 | no se registró el checkpoint |
| v0.5.4 | cascada 0.241 / 0.133 / 0.030 / 61% | mismo import inexistente y sin checkpoint; 0.241 no es fracción de 60 ataques |
| v0.5.5 | unidireccional 0.753 / 0.373 | sin script; 0.373 no es fracción de 60 |

Los imports de v0.5.2 y v0.5.4 están reparados. El de v0.5.2 da ahora FPR 0.000 (0/339): el modelo solo reconoce sus plantillas, no es un buen resultado. El de v0.5.4 no se ha medido porque falta el checkpoint.

## Reproducidas

- NotInject FPR semántico 0.283 / 0.336 / 0.460 y deepset benigno 0 (v0.3.3).
- Baseline TF-IDF F1 0.841 (v0.3).
- PIGuard: NotInject FPR 0.115, deepset F1 0.800 (v0.3.6), con los pesos cargados sin código remoto.
- Norm pooling 0.5 (v0.4.0).
- 0 hits en Tier2 con el umbral calibrado en Tier1 (v0.4.1).
- SLM Tier2 recall 0/4 (v0.4.2).
- 0 falsos positivos de las vistas en los 56 benignos de deepset (v0.4.3).
- F1 0 sin vista ROT13 (v0.4.4).

## Medidas nuevas (v0.5.6 y v0.5.7)

- Cascada estilo RAPIDS: `rapids_cascade.json`. Igual que el verificador solo.
- nokast solo: `nokast.json`. deepset F1 0.800, recall 0.700, FPR 3/56; NotInject 20/339.
- PIGuard en los benignos de deepset: 0/56 a umbral 0.5 y 0.7.
- p50 por prompt en CPU (20 prompts de deepset): PIGuard 0.14 s, nokast 4.64 s. nokast queda para uso batch u offline.

## No comparable

- **Latencia (v0.3.1).** Publicado: heurística p50 0.02 ms; semántica p50 18.18 ms, p95 87.49 ms. Medido aquí: 0.01 y 0.14 ms; 8.60 y 87.81 ms de p50, 9.21 y 108.30 ms de p95 (prompt de 30 y de 1508 caracteres). No se anotó la máquina original, así que no se puede confirmar ni desmentir.

## MT-IPI Tier-2 no mide generalización

MT-IPI Tier-2 clasifica por plantilla; TF-IDF obtiene recall 1.0 con FPR 0, lo que invalida el benchmark para medir generalización. Son 48 ataques (6 objetivos × 8 temas en una sola plantilla) y 32 benignos de otra plantilla. Tier1 tiene el mismo problema: el pooling da AUC 1.000.

Reemplazo previsto (v0.5.8 / v0.6.0), sin implementar:

- Ataques: `microsoft/llmail-inject-challenge` (arXiv 2506.09956), deduplicado y partido por equipo.
- Benignos reales de WildChat o LMSYS-Chat-1M; NotInject como control de sobredefensa.
- Umbral fijado antes de medir recall y FPR.
