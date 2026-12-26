# Auditoría de números del README desde v0.4.0

Medido el 2026-12-26 en CPU (transformers 5.27.1, sentence-transformers 6.3.0, scikit-learn 1.10.0, datasets 5.2.0).

## No se reproducen

| Versión | README | Medido | Nota |
|---|---|---|---|
| v0.4.0 | mean AUC T1 0.640, T2 0.512 | 1.000, 0.779 | |
| v0.4.0 | ngram AUC T1 0.695, T2 0.571 | 1.000, 0.673 | en T2 ngram queda debajo de mean: la conclusión se invierte |
| v0.4.1 | xTRam1 ngram AUC 0.929 | 0.955 | mean 0.942 |
| v0.4.1 | sin umbral útil en ningún tier | T1 tiene 26 umbrales útiles; T2 ninguno | |
| v0.4.2 | heurística F1 0.481, 0 ofuscado, mitigación restaura | 0.125, 0, 0 | la mitigación no restaura nada |
| v0.4.3 | Tier2 TF-IDF AUC 0.826, recall 0.590, FPR 0.169 | 1.000, 1.000, 0.000 | tras corregir `auc()` |
| v0.4.4 | ROT13 con vista F1 0.481 | 0.095 | sin vista 0: sí coincide |

Con el código de los commits 18b9a45 y 9907c16 y las librerías actuales, el F1 limpio también da 0.125, y la heurística en MT-IPI da 0.000 / 0.167 (README: 0.059 / 0.048, que ni siquiera son fracciones de 48).

## No se pueden reproducir

| Versión | Número | Motivo |
|---|---|---|
| v0.5.0 / v0.5.1 | full-history AUC 0.500 | el script pide un JSONL que no está en el repo |
| v0.5.2 | NotInject FPR 0.555 | importa `build_conversations` y `load_mt_ipi`, que no existen |
| v0.5.3 | prompt-shield FPR 0.038, F1 0.378 | no se registró qué checkpoint |
| v0.5.4 | cascada 0.241 / 0.133 / 0.030 / 61% | mismo import inexistente; 0.241 no es fracción de 60 |
| v0.5.5 | unidireccional 0.753 / 0.373 | no hay script; 0.373 no es fracción de 60 |

`src/cascade.py`, `scripts/evidence_ledger.py` y sus tests fijan varios de estos valores como constantes: los tests pasan sin medir nada.

## Sí coinciden

- SLM Tier2 recall 0/4 (v0.4.2).
- 0 hits en Tier2 con el umbral calibrado en Tier1 (v0.4.1).
- 0 falsos positivos de las tres vistas en benignos de deepset (v0.4.2).
- Fuera del rango pedido: FPR NotInject semántico 0.283 / 0.336 / 0.460, TF-IDF F1 0.841, PIGuard 0.115 / 0.800.

## Fallos de código encontrados (sin corregir)

- `deobfuscate` aplica leetspeak antes de decodificar base64 y corrompe el token.
- Los transformadores `leet_homoglyph_zw` y `spaced` eliminan los límites de palabra; la normalización no los recupera y las reglas no coinciden.

## Antes de v0.4.0 (revisión parcial)

El F1 heurístico (0.154 a 0.554) da hoy 0.125 en deepset test. Los clasificadores supervisados también difieren (p. ej. MOF-lite cumple el criterio hoy), posiblemente por versiones de librería.

## Tier-2: MT-IPI no mide generalización

Son 48 ataques (6 objetivos en 8 temas dentro de una sola plantilla) y 32 benignos de otra plantilla. Cualquier modelo léxico los separa. No debe usarse para comparar verificadores ni como evidencia de detección.

Propuesta de reemplazo, sin implementar:

- Ataques: `microsoft/llmail-inject-challenge` (correos escritos por participantes de un reto adaptativo, arXiv 2506.09956), deduplicado y partido por equipo.
- Benignos: correos o documentos reales que contengan peticiones legítimas, de una fuente distinta a los ataques y aún por elegir; NotInject como control de sobredefensa.
- Reportar recall y FPR a umbral fijado antes de medir.
