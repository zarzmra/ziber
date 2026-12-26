# Cierre de v0.5.7

`main` ya contiene todo el código y la documentación de v0.5.7. Faltan el tag, el release, los avisos en los releases anteriores y borrar la rama `rapids-cascade`.

## Con un botón (sin comandos)

El workflow [`close-v057`](https://github.com/zarzmra/ziber/actions/workflows/close-v057.yml) hace todo el cierre. Se lanza a mano, no con cada push, porque publica releases y borra una rama.

1. Abre el enlace con tu sesión de GitHub.
2. Pulsa **Run workflow** y deja la rama `main`.
3. Marca la casilla **Borrar rapids-cascade**. La rama tiene 7 commits que no están en `main` como commits, aunque su contenido ya se consolidó allí. Sin la casilla se hace todo lo demás, pero el job falla a propósito y la rama se conserva.
4. Pulsa el botón verde **Run workflow**.

**Ha salido bien si la última línea del log es** `LISTO: cierre v0.5.7 completo`. Cada paso imprime `OK:` si hizo algo o `SKIP:` si ya estaba hecho. Si falla, se puede volver a lanzar: no repite lo terminado.

El tag apunta al commit de `main` desde el que se lanza.

## Alternativa si Actions falla

El mismo cierre, desde un ordenador con `gh`. El resto de este documento es solo para ese caso.

### Requisitos

- [GitHub CLI](https://cli.github.com) con sesión iniciada: `gh auth status`. Si no la hay: `gh auth login`.
- Permiso mínimo, si usas un token propio en `GH_TOKEN`:
  - fine-grained: solo el repo `zarzmra/ziber`, **Contents: Read and write**;
  - clásico: `public_repo` (no hace falta `repo` completo).

### Orden

#### 1. Tag, release y avisos

```bash
bash <(gh api repos/zarzmra/ziber/contents/scripts/close_v057.sh -H "Accept: application/vnd.github.raw")
```

No necesita clonar el repo. Hace, en este orden:

1. Crea el release v0.5.7 y su tag sobre `main`, con el texto de [`RELEASE_NOTES_v057.md`](RELEASE_NOTES_v057.md). Se detiene si `main` ya no está en la versión 0.5.7.
2. Añade "Números parcialmente retirados en v0.5.7." al final de 17 releases anteriores, solo si no la tienen. No toca sus tags ni el resto del texto. v0.3.3 queda fuera porque sus cifras de falsos positivos se reproducen.
3. Vuelve a leerlo todo de GitHub.

**Ha salido bien solo si la última línea es** `LISTO: tag, release y avisos verificados`.

#### 2. Comprobar

```bash
gh release view v0.5.7 -R zarzmra/ziber
gh release view v0.5.5 -R zarzmra/ziber
gh api repos/zarzmra/ziber/git/ref/tags/v0.5.7 --jq .object.sha
```

El primero muestra el texto del release; el segundo termina con el aviso; el tercero da el commit etiquetado.

#### 3. Borrar `rapids-cascade`

**Solo después de confirmar los pasos 1 y 2.** Su contenido ya está en `main`.

```bash
CONFIRM_BRANCH=true bash <(gh api repos/zarzmra/ziber/contents/scripts/close_v057.sh -H "Accept: application/vnd.github.raw") --delete-branch
```

El script se niega si queda algo pendiente, si falta `CONFIRM_BRANCH=true` o si la rama cambió desde la revisión. Para recuperarla después:

```bash
gh api repos/zarzmra/ziber/git/refs -f ref=refs/heads/rapids-cascade -f sha=8a826249b383bedca4f5581fef9b9c6cc96a6fdd
```

### Si falla a la mitad

Repite el mismo comando: salta lo que ya está hecho y no duplica el aviso. Para ver qué falta sin cambiar nada, añade `--check` al final del comando del paso 1.

| Mensaje | Qué hacer |
|---|---|
| `gh no puede leer` | `gh auth login` y repetir |
| `HTTP 403` | al token le falta permiso de escritura; ver Requisitos |
| `HTTP 404` al crear o editar | la cuenta activa no tiene acceso de escritura; `gh auth status` |
| `HTTP 5xx` o corte de red | repetir el comando |
| `no es la versión 0.5.7` | crear el release a mano sobre el último commit con esa versión |

Para deshacer el release: `gh release delete v0.5.7 -R zarzmra/ziber --cleanup-tag`.
