#!/usr/bin/env bash
# Cierre de v0.5.7: tag + release, y aviso en los releases anteriores.
# Se puede repetir: cada paso comprueba si ya está hecho.
#
#   close_v057.sh                  tag, release y avisos
#   close_v057.sh --check          solo lectura: dice qué falta
#   close_v057.sh --delete-branch  borra rapids-cascade si todo lo demás está hecho
#                                  (con CONFIRM_BRANCH=true si tiene commits fuera de main)
#
# TARGET_SHA fija el commit que se etiqueta; por defecto, el último de main.
# Pasos y solución de fallos: docs/MANUAL_STEPS_v057.md
set -euo pipefail

REPO=${REPO:-zarzmra/ziber}
API=repos/$REPO
TAG=v0.5.7
TITLE='v0.5.7: auditoría de números'
PHRASE='Números parcialmente retirados en v0.5.7.'
BRANCH=rapids-cascade
BRANCH_SHA=8a826249b383bedca4f5581fef9b9c6cc96a6fdd
# v0.3.3 no está: sus cifras de falsos positivos se reproducen.
OLD='v0.3 v0.3.1 v0.3.2 v0.3.4 v0.3.5 v0.3.6 v0.4.0 v0.4.1 v0.4.2 v0.4.3 v0.4.4
     v0.5.0 v0.5.1 v0.5.2 v0.5.3 v0.5.4 v0.5.5'

die() { echo "ERROR: $*" >&2; exit 1; }
raw() { gh api -H 'Accept: application/vnd.github.raw' "$API/contents/$1?ref=$2"; }

# Lista completa: distingue "no existe" de "falló la consulta".
releases() { gh api --paginate "$API/releases" --jq '.[].tag_name'; }
branches() { gh api --paginate "$API/branches" --jq '.[].name'; }
has() { grep -qxF -- "$2" <<<"$1"; }

pending() {
  local all n=0 t body
  all=$(releases)
  has "$all" "$TAG" || { echo "falta: release $TAG"; n=1; }
  for t in $OLD; do
    body=$(gh api "$API/releases/tags/$t" --jq '.body // ""')
    grep -qF -- "$PHRASE" <<<"$body" || { echo "falta: aviso en $t"; n=1; }
  done
  gh api "$API/git/ref/tags/$TAG" --silent 2>/dev/null || { echo "falta: tag $TAG"; n=1; }
  return $n
}

publish() {
  local all sha notes t id body
  sha=${TARGET_SHA:-$(gh api "$API/commits/main" --jq .sha)}
  all=$(releases)
  if has "$all" "$TAG"; then
    echo "SKIP: tag y release $TAG ya existen"
  else
    raw src/__init__.py "$sha" | grep -qF '__version__ = "0.5.7"' \
      || die "el commit $sha no es la versión 0.5.7; no se crea el tag"
    notes=$(raw docs/RELEASE_NOTES_v057.md "$sha")
    gh api -X POST "$API/releases" -f tag_name="$TAG" -f target_commitish="$sha" \
      -f name="$TITLE" -f body="$notes" -f make_latest=true --silent
    echo "OK: tag y release $TAG en $sha"
  fi

  for t in $OLD; do
    id=$(gh api "$API/releases/tags/$t" --jq .id)
    body=$(gh api "$API/releases/$id" --jq '.body // ""')
    if grep -qF -- "$PHRASE" <<<"$body"; then
      echo "SKIP: aviso en $t"
      continue
    fi
    printf '%s\n\n%s\n' "$body" "$PHRASE" \
      | gh api -X PATCH "$API/releases/$id" -F body=@- -f make_latest=false --silent
    echo "OK: aviso en $t"
  done
}

delete_branch() {
  local all sha ahead
  pending || die "quedan pasos pendientes; la rama no se borra"
  all=$(branches)
  has "$all" "$BRANCH" || { echo "SKIP: rama $BRANCH ya no existe"; return; }
  sha=$(gh api "$API/branches/$BRANCH" --jq .commit.sha)
  [ "$sha" = "$BRANCH_SHA" ] || die "$BRANCH tiene commits nuevos ($sha); revísalos antes de borrarla"
  ahead=$(gh api "$API/compare/main...$BRANCH" --jq .ahead_by)
  if [ "$ahead" != 0 ] && [ "${CONFIRM_BRANCH:-}" != true ]; then
    die "$BRANCH tiene $ahead commits fuera de main; no se borra sin confirmación"
  fi
  gh api -X DELETE "$API/git/refs/heads/$BRANCH" --silent
  all=$(branches)
  has "$all" "$BRANCH" && die "$BRANCH sigue existiendo"
  echo "OK: rama $BRANCH borrada"
}

main() {
  command -v gh >/dev/null || die "falta GitHub CLI: https://cli.github.com"
  gh api "$API" --silent || die "gh no puede leer $REPO; ejecuta: gh auth login"
  case "${1:-}" in
    '') publish; pending && echo "LISTO: tag, release y avisos verificados" ;;
    --check) pending && echo "LISTO: tag, release y avisos verificados" ;;
    --delete-branch) delete_branch ;;
    *) die "opción desconocida: $1" ;;
  esac
}

main "$@"
