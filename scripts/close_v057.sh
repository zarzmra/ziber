#!/usr/bin/env bash
# Cierre de v0.5.7: tag + release, y aviso en los releases anteriores.
# Se puede repetir: cada paso comprueba si ya está hecho.
#
#   close_v057.sh                  tag, release y avisos
#   close_v057.sh --check          solo lectura: dice qué falta
#   close_v057.sh --delete-branch  borra rapids-cascade si todo lo demás está hecho
#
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
  return $n
}

publish() {
  local all sha notes t id body
  sha=$(gh api "$API/commits/main" --jq .sha)
  all=$(releases)
  if has "$all" "$TAG"; then
    echo "ya existe: release $TAG"
  else
    raw src/__init__.py "$sha" | grep -qF '__version__ = "0.5.7"' \
      || die "main ya no está en la versión 0.5.7; no se crea el tag"
    notes=$(raw docs/RELEASE_NOTES_v057.md "$sha")
    gh api -X POST "$API/releases" -f tag_name="$TAG" -f target_commitish="$sha" \
      -f name="$TITLE" -f body="$notes" -f make_latest=true --jq '"creado: \(.html_url)"'
  fi

  for t in $OLD; do
    id=$(gh api "$API/releases/tags/$t" --jq .id)
    body=$(gh api "$API/releases/$id" --jq '.body // ""')
    if grep -qF -- "$PHRASE" <<<"$body"; then
      echo "ya tiene el aviso: $t"
      continue
    fi
    printf '%s\n\n%s\n' "$body" "$PHRASE" \
      | gh api -X PATCH "$API/releases/$id" -F body=@- -f make_latest=false --silent
    echo "aviso añadido: $t"
  done
}

delete_branch() {
  local all sha
  pending || die "quedan pasos pendientes; la rama no se borra"
  all=$(branches)
  has "$all" "$BRANCH" || { echo "ya no existe: $BRANCH"; return; }
  sha=$(gh api "$API/branches/$BRANCH" --jq .commit.sha)
  [ "$sha" = "$BRANCH_SHA" ] || die "$BRANCH tiene commits nuevos ($sha); revísalos antes de borrarla"
  gh api -X DELETE "$API/git/refs/heads/$BRANCH" --silent
  echo "borrada: $BRANCH"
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
