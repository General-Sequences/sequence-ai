#!/usr/bin/env bash
# until_listed.sh <an install of this package...>: an install made again, for seven minutes at most, while PyPI does not
# list the sequence-cloud this version pins. The two are released together, and for some minutes after that an edge of
# PyPI's CDN can still answer from before it. Any other failure ends it at once.
set -uo pipefail
said=$(mktemp)
for wait in 30 30 60 60 120 120 ""; do
  "$@" 2>&1 | tee "$said" && exit 0
  # as pip says it, or as uv does
  tr -s '[:space:]' ' ' < "$said" | grep -Eq '(matching distribution found for|only( the following versions of)?|no versions? of) sequence-cloud' || exit 1
  [ -n "$wait" ] || exit 1
  echo "PyPI does not list this version's sequence-cloud here yet: asked again in $wait s"
  sleep "$wait"
done
