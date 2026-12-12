#!/usr/bin/env bash
# Run this suite against the plugin in ../empyrean.
#
# `claude plugin eval` reads cases only from inside the plugin root, and the
# suite lives outside plugins/empyrean so that the folder submitted to the
# plugin directory holds only the skill, its manifest, its icon and its README
# (the directory refuses scripts and data files from most publishers). This
# copies the plugin to a temporary folder, places the suite in it as evals/,
# runs the harness there and writes the results to results/<UTC timestamp>/
# beside this script, unless an --output-dir is given. Every argument passes
# through to `claude plugin eval`.
set -euo pipefail
shopt -s dotglob nullglob

suite="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
plugin="$(cd "$suite/../empyrean" && pwd)"
work="$(mktemp -d)"
out=""
cleanup() {
  rm -rf "$work"
  # A run that wrote nothing (no case matched, or an early failure) leaves no
  # empty results folder behind.
  if [ -n "$out" ]; then
    rmdir "$out" 2>/dev/null || true
    rmdir "$suite/results" 2>/dev/null || true
  fi
}
trap cleanup EXIT

cp -R "$plugin" "$work/empyrean"
mkdir "$work/empyrean/evals"
for entry in "$suite"/*; do
  case "$(basename "$entry")" in
    run.sh | results) ;;
    *) cp -R "$entry" "$work/empyrean/evals/" ;;
  esac
done

for arg in "$@"; do
  case "$arg" in
    --output-dir | --output-dir=*)
      claude plugin eval "$work/empyrean" "$@"
      exit 0
      ;;
  esac
done
out="$suite/results/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out"
claude plugin eval "$work/empyrean" --output-dir "$out" "$@"
