#!/usr/bin/env bash
# Proves the Rust test groups of .github/workflows/ci.yml (the `packages:` of
# the `test` matrix) together run every test of `cargo test --workspace`, each
# exactly once: the sorted list of (test binary, test name) of the undivided
# command equals the sorted concatenation of the groups' lists, line for line.
# Run it from the repository root, after building the release library, with
# the same environment the tests use; it lists, it does not run.
#   scripts/check-test-groups.sh [extra cargo args, e.g. --offline]
set -euo pipefail
cd "$(dirname "$0")/.."
extra=("$@")
work=$(mktemp -d)

# One "<binary> :: <test>" line per test or doc-test cargo lists.
listing() {
  cargo test --profile ci "${extra[@]}" "$@" -- --list 2>&1 | python3 -c '
import re, sys
head = None
for line in sys.stdin:
    line = line.rstrip("\n")
    m = re.match(r"\s*(?:Running|Doc-tests) (.*)", line)
    if m:
        head = re.sub(r"-[0-9a-f]{16}\)", ")", m.group(1)) if line.lstrip().startswith("Running") else "doc-tests " + m.group(1)
        # older cargo puts a binary in `deps/`, newer in
        # `build/<package>/<hash>/out/`; the hash depends on the packages asked for
        head = re.sub(r"\(.*/build/([^/]+)/[0-9a-f]+/out/", r"(\1/", head)
        head = re.sub(r"\(.*/deps/", "(", head)
        continue
    m = re.match(r"(.+): (test|benchmark)$", line)
    if m and head:
        print(f"{head} :: {m.group(1)}")
' | sort
}

listing --workspace > "$work/all.txt"
: > "$work/groups.txt"
n=0
while IFS= read -r packages; do
  n=$((n + 1))
  # shellcheck disable=SC2086
  listing $packages > "$work/group$n.txt"
  echo "group $n ($packages): $(wc -l < "$work/group$n.txt") tests"
  cat "$work/group$n.txt" >> "$work/groups.txt"
done < <(sed -n 's/^ *packages: "\(.*\)"$/\1/p' .github/workflows/ci.yml)
sort "$work/groups.txt" -o "$work/groups.txt"
echo "undivided --workspace: $(wc -l < "$work/all.txt") tests; groups together: $(wc -l < "$work/groups.txt")"
[ -s "$work/all.txt" ] || { echo "::error::the undivided listing is empty" >&2; exit 1; }
if diff "$work/all.txt" "$work/groups.txt" > "$work/diff.txt"; then
  echo "ok: the groups run every test of the workspace exactly once ($work)"
else
  echo "::error::the groups differ from the undivided command:" >&2
  head -40 "$work/diff.txt" >&2
  exit 1
fi
