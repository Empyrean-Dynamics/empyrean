#!/usr/bin/env bash
# The wrapper and command-line tests open libempyrean at run time. A library
# left over from an earlier, unoptimised or older build, sitting beside a test
# binary, is found before the one the job built (see the lookup order in
# empyrean-sys). This script makes that impossible to miss:
#
#   record <lib> <stamp>        right after the job builds the release
#                               library: it must exist and be the stripped
#                               release artefact; its digest goes in <stamp>.
#   verify <lib> <stamp> <cli>  before and after the tests: EMPYREAN_LIB must
#                               name <lib>, <lib> must still match <stamp>, and
#                               the command-line binary <cli>, started as the
#                               tests start it, must open exactly <lib> and no
#                               other copy of libempyrean.
set -euo pipefail

die() { echo "::error::$*" >&2; exit 1; }

digest() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

real() { python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$1"; }

# The libempyrean files a process opened, one path per line, from the loader's
# own trace of a run of the command line given as arguments.
loaded() {
  local trace
  trace=$(mktemp)
  case "$(uname -s)" in
    Linux) LD_DEBUG=files "$@" >/dev/null 2>"$trace" || true
           sed -n 's/.*file=\([^ ]*libempyrean[^ ]*\) *\[[0-9]*\];.*generating link map.*/\1/p' "$trace" ;;
    Darwin) DYLD_PRINT_LIBRARIES=1 "$@" >/dev/null 2>"$trace" || true
            sed -n 's/^dyld\[[0-9]*\]: <[0-9A-F-]*> \(.*libempyrean[^ ]*\)$/\1/p' "$trace" ;;
    *) rm -f "$trace"; die "no loader trace known for $(uname -s)" ;;
  esac
  rm -f "$trace"
}

mode=${1:-}
case "$mode" in
  record)
    lib=${2:?library}; stamp=${3:?stamp file}
    [ -f "$lib" ] || die "the release library the job just built is missing: $lib"
    if [ "$(uname -s)" = Linux ]; then
      file "$lib" | grep -q ', stripped' || die "$lib is not the stripped release library (a debug or profile build?)"
    fi
    printf '%s  %s\n' "$(digest "$lib")" "$(real "$lib")" > "$stamp"
    echo "recorded $(cat "$stamp")"
    ;;
  verify)
    lib=${2:?library}; stamp=${3:?stamp file}; cli=${4:?command-line binary}
    [ -f "$stamp" ] || die "no record of the library the job built ($stamp)"
    [ -f "$lib" ] || die "the library the job built is gone: $lib"
    want=$(cut -d' ' -f1 "$stamp"); have=$(digest "$lib")
    [ "$want" = "$have" ] || die "$lib changed since the job built it ($want, now $have)"
    [ -n "${EMPYREAN_LIB:-}" ] || die "EMPYREAN_LIB is unset: tests would open whichever libempyrean lies beside them"
    [ "$(real "$EMPYREAN_LIB")" = "$(real "$lib")" ] || die "EMPYREAN_LIB names $EMPYREAN_LIB, not the library the job built ($lib)"
    [ -x "$cli" ] || die "no command-line binary at $cli"
    opened=$(loaded "$cli" version | sort -u)
    [ -n "$opened" ] || die "the loader trace of '$cli version' shows no libempyrean opened"
    while IFS= read -r path; do
      [ "$(real "$path")" = "$(real "$lib")" ] || die "the command line opened $path, not the library the job built ($lib)"
    done <<< "$opened"
    echo "ok: the command line opens only $(real "$lib") ($have)"
    ;;
  *) die "usage: $0 record <lib> <stamp> | verify <lib> <stamp> <cli>" ;;
esac
