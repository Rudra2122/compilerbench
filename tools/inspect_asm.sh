#!/usr/bin/env bash
# Did the compiler emit the vector instructions we think it did?
#   tools/inspect_asm.sh [build_dir]
# Disassembles each kernel symbol and counts packed float arithmetic:
#   AArch64: NEON on .4s lanes. Both syntaxes are matched:
#            GNU/Linux  "fmax v0.4s, v1.4s, v2.4s"
#            Apple      "fmax.4s v0, v1, v2"
#   x86-64 : packed SSE/AVX (addps, maxps, minps, vfmadd...ps)
# Loads/stores/moves are not counted. "scalar" must show zero packed
# instructions; otherwise the baseline is not scalar.
#
# Symbols come from the symbol table (nm), not from disassembly labels:
# on Mach-O the first function in a section is labelled "ltmp0" by
# llvm-objdump, which hid the first kernel of each object.
set -euo pipefail
B=${1:-kernels/build}
LIB="$B/libcb_kernels.a"
[ -f "$LIB" ] || { echo "build first: cmake -S kernels -B $B && cmake --build $B"; exit 1; }

if command -v llvm-objdump >/dev/null; then OD=llvm-objdump; else OD=objdump; fi
if command -v llvm-nm >/dev/null; then NM=llvm-nm; else NM=nm; fi
if "$OD" --version 2>&1 | grep -qiE 'llvm|apple'; then
  DIS() { "$OD" -d --no-show-raw-insn "--disassemble-symbols=$2" "$1"; }
else
  DIS() { "$OD" -d --no-show-raw-insn "--disassemble=$2" "$1"; }
fi

ARCH=$(uname -m)
if [[ "$ARCH" == "arm64" || "$ARCH" == "aarch64" ]]; then
  PAT='f(add|sub|mul|max|min|mla|fma|maxnm|minnm)(\.4s[[:space:]]|[[:space:]]+v[0-9]+\.4s)'
else
  PAT='(^|[[:space:]])v?(add|sub|mul|div|max|min)ps[[:space:]]|vfn?m(add|sub)[0-9]+ps'
fi

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
(cd "$TMP" && ar x "$OLDPWD/$LIB")

printf '%-34s %8s %14s\n' symbol insns packed_arith
for obj in "$TMP"/*.o; do
  # defined text symbols in namespace cb (Mach-O adds one leading underscore)
  syms=$("$NM" "$obj" 2>/dev/null | awk '$2 ~ /^[Tt]$/ {print $3}' | grep -E '^_{1,2}ZN2cb' | grep -E 'relu6|sgemv' || true)
  for s in $syms; do
    out=$(DIS "$obj" "$s" 2>/dev/null || true)
    n=$(printf '%s\n' "$out" | grep -cE '^[[:space:]]+[0-9a-f]+:' || true)
    v=$(printf '%s\n' "$out" | grep -E '^[[:space:]]+[0-9a-f]+:' | grep -cE "$PAT" || true)
    printf '%-34s %8d %14d\n' "$(printf '%s' "$s" | sed -E 's/^_{1,2}ZN2cb//')" "${n:-0}" "${v:-0}"
  done
done | sort
