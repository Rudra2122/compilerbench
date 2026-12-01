#!/usr/bin/env bash
# Did the compiler emit the vector instructions we think it did?
#   tools/inspect_asm.sh [build_dir]
# Disassembles each kernel symbol and counts vector instructions:
#   AArch64: NEON on .4s lanes (fadd/fmax/fmin/fmla vN.4s, ld1/ldr q)
#   x86-64 : packed SSE/AVX (addps, maxps, minps, vfmadd...ps, ymm)
# "scalar" must show zero packed instructions; otherwise the baseline is not scalar.
set -euo pipefail
B=${1:-kernels/build}
LIB="$B/libcb_kernels.a"
[ -f "$LIB" ] || { echo "build first: cmake -S kernels -B $B && cmake --build $B"; exit 1; }
if command -v llvm-objdump >/dev/null; then OD="llvm-objdump -d --no-show-raw-insn"; else OD="objdump -d --no-show-raw-insn -C"; fi
ARCH=$(uname -m)
if [[ "$ARCH" == "arm64" || "$ARCH" == "aarch64" ]]; then
  # packed float arithmetic on 4 lanes (loads/moves are not counted)
  PAT='f(add|sub|mul|max|min|mla|fma|maxnm|minnm)[[:space:]]+v[0-9]+\.4s'
else
  # packed (ps) float arithmetic; movaps/movups register traffic is not counted
  PAT='(^|[[:space:]])v?(add|sub|mul|div|max|min)ps[[:space:]]|vfn?m(add|sub)[0-9]+ps'
fi
TMP=$(mktemp -d); (cd "$TMP" && ar x "$OLDPWD/$LIB")
printf '%-34s %8s %14s\n' symbol insns packed_arith
for obj in "$TMP"/*.o; do
  $OD "$obj" | awk '/^[0-9a-f]+ <.*>:$/{sym=$2} /^ +[0-9a-f]+:/{print sym"\t"$0}' |
  awk -F'\t' -v pat="$PAT" '{n[$1]++; if ($0 ~ pat) v[$1]++} END {for (s in n) printf "%-34s %8d %14d\n", s, n[s], v[s]+0}' |
  grep -E '^<?_ZN2cb' | grep -E 'relu6|sgemv' | sed 's/<_ZN2cb//; s/>://' | sort
done
rm -rf "$TMP"
