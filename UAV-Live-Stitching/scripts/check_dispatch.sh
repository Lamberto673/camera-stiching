#!/usr/bin/env bash
# Validate the AVX2 runtime-dispatch build (CLAUDE.md A3) by inspecting the
# compiled code, not just the source:
#   1. In the final binary, ONLY gemm_v2 / gemm_v3 (and V3's OpenMP outlined
#      body) may contain AVX instructions (VEX mnemonics or ymm registers).
#      Anything else would crash on a CPU without AVX2 even with the runtime check.
#   2. gemm_v2 / gemm_v3 really contain 256-bit FMA (vectorization proof).
#   3. gemm_v0 / gemm_v1 contain no packed SSE math (-fno-tree-vectorize worked).
#   4. The AVX2 object files define no weak/COMDAT symbols: the linker could
#      otherwise pick their AVX2-compiled copy of an inline function for
#      baseline code (classic per-file -mavx2 pitfall).
# Usage: bash scripts/check_dispatch.sh [build_dir]     (default build-wsl or build)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-}"
if [ -z "$BUILD" ]; then
  if [ -d "$ROOT/build-wsl" ]; then BUILD="$ROOT/build-wsl"; else BUILD="$ROOT/build"; fi
fi
BIN="$BUILD/uav_stitch"; [ -f "$BIN.exe" ] && BIN="$BIN.exe"
[ -f "$BIN" ] || { echo "binary not found: $BIN (build first)"; exit 2; }
command -v objdump >/dev/null || { echo "objdump not found (binutils)"; exit 2; }

fail=0
DIS="$(mktemp)"; trap 'rm -f "$DIS"' EXIT
objdump -d -C --no-show-raw-insn "$BIN" > "$DIS"

# function name -> number of AVX instructions
avx_by_fn() {
  awk '
    /^[0-9a-f]+ <.*>:$/ { fn = $0; sub(/^[0-9a-f]+ </, "", fn); sub(/>:$/, "", fn); next }
    /^ +[0-9a-f]+:\t/ {
      split($0, f, "\t"); ins = f[2]; split(ins, w, " "); m = w[1]
      if (m ~ /^v/ || ins ~ /%[yz]mm/) cnt[fn]++
    }
    END { for (k in cnt) printf "%d\t%s\n", cnt[k], k }' "$DIS" | sort -k2
}

echo "== 1. Functions containing AVX instructions in $(basename "$BIN") =="
AVX="$(avx_by_fn)"
echo "$AVX" | sed 's/^/   /'
BAD="$(echo "$AVX" | grep -v -E 'gemm::gemm_v[23]\(' | grep -v '^$' || true)"
if [ -n "$BAD" ]; then
  echo "FAIL: AVX code outside the V2/V3 kernels:"; echo "$BAD" | sed 's/^/   /'; fail=1
else
  echo "PASS: AVX instructions only in gemm_v2 / gemm_v3"
fi

echo "== 2. V2/V3 are vectorized (256-bit FMA) =="
for k in gemm_v2 gemm_v3; do
  n=$(awk -v k="gemm::$k(" '
      /^[0-9a-f]+ <.*>:$/ { inside = index($0, k) > 0; next }
      inside && /vfmadd[0-9a-z]*ps.*%ymm/ { c++ } END { print c+0 }' "$DIS")
  if [ "$n" -gt 0 ]; then echo "PASS: $k has $n vfmadd...ps ymm instruction(s)"
  else echo "FAIL: $k has no 256-bit FMA"; fail=1; fi
done

echo "== 3. V0/V1 are scalar (no packed SSE/AVX math) =="
for k in gemm_v0 gemm_v1; do
  n=$(awk -v k="gemm::$k(" '
      /^[0-9a-f]+ <.*>:$/ { inside = index($0, k) > 0; next }
      inside && /\t(v?(mul|add|fmadd)[0-9a-z]*ps) / { c++ } END { print c+0 }' "$DIS")
  if [ "$n" -eq 0 ]; then echo "PASS: $k uses only scalar float math"
  else echo "FAIL: $k has $n packed float instruction(s)"; fail=1; fi
done

echo "== 4. No weak/COMDAT symbols defined in the AVX2 objects =="
for k in gemm_v2 gemm_v3; do
  OBJ="$(find "$BUILD" -name "$k.cpp.o*" -o -name "$k.cpp.obj" | head -1)"
  if [ -z "$OBJ" ]; then echo "SKIP: $k object not found"; continue; fi
  # Only weak CODE matters ('W'; 'V' objects such as DW.ref.__gxx_personality_v0
  # are data pointers for exception unwinding and contain no instructions).
  W="$(nm -C "$OBJ" | awk '$2 == "W" || $2 == "u"' || true)"
  if [ -z "$W" ]; then echo "PASS: $(basename "$OBJ") defines no weak symbols"
  else echo "FAIL: $(basename "$OBJ") defines weak symbols:"; echo "$W" | sed 's/^/   /'; fail=1; fi
done

echo
if [ $fail -eq 0 ]; then echo "DISPATCH CHECK PASSED"; else echo "DISPATCH CHECK FAILED"; fi
exit $fail
