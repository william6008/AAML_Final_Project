#!/usr/bin/env bash
# rtl-loop P2 for O1: build tools/ew_exhaustive.cc against the patched TFLM
# copy, run it on the dumped node parameters, then run mutants of aaml_ew.h,
# each of which must make the checker FAIL.
# Usage (from x86_sw/, after `make GEMM_EMULATE=1`):
#   ./build-gemm-emulate/main --ew-dump build-gemm-emulate/ew_params.txt
#   tools/run_ew_verify.sh build-gemm-emulate/ew_params.txt
set -u
PARAMS=${1:?params file}
SRC=build-gemm-emulate/src
HDR=../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/aaml_ew.h
OUT=${OUT:-build-gemm-emulate/ew_verify}
mkdir -p "$OUT"
CXXFLAGS="-O2 -std=c++17 -I$SRC -I$SRC/third_party/gemmlowp -I$SRC/third_party/flatbuffers/include -I$SRC/third_party/ruy"

build() {  # $1 = output binary, $2 = extra include dir placed first (or empty)
  local inc=""
  [ -n "$2" ] && inc="-I$2"
  g++ $inc $CXXFLAGS tools/ew_exhaustive.cc $SRC/tensorflow/lite/kernels/internal/quantization_util.cc -o "$1"
}

echo "== golden run (current aaml_ew.h from Platform/sw/tflm_patches)"
mkdir -p "$OUT/golden/tensorflow/lite/micro/kernels"
cp "$HDR" "$OUT/golden/tensorflow/lite/micro/kernels/aaml_ew.h"
build "$OUT/ew_exhaustive" "$OUT/golden" || exit 2
"$OUT/ew_exhaustive" "$PARAMS" | tail -n 1
golden=${PIPESTATUS[0]}
RANDOM_ITERS=${RANDOM_ITERS:-400}
"$OUT/ew_exhaustive" --random "$RANDOM_ITERS" | tail -n 1
[ ${PIPESTATUS[0]} -eq 0 ] || golden=1

# name|python replace (old -> new) applied once to aaml_ew.h
MUTANTS=(
  "M1 rounding nudge 2^30 -> 2^29|(static_cast<int64_t>(1) << 30)|(static_cast<int64_t>(1) << 29)"
  "M2 POT threshold ignores sign|half + (x < 0 ? 1 : 0)|half"
  "M3 SUB uses ADD|subtract ? a - b : a + b|subtract ? a + b : a - b"
  "M4 MEAN sum off by one|for (int c = 0; c < inner; ++c) sum += p[c];|for (int c = 1; c < inner; ++c) sum += p[c];"
  "M5 row-broadcast stride|case kRow: row_stride = 1; col_stride = 0; break;|case kRow: row_stride = 0; col_stride = 0; break;"
  "M6 LUT built with wrong constant|const int8_t k = d2[0];|const int8_t k = d2[0] + 1;"
  "M7 clamp upper bound|v = v > act_max ? act_max : v;|v = v > act_max - 1 ? act_max - 1 : v;"
  "M8 MUL ignores input2 offset|return rq.Apply((o1 + x) * (o2 + y));|return rq.Apply((o1 + x) * (y));"
  "M9 lhs-constant LUT wrong constant|const int8_t k = d1[0];|const int8_t k = d1[0] + 1;"
  "M10 MEAN clamp 127 -> 126|static_cast<float>(127)|static_cast<float>(126)"
  "M11 MUL drops positive shift|left_shift = shift > 0 ? shift : 0;|left_shift = 0;"
  "M12 unsupported layout accepted|  if (col) return kCol;|  if (true) return kCol;"
)
killed=0
for m in "${MUTANTS[@]}"; do
  IFS='|' read -r name old new <<<"$m"
  dir="$OUT/mut/${name%% *}/tensorflow/lite/micro/kernels"
  mkdir -p "$dir"
  OLD="$old" NEW="$new" python3 - "$HDR" "$dir/aaml_ew.h" <<'EOF' || { echo "$name: pattern not found"; exit 2; }
import os, sys
s = open(sys.argv[1]).read()
old, new = os.environ["OLD"], os.environ["NEW"]
if s.count(old) != 1:
    sys.exit(1)
open(sys.argv[2], "w").write(s.replace(old, new))
EOF
  build "$OUT/mut_bin" "$OUT/mut/${name%% *}" || exit 2
  "$OUT/mut_bin" "$PARAMS" > "$OUT/mut.log"
  rc=$?
  if [ $rc -eq 0 ]; then
    "$OUT/mut_bin" --random "$RANDOM_ITERS" >> "$OUT/mut.log"
    rc=$?
  fi
  if [ $rc -ne 0 ]; then
    killed=$((killed + 1))
    echo "$name: KILLED ($(grep -c FAIL "$OUT/mut.log") failing compares)"
  else
    echo "$name: SURVIVED"
  fi
done
echo "golden rc=$golden, mutants killed $killed/${#MUTANTS[@]}"
[ $golden -eq 0 ] && [ $killed -eq ${#MUTANTS[@]} ]
