#!/usr/bin/env bash
# Overfitting check: run new valid inputs through (a) the optimized x86
# GEMM-emulate build and (b) unmodified TFLM with only the course-provided
# patches (initial commit 2bebea9), on one interpreter each as on the board,
# and require byte-identical outputs.
# Usage: tests/ref_compare/run.sh [workdir]   (about 10 min, -j6)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
W=${1:-$(mktemp -d)}; mkdir -p "$W/ref/src"
X=$ROOT/x86_sw; B=$X/build-gemm-emulate
make -C "$X" GEMM_EMULATE=1 -j6 >"$W/opt_build.log" 2>&1
FL="-O2 -std=c++11 -fno-rtti -fno-exceptions -fpermissive"
g++ $FL -I$X/project -I$B/src -I$B/src/third_party/flatbuffers/include \
  -I$B/src/third_party/gemmlowp -I$ROOT/gemm -DAAML_GEMM_EMULATE=1 \
  -c "$ROOT/tests/ref_compare/harness.cc" -o "$W/harness_opt.o"
g++ "$W/harness_opt.o" $B/obj/project/tflm_ops.o $(find $B/obj/tflm -name '*.o') \
  $B/obj/model_data.o -lm -o "$W/opt"
# Reference tree: pristine tflite-micro + course-provided patches only.
cp -a "$ROOT/tflite-micro/tensorflow" "$ROOT/tflite-micro/third_party" "$W/ref/src/"
(cd "$ROOT" && git archive 2bebea9 Platform/sw/tflm_patches) | tar -x -C "$W/ref"
cp -R "$W/ref/Platform/sw/tflm_patches/." "$W/ref/src/"
cd "$W/ref"
SRC=$(find src -type f -name '*.cc' | grep -vE '_test\.cc|_benchmark\.cc|/testdata/|/testing/|arc_mli|ethosu|/tools/|/examples/|fft2d|all_ops_resolver\.cc|conv_test_common\.cc|test_helpers\.cc|test_helper_custom_ops\.cc|fake_micro_context\.cc|mock_micro_graph\.cc|kernel_runner\.cc|/xtensa/|/cmsis_nn/|/ceva/|/hexagon/|/riscv_vector/')
INC="-I$X/project -Isrc -Isrc/third_party/flatbuffers/include -Isrc/third_party/gemmlowp -Isrc/third_party/ruy"
mkdir -p obj
printf '%s\n' $SRC "$ROOT/tests/ref_compare/harness.cc" "$X/project/tflm_ops.cc" | \
  xargs -P6 -I{} sh -c 'o=obj/$(echo {} | tr / _).o; g++ '"$FL $INC"' -c {} -o $o'
gcc -O2 -c src/third_party/fft2d/fft4g.c -o obj/fft4g.o
g++ obj/*.o "$B/obj/model_data.o" -lm -o ref
cd "$W"
python3 "$ROOT/tests/ref_compare/gen_inputs.py" "$X/models/public_testbench.h"
./opt new.bin > opt_new.txt & ./ref/ref new.bin > ref_new.txt; wait
if cmp -s opt_new.txt ref_new.txt; then
  echo "PASS: $(wc -l < new_tags.txt) inputs byte-identical ($W)"
else
  echo "FAIL: see $W"; paste -d'|' new_tags.txt opt_new.txt ref_new.txt | awk -F'|' '$2!=$3' | head; exit 1
fi
