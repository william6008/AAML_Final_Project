# Final Project: BERT-Medium Accelerator

## Prepare-time optimization

During `AllocateTensors()` / `Prepare`, the patched TFLM MicroGraph checks
INT8 scalar MUL operators against all 256 possible input values using the
prepared quantization parameters. If every value produces the same output,
Invoke fills the output with that constant. A reverse tensor-liveness pass
then skips only unused, side-effect-free FULLY_CONNECTED, BATCH_MATMUL,
RESHAPE, and TRANSPOSE nodes. The original kernels run when this exact proof
does not hold. This work is done once per interpreter preparation, outside
the measured Invoke path. See `reports/attention_prune_2026-12-11.md`.

## Additional Comment

`Platform/sw/project.mk` is intentionally tracked for the 8 MB tensor arena
and bundled BERT model. The stock `make prog` / `make run` commands and menu
remain the required grading flow. The current implementation passes five
public samples in x86 emulation and builds for RV32; hardware inference and
board `mcycle` measurements are pending. See `HANDOFF.md` for status and
`reports/` for measurements.
