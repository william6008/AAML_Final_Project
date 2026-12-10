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
Please specify any additional comment you want the TAs to know when grading your project.
