# AAML Final Project handoff

Updated 2026-12-16, Asia/Taipei.

## Validated candidate

`codex/final-submission` contains the 75 MHz BERT operator hardware, the small-copy threshold and the BMM 16-row dispatcher. It uses the original course model with an 8 MB tensor arena. Platform Makefiles match origin/main. The main branch merge and push are the next repository steps.

The clean tracked-source build of production revision `36c0b5b` completed original make prog, serial make sw_build and original make run on the Arty A7-100T. Menu b and t each passed five public inputs. Output bytes matched across both modes and the preceding 75 MHz board runs.

| Mode | Five-input Invoke cycles | Time at 75 MHz |
| --- | ---: | ---: |
| b, GEMM and BMM blocks with CPU operator kernels | 3,396,276,065 | 45.283 s |
| t, GEMM and BMM blocks with added operator hardware | 859,576,126 | 11.461 s |

Vector errors were zero. Setup WNS was +0.136 ns and hold WHS +0.012 ns. Utilization was 35,425 LUTs, 33,826 registers, 38 BRAM tiles and 98 DSPs. Detailed validation and source attribution are in [the final validation report](reports/final_submission_validation.md).

## Verification

- Host GEMM emulation compared all 1,545 executed node outputs over five public inputs with zero node or logit differences.
- BMM directed testing passed 72 cases including ASan/UBSan.
- RTL regression passed nine seed/read-latency combinations and detected all 20 injected faults.
- The model, fixtures, vendor TFLM source, build Tcl and constraints match the course baseline.

## Local artifacts

The working project is `/home/william6008/NYCU_CS/Accelerator_Architectures_for_Machine_Learning/AAML-2026-Project` on WSL ext4.

- `Platform/build/final-clean/Platform/build/` holds the clean-source bitstream, firmware, full make prog log and make run UART log.
- `Platform/build/final-validation/` holds the first BMM board comparison, host A/B logs and RTL regression logs.
- `Platform/build/clock-75/Platform/build/` holds the 75 MHz baseline before BMM dispatch.
- `.git/aaml-build-backups/` holds earlier artifacts and compressed reports from the retired worktrees.

## Reproduction

Put the course SiFive GCC 10.1 toolchain and Vivado 2024.1 on PATH. From Platform, run make prog followed by make run with serial make execution. Choose t for public verification and cycles. Choose b for the same-firmware GEMM plus CPU comparison. Choose l then o for the per-operator profile.

PLATFORM_CLOCK_HZ is 75000000 in the tracked header. project.mk selects bert_medium_int8.tflite, bert_stream_fe and an 8 MB arena. The bootloader requires FPGA programming before changing software to establish the expected cache state.

If upload waits after opening the UART without SYNC, the physical RESET step requires user operation. Stop the automation at that point and tell the user to start the UART listener and press the red RESET button.

## Next steps

Review the recorded candidate diff, fetch the latest origin/main, merge the validated candidate and push main. Confirm the remote main commit and the tracked grading configuration. The deadline is 2026-12-24 10:00. Repository link and slides are submitted to E3, and repository visibility changes to public after that deadline according to the course specification.
