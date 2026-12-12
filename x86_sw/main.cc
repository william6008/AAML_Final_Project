#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "menu.h"
#include "perf.h"
#include "platform_config.h"
#include "proj_menu.h"
#include "profiler.h"
#include "gemm.h"
#include "tensorflow/lite/micro/kernels/aaml_ew.h"

#ifdef TFLM_MODEL_ENABLED
#include "tflm_runner.h"

#ifndef MODEL_NAME
#define MODEL_NAME "unknown"
#endif
#endif

namespace {

void do_system_info(void) {
  printf("[INFO] TinyRISC-V SoC Platform\n");
  printf("[INFO] DDR3 Range: 0x60000000 - 0x6FFFFFFF\n");
  printf("[INFO] Custom accelerator interface: CUSTOM-0\n");
  printf("[INFO] Clock: %u Hz\n", (unsigned)PLATFORM_CLOCK_HZ);
#ifdef TFLM_MODEL_ENABLED
  printf("[INFO] Active model: %s\n", MODEL_NAME);
#else
  printf("[INFO] TFLM model: disabled\n");
#endif
  perf_print_now();
}

const MenuItem kMainItems[] = {
    MENU_ITEM('l', "Lab menu", lab_menu_run),
#ifdef TFLM_MODEL_ENABLED
    MENU_ITEM('t', "TFLM inference, verification, and cycles",
              tflm_run_inference),
#endif
    MENU_ITEM('p', "Performance counter tests", perf_test_menu),
    MENU_ITEM('c', "Show op calls and x86 TSC ticks", print_op_profile),
    MENU_ITEM('i', "System info", do_system_info),
    MENU_SENTINEL,
};

const Menu kMainMenu = {
    "TinyRISC-V SoC Platform",
    "main",
    kMainItems,
};

}  // namespace

int main(int argc, char** argv) {
  aaml_ew::GetState().pair_lut_disabled =
      getenv("AAML_DISABLE_PAIR_LUT") ? 1u : 0u;
  aaml_ew::GetState().mul_pair_lut_disabled =
      getenv("AAML_DISABLE_MUL_PAIR_LUT") ? 1u : 0u;
  aaml_ew::GetState().mul_broadcast_pair_lut_disabled =
      getenv("AAML_DISABLE_MUL_BROADCAST_PAIR_LUT") ? 1u : 0u;
  aaml_ew::GetState().sqdiff_pair_lut_disabled =
      getenv("AAML_DISABLE_SQDIFF_PAIR_LUT") ? 1u : 0u;
  aaml_ew::GetState().sub_pair_lut_disabled =
      getenv("AAML_DISABLE_SUB_PAIR_LUT") ? 1u : 0u;
  aaml_ew::GetState().add_column_pair_lut_disabled =
      getenv("AAML_DISABLE_ADD_COLUMN_PAIR_LUT") ? 1u : 0u;
  aaml_gemm::control().bmm_block_disabled =
      getenv("AAML_DISABLE_BMM_BLOCK") ? 1u : 0u;
#ifdef TFLM_MODEL_ENABLED
  if (argc == 2 && strcmp(argv[1], "--inspect") == 0) {
    extern void model_inspect(void);
    model_inspect();
    return 0;
  }
  if (argc == 2 && strcmp(argv[1], "--o3-proof") == 0) {
    extern int o3_proof(void);
    return o3_proof();
  }
  if (argc == 3 && strcmp(argv[1], "--ew-dump") == 0) {
    extern int ew_dump(const char* path);
    return ew_dump(argv[2]);
  }
  if (argc == 3 && strcmp(argv[1], "--ew-ab") == 0) {
    extern int ew_ab(int samples);
    return ew_ab(atoi(argv[2]));
  }
  if (argc == 2 && strcmp(argv[1], "--run-once") == 0) {
    tflm_run_inference();
    return 0;
  }
  if (argc == 2 && strcmp(argv[1], "--profile-once") == 0) {
    tflm_run_inference();
    print_op_profile();
    return 0;
  }
#endif
  menu_run(&kMainMenu);
  return 0;
}
