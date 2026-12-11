#include "proj_menu.h"

#include "platform_test.h"
#include "menu.h"
#ifdef TFLM_MODEL_ENABLED
#include "tflm_runner.h"
#endif

namespace {

const MenuItem kLabItems[] = {
    MENU_ITEM('a', "Basic platform tests", platform_test),
#ifdef TFLM_MODEL_ENABLED
    MENU_ITEM('o', "Per-op mcycle profile (test 1, all nodes)",
              tflm_run_op_profile),
    MENU_ITEM('m', "Elementwise microbenchmark (P3 data)",
              tflm_run_ew_microbench),
#endif
    MENU_END,
};

const Menu kLabMenu = {
    "Lab 0: Basic Platform Tests",
    "lab0",
    kLabItems,
};

}  // namespace

void lab_menu_run(void) { menu_run(&kLabMenu); }
