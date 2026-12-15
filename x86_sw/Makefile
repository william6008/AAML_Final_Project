# Build the same model and TFLM patches as Platform/sw, using the host compiler.
CXX      := g++
CC       := gcc
XXD      := xxd
MODEL    := models/bert_medium_int8.tflite
PROFILE  := models/bert_stream_fe_profile.cc
TFLM     := ../tflite-micro
GEMM_EMULATE ?= 0
BUILD    := $(if $(filter 1,$(GEMM_EMULATE)),build-gemm-emulate,build)
TFLM_SRC := $(BUILD)/src
OBJ      := $(BUILD)/obj

CPPFLAGS := -Iapp -Iproject -Icustom -I../gemm -I$(BUILD)/generated -I$(TFLM_SRC) \
            -I$(TFLM_SRC)/third_party/flatbuffers/include \
            -I$(TFLM_SRC)/third_party/gemmlowp -I$(TFLM_SRC)/third_party/ruy \
            -DTFLM_MODEL_ENABLED=1 -DTENSOR_ARENA_SIZE=8000000 \
            -DMODEL_NAME=\"bert_medium_int8.tflite\"
ifeq ($(GEMM_EMULATE),1)
CPPFLAGS += -DAAML_GEMM_EMULATE=1
endif
CXXFLAGS := -O2 -std=c++11 -fno-rtti -fno-exceptions -fpermissive -MMD -MP
CFLAGS   := -O2 -MMD -MP

CUSTOM_SRCS := $(wildcard custom/*.cc)
APP_SRCS := main.cc $(wildcard app/*.cc project/*.cc) $(CUSTOM_SRCS) $(PROFILE)
APP_OBJS := $(patsubst %.cc,$(OBJ)/%.o,$(APP_SRCS))

# Evaluated by the second make invocation, after prepare copies TFLM.
TFLM_FILES := $(shell find $(TFLM_SRC) -type f \( -name '*.cc' -o -name '*.c' \) 2>/dev/null | \
               grep -vE '_test\.cc|_benchmark\.cc|/testdata/|/testing/|arc_mli|ethosu|/tools/|/examples/|fft2d|all_ops_resolver\.cc|conv_test_common\.cc|test_helpers\.cc|test_helper_custom_ops\.cc|fake_micro_context\.cc|mock_micro_graph\.cc|kernel_runner\.cc')
TFLM_FILES += $(TFLM_SRC)/third_party/fft2d/fft4g.c
TFLM_OBJS := $(patsubst $(TFLM_SRC)/%.cc,$(OBJ)/tflm/%.o,$(filter %.cc,$(TFLM_FILES)))
TFLM_OBJS += $(patsubst $(TFLM_SRC)/%.c,$(OBJ)/tflm/%.o,$(filter %.c,$(TFLM_FILES)))
OBJS := $(APP_OBJS) $(TFLM_OBJS) $(OBJ)/model_data.o

.DEFAULT_GOAL := all
.PHONY: all prepare binary run run-reduce clean

# Re-enter make so it can discover the copied TFLM source files.
all: prepare
	$(MAKE) binary

prepare: $(BUILD)/src.stamp $(BUILD)/generated/model_data.h

$(BUILD)/src.stamp: $(shell find tflm_patches ../Platform/sw/tflm_patches -type f)
	@mkdir -p $(TFLM_SRC)
	@if [ ! -d $(TFLM_SRC)/tensorflow ]; then \
		cp -a $(TFLM)/tensorflow $(TFLM)/third_party $(TFLM_SRC)/; \
	fi
	@cp -R ../Platform/sw/tflm_patches/. $(TFLM_SRC)/
	@cp -R tflm_patches/. $(TFLM_SRC)/
	@touch $@

$(BUILD)/model_data.c $(BUILD)/generated/model_data.h: $(MODEL)
	@mkdir -p $(BUILD)/generated
	$(XXD) -i -n g_model $(MODEL) | \
		sed -e 's/^unsigned char g_model\[\]/const unsigned char g_model[]/' \
		    -e 's/^unsigned int g_model_len/const int g_model_len/' \
		> $(BUILD)/model_data.c
	@printf '%s\n' '#include <stdint.h>' \
		'#ifdef __cplusplus' 'extern "C" {' '#endif' \
		'extern const uint8_t g_model[];' 'extern const int g_model_len;' \
		'#ifdef __cplusplus' '}' '#endif' \
		> $(BUILD)/generated/model_data.h

binary: $(BUILD)/main

$(BUILD)/main: $(OBJS)
	$(CXX) $^ -lm -o $@

$(OBJ)/model_data.o: $(BUILD)/model_data.c $(BUILD)/generated/model_data.h
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -I$(BUILD)/generated -c $< -o $@

$(OBJ)/tflm/%.o: $(TFLM_SRC)/%.cc
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(OBJ)/tflm/%.o: $(TFLM_SRC)/%.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(OBJ)/%.o: %.cc
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

run: all
	./$(BUILD)/main

run-reduce:
	$(MAKE) -C ../x86_sw_reduce_compute run

clean:
	rm -rf $(BUILD)

-include $(OBJS:.o=.d)
