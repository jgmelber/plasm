# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
BUILD := build
RUNTIME := ../../runtime
ISA := $(ROOT)/toolchain/isa
QWEN := ../qwen4/kernels
NASM_INC := -I$(ISA)/ -I$(RUNTIME)/ -I$(QWEN)/
HOST_FLAGS := $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -f elf64
KERNEL_FLAGS := $(NASM_INC) -Ikernels/ -Wall -Werror -f bin
LINK_FLAGS := -static -nostdlib -z noexecstack

ENGINE := $(BUILD)/llama3_kfd
PROGRAMS := $(ENGINE) $(BUILD)/test_kernels $(BUILD)/test_allreduce
HOST := llama3_main gguf_llama3 llama3_io llama3_weights llama3_decode llama3_top5 \
	tokenizer_llama3 kfd_mgpu kfd
KERNELS := k_copy_f32 k_quant_q8_1 k_swiglu k_rmsnorm k_attn \
	k_l3_rope_kv k_l3_argmax k_l3_projection k_l3_gemv_q8 k_l3_prefill_q8 \
	k_l3_attn_split k_l3_attn_merge k_l3_rmsnorm_q8 \
	k_lamport_ar_res k_ar_two_shot k_ar_res_norm_q8_1 k_ar_batch k_ar_batch_norm_q8_1
KERNEL_BINS := $(KERNELS:%=$(BUILD)/%.bin)
AR_KERNELS := $(filter k_lamport_% k_ar_%,$(KERNELS))
TIMED_BINS := $(AR_KERNELS:%=$(BUILD)/%_timed.bin)
AR_BINS := $(AR_KERNELS:%=$(BUILD)/%.bin) $(TIMED_BINS)

vpath k_%.asm kernels $(QWEN) ../dense

.PHONY: all verify test clean
all: $(PROGRAMS)

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: %.asm $(ISA)/rdna4_gfx12.inc | $(BUILD)
	nasm $(KERNEL_FLAGS) $< -o $@

$(BUILD)/%_timed.bin: %.asm $(ISA)/rdna4_gfx12.inc | $(BUILD)
	nasm $(KERNEL_FLAGS) -DAR_TIMESTAMPS=1 $< -o $@

$(BUILD)/k_swiglu.bin: $(QWEN)/q8_1_inline.inc
$(AR_BINS): kernels/k_lamport_ar_res.asm
$(filter $(BUILD)/k_ar_res_% $(BUILD)/k_ar_batch%,$(AR_BINS)): kernels/k_ar_two_shot.asm
$(filter $(BUILD)/k_ar_batch_norm_%,$(AR_BINS)): kernels/k_ar_batch.asm kernels/k_ar_res_norm_q8_1.asm

$(BUILD)/%.o: %.asm llama3_consts.inc $(RUNTIME)/kfd_consts.inc | $(BUILD)
	nasm $(HOST_FLAGS) $< -o $@

$(BUILD)/llama3_main.o: $(RUNTIME)/model_paths.inc
$(BUILD)/llama3_decode.o: $(KERNEL_BINS)
$(BUILD)/test_kernels.o: $(BUILD)/k_l3_rope_kv.bin $(BUILD)/k_l3_argmax.bin $(BUILD)/k_l3_projection.bin
$(BUILD)/test_allreduce.o: $(AR_BINS) $(BUILD)/k_copy_f32.bin $(BUILD)/k_rmsnorm.bin $(BUILD)/k_quant_q8_1.bin

$(BUILD)/kfd.o $(BUILD)/kfd_mgpu.o: $(BUILD)/%.o: $(RUNTIME)/%.asm $(RUNTIME)/kfd_consts.inc | $(BUILD)
	nasm $(HOST_FLAGS) $< -o $@

$(ENGINE): $(HOST:%=$(BUILD)/%.o)
	ld $(LINK_FLAGS) -o $@ $^

$(BUILD)/test_kernels: $(BUILD)/test_kernels.o $(BUILD)/llama3_io.o $(BUILD)/kfd.o
	ld $(LINK_FLAGS) -o $@ $^

$(BUILD)/test_allreduce: $(BUILD)/test_allreduce.o $(BUILD)/kfd_mgpu.o $(BUILD)/kfd.o
	ld $(LINK_FLAGS) -o $@ $^

verify: all
	@set -e; for bin in $(KERNEL_BINS) $(TIMED_BINS); do \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --skip-desc 256 $$bin; \
	done
	@set -e; for program in $(PROGRAMS); do \
		headers=$$(readelf -lW $$program); \
		if echo "$$headers" | grep -q INTERP; then exit 1; fi; \
		echo "$$headers" | grep 'GNU_STACK.* RW '; \
	done

test: $(BUILD)/test_kernels
	python3 verify_kernels.py --gen
	./$(BUILD)/test_kernels
	python3 verify_kernels.py --check

clean:
	rm -rf $(BUILD)
