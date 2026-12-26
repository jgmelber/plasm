# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ============================================================================
# arch/gfx1250/engines/dsv41_flash/e24a/Makefile
# DeepSeek-V4.1-Flash E2-4a TP4 Attention Prep/Post + CSA2 Compressor +
# Shared SwiGLU/K640-Pad + BF16->MXFP8 Glue Kernels
#
# Self-contained build: zero conflicts with sibling dsv41_flash builds.
# All CPU builds & tests enforce device-free bwrap when /dev/kfd or /dev/dri
# are visible on the host.
# ============================================================================

CC        ?= gcc
AR        ?= ar
HIPCC     ?= /opt/rocm/llvm/bin/clang++
LLVM_MC   ?= /opt/rocm/llvm/bin/llvm-mc
LLVM_OD   ?= /opt/rocm/llvm/bin/llvm-objdump
NASM_216  ?= nasm
NASM_301  ?= $(NASM_216)
CO2PLASM  ?= ../../../tools/co2plasm.py

RT_DIR    := ../../../runtime
RT_INC    := -I$(RT_DIR)/ -I../../../tools/ -I../../../../../tools/prof/

CFLAGS    := -std=c11 -O2 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic
HIPFLAGS  := -x hip --offload-arch=gfx1250 --offload-device-only --no-gpu-bundle-output -O3 -ffp-contract=off

BUILD     := build
CASES_DIR := $(BUILD)/cases
CASE_STAMP := $(CASES_DIR)/.generated

GPU_DEV     ?= 0
BENCH_ITERS ?= 100

SYMS := \
	k_dsv41_dual_qkv_prep \
	k_dsv41_q_rope_pack \
	k_dsv41_csa2_compress \
	k_dsv41_inv_rope_pack \
	k_dsv41_shared_swiglu_pad \
	k_dsv41_bf16_to_mxfp8

ASMS := $(addprefix $(BUILD)/,$(addsuffix .asm,$(SYMS)))
BINS := $(addprefix $(BUILD)/,$(addsuffix .bin,$(SYMS)))

.PHONY: all kernels lib sym-check verify cases dry test gpu clean

all: kernels lib $(BUILD)/test_e24a_gpu sym-check

kernels: $(BINS)

lib: $(BUILD)/libdsv41_e24a.a $(BUILD)/libdsv41_e24a.so

$(BUILD):
	mkdir -p $@

# ---- 1. HIP -> gfx1250 ELF code object (.co) ----
$(BUILD)/dsv41_e24a.co: dsv41_e24a.cu dsv41_e24a_abi.h | $(BUILD)
	$(HIPCC) $(HIPFLAGS) $< -o $@

# ---- 2. co2plasm -> Plasm NASM (.asm) + binary blob (.bin) ----
$(BUILD)/%.asm $(BUILD)/%.bin: $(BUILD)/dsv41_e24a.co header.txt
	NASM=$(NASM_301) LLVM_OBJDUMP=$(LLVM_OD) python3 $(CO2PLASM) \
		$(BUILD)/dsv41_e24a.co $* $(BUILD)/$*.asm --blob $(BUILD)/$*.bin --header header.txt --verify

# ---- 3. CPU-only host helper & reference library (nm -u clean) ----
$(BUILD)/dsv41_e24a_host.o: dsv41_e24a_host.c dsv41_e24a_abi.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/libdsv41_e24a.a: $(BUILD)/dsv41_e24a_host.o | $(BUILD)
	$(AR) rcs $@ $<

$(BUILD)/libdsv41_e24a.so: $(BUILD)/dsv41_e24a_host.o | $(BUILD)
	$(CC) $(CFLAGS) -shared $< -lm -o $@

sym-check: $(BUILD)/dsv41_e24a_host.o $(BUILD)/libdsv41_e24a.so
	@! nm -u $^ | grep -iE 'kfd|dri|hip_|amdgpu'
	@echo "[OK] nm -u clean: zero kfd|dri|hip_|amdgpu symbols in E2-4a host artifacts"

# ---- 4. 1-GPU KFD test harness (--dry safe default) ----
$(BUILD)/kfd_mgpu.o: $(RT_DIR)/kfd_mgpu.asm $(RT_DIR)/kfd_consts.inc | $(BUILD)
	$(NASM_301) $(RT_INC) -f elf64 $< -o $@

$(BUILD)/test_e24a_gpu: test_e24a_gpu.c $(BUILD)/libdsv41_e24a.a $(BUILD)/kfd_mgpu.o dsv41_e24a_abi.h | $(BUILD)
	$(CC) $(CFLAGS) -no-pie $< $(BUILD)/libdsv41_e24a.a $(BUILD)/kfd_mgpu.o -lm -o $@

# ---- 5. Static ISA, dual-NASM (2.16.03 == 3.01), co2plasm & CFG barrier audit ----
verify: kernels verify_e24a.py
	python3 verify_e24a.py \
		--build-dir $(BUILD) \
		--co $(BUILD)/dsv41_e24a.co \
		--co2plasm $(CO2PLASM) \
		--header header.txt \
		--nasm-216 $(NASM_216) \
		--nasm-301 $(NASM_301) \
		--llvm-mc $(LLVM_MC) \
		--llvm-objdump $(LLVM_OD)

# ---- 6. E1 golden_math.py fixture generation ----
cases: $(CASE_STAMP)

$(CASE_STAMP): gen_e24a_cases.py $(BUILD)/libdsv41_e24a.so | $(BUILD)
	mkdir -p $(CASES_DIR)
	python3 gen_e24a_cases.py --lib $(BUILD)/libdsv41_e24a.so --outdir $(CASES_DIR)
	touch $@

# ---- 7. Device-free dry-run check (auto-wraps in bwrap if /dev/kfd or /dev/dri visible) ----
dry: all $(CASE_STAMP)
	@if [ -e /dev/kfd ] || [ -d /dev/dri ]; then \
		bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --bind $(CURDIR) $(CURDIR) -- \
			$(CURDIR)/$(BUILD)/test_e24a_gpu $(CURDIR)/$(BUILD) $(CURDIR)/$(CASES_DIR)/*.bin --dry; \
	else \
		./$(BUILD)/test_e24a_gpu $(BUILD) $(CASES_DIR)/*.bin --dry; \
	fi

# ---- 8. Full CPU-only verification suite (ZERO GPU access) ----
test: all verify dry

# ---- 9. 1-GPU hardware validation (ONLY for GPU window, never run on CPU-only pass!) ----
gpu: all $(CASE_STAMP)
	./$(BUILD)/test_e24a_gpu $(BUILD) $(CASES_DIR)/*.bin --gpu $(GPU_DEV) --bench $(BENCH_ITERS)

clean:
	rm -rf $(BUILD)
