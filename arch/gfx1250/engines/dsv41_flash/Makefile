# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# ============================================================================
# arch/gfx1250/engines/dsv41_flash/Makefile
# DeepSeek-V4.1-Flash Host Weight Loader, Shard Planner, TP4 MoE W4A8 Kernels
# & Dual-NASM / ISA / E1 CPU Verification
# ============================================================================

CC       ?= gcc
AR       ?= ar
CFLAGS   := -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic
BUILD    := build
ISA_DIR  := ../../../../toolchain/isa
RT_DIR   := ../../runtime
RT_INC   := -I$(RT_DIR)/ -I../../tools/ -I../../../../tools/prof/

NASM_216 ?= nasm
NASM_301 ?= $(NASM_216)
LLVM_MC  ?= /opt/rocm/llvm/bin/llvm-mc
LLVM_OD  ?= /opt/rocm/llvm/bin/llvm-objdump

KFLAGS   := -I$(ISA_DIR)/ -Ikernels/ -Wall -Werror -w-unknown-warning -f bin

INDEX_JSON ?= model.safetensors.index.json
CONFIG_JSON ?= config.json
MODEL_DIR  ?= /mnt/data/models/DeepSeek-V4.1-Flash

GPU_DEV     ?= 0
BENCH_ITERS ?= 100

MOE_BINS := \
	$(BUILD)/k_dsv41_moe_gu_w4a8.bin \
	$(BUILD)/k_dsv41_moe_dn_w4a8_k576.bin \
	$(BUILD)/k_dsv41_moe_dn_w4a8_k640.bin \
	$(BUILD)/k_dsv41_moe_gu_w4a8_sh.bin \
	$(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh.bin \
	$(BUILD)/k_dsv41_moe_gu_w4a8_sh_pipe.bin \
	$(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_pipe.bin \
	$(BUILD)/k_dsv41_moe_gu_w4a8_sh_k4.bin \
	$(BUILD)/k_dsv41_moe_gu_w4a8_tile.bin \
	$(BUILD)/k_dsv41_moe_gu_w4a8_sh_k4_tile.bin \
	$(BUILD)/k_dsv41_moe_gu_w4a8_big_tile.bin \
	$(BUILD)/k_dsv41_moe_dn_w4a8_k640_tile.bin \
	$(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_tile.bin \
	$(BUILD)/k_dsv41_moe_dn_w4a8_k640_big_tile.bin

MOE_CASES_DIR := $(BUILD)/moe_cases
MOE_CASE_BINS := \
	$(MOE_CASES_DIR)/tp4_m6_main.bin \
	$(MOE_CASES_DIR)/tp4_m12_main.bin \
	$(MOE_CASES_DIR)/tp4_m48_main.bin \
	$(MOE_CASES_DIR)/tp4_m96_main.bin \
	$(MOE_CASES_DIR)/dspark_m5.bin \
	$(MOE_CASES_DIR)/edge_clamp_empty.bin
MOE_CASE_STAMP := $(MOE_CASES_DIR)/.generated

.PHONY: all lib kernels test nasm-check sym-check isa-check moe-gpu-dry moe-gpu-sh-dry moe-gpu-pipe-dry moe-gpu-k4-dry moe-gpu moe-gpu-sh moe-gpu-pipe moe-gpu-k4 clean

all: lib kernels $(BUILD)/test_dsv41_loader $(BUILD)/test_dsv41_moe_dispatch $(BUILD)/test_dsv41_moe_gpu nasm-check sym-check

lib: $(BUILD)/libdsv41_weights.a $(BUILD)/libdsv41_weights.so $(BUILD)/libdsv41_moe.a $(BUILD)/libdsv41_moe.so

kernels: $(MOE_BINS)

$(BUILD):
	mkdir -p $@

# --- E0: Weight Loader & Shard Planner ---
$(BUILD)/dsv41_weights.o: dsv41_weights.c dsv41_weights.h dsv41_consts.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/libdsv41_weights.a: $(BUILD)/dsv41_weights.o | $(BUILD)
	$(AR) rcs $@ $<

$(BUILD)/libdsv41_weights.so: $(BUILD)/dsv41_weights.o | $(BUILD)
	$(CC) $(CFLAGS) -shared $< -o $@

$(BUILD)/test_dsv41_loader: tests/test_dsv41_loader.c $(BUILD)/libdsv41_weights.a dsv41_weights.h dsv41_consts.h | $(BUILD)
	$(CC) $(CFLAGS) $< $(BUILD)/libdsv41_weights.a -o $@

# --- E2-1: TP4 Routed MoE W4A8 Kernels & Host Dispatch / CPU Reference ---
$(BUILD)/dsv41_moe_dispatch.o: kernels/dsv41_moe_dispatch.c kernels/dsv41_moe_abi.h | $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/libdsv41_moe.a: $(BUILD)/dsv41_moe_dispatch.o | $(BUILD)
	$(AR) rcs $@ $<

$(BUILD)/libdsv41_moe.so: $(BUILD)/dsv41_moe_dispatch.o | $(BUILD)
	$(CC) $(CFLAGS) -shared $< -lm -o $@

$(BUILD)/test_dsv41_moe_dispatch: tests/test_dsv41_moe_dispatch.c $(BUILD)/libdsv41_moe.a kernels/dsv41_moe_abi.h | $(BUILD)
	$(CC) $(CFLAGS) $< $(BUILD)/libdsv41_moe.a -lm -o $@

# --- 1-GPU Unit Test Harness (Plasm kfd_mgpu runtime; --dry safe default) ---
$(BUILD)/kfd_mgpu.o: $(RT_DIR)/kfd_mgpu.asm $(RT_DIR)/kfd_consts.inc | $(BUILD)
	$(NASM_301) $(RT_INC) -f elf64 $< -o $@

$(BUILD)/test_dsv41_moe_gpu: tests/test_dsv41_moe_gpu.c $(BUILD)/libdsv41_moe.a $(BUILD)/kfd_mgpu.o kernels/dsv41_moe_abi.h | $(BUILD)
	$(CC) $(CFLAGS) -no-pie $< $(BUILD)/libdsv41_moe.a $(BUILD)/kfd_mgpu.o -lm -o $@

$(MOE_CASE_STAMP): tests/gen_moe_gpu_cases.py $(BUILD)/libdsv41_moe.so | $(BUILD)
	mkdir -p $(MOE_CASES_DIR)
	python3 tests/gen_moe_gpu_cases.py --lib $(BUILD)/libdsv41_moe.so --outdir $(MOE_CASES_DIR)
	touch $@

$(BUILD)/k_dsv41_moe_gu_w4a8.bin: kernels/k_dsv41_moe_gu_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 $< -o $@

$(BUILD)/k_dsv41_moe_dn_w4a8_k576.bin: kernels/k_dsv41_moe_dn_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_DN_K640=0 -DDSV41_MOE_CACHED=1 $< -o $@

$(BUILD)/k_dsv41_moe_dn_w4a8_k640.bin: kernels/k_dsv41_moe_dn_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_DN_K640=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 $< -o $@

$(BUILD)/k_dsv41_moe_gu_w4a8_sh.bin: kernels/k_dsv41_moe_gu_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 $< -o $@

$(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh.bin: kernels/k_dsv41_moe_dn_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_DN_K640=1 -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 -DDSV41_MOE_DN_FAST=1 $< -o $@

$(BUILD)/k_dsv41_moe_gu_w4a8_sh_pipe.bin: kernels/k_dsv41_moe_gu_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 $< -o $@

$(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_pipe.bin: kernels/k_dsv41_moe_dn_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_DN_K640=1 -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 -DDSV41_MOE_DN_FAST=1 $< -o $@

$(BUILD)/k_dsv41_moe_gu_w4a8_sh_k4.bin: kernels/k_dsv41_moe_gu_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_K4=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 -DDSV41_MOE_K4_FAST=1 $< -o $@

$(BUILD)/k_dsv41_moe_gu_w4a8_tile.bin: kernels/k_dsv41_moe_gu_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_MOE_CACHED=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_W13_TILE=1 $< -o $@

$(BUILD)/k_dsv41_moe_gu_w4a8_sh_k4_tile.bin: kernels/k_dsv41_moe_gu_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_K4=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 -DDSV41_MOE_K4_FAST=1 -DDSV41_MOE_W13_TILE=1 $< -o $@

$(BUILD)/k_dsv41_moe_gu_w4a8_big_tile.bin: kernels/k_dsv41_moe_gu_w4a8_big_tile.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_MOE_CACHED=1 $< -o $@

$(BUILD)/k_dsv41_moe_dn_w4a8_k640_tile.bin: kernels/k_dsv41_moe_dn_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_DN_K640=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_W2_TILE=1 $< -o $@

$(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_tile.bin: kernels/k_dsv41_moe_dn_w4a8.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_DN_K640=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_DN_FAST=1 -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_SH_FIRST=1 -DDSV41_MOE_W2_TILE=1 -DDSV41_MOE_DN_NOWB=1 $< -o $@

$(BUILD)/k_dsv41_moe_dn_w4a8_k640_big_tile.bin: kernels/k_dsv41_moe_dn_w4a8_k640_big_tile.asm kernels/dsv41_w4a8_isa.inc kernels/dsv41_moe_abi.inc | $(BUILD)
	$(NASM_301) $(KFLAGS) -DDSV41_MOE_CACHED=1 $< -o $@

# Verify dsv41_consts.inc & all 8 W4A8 MoE kernels assemble cleanly & byte-identically under BOTH NASM 2.16.03 and NASM 3.01
nasm-check: dsv41_consts.inc tests/check_consts.asm $(MOE_BINS) | $(BUILD)
	$(NASM_216) -I. -Wall -Werror -w-unknown-warning -f elf64 tests/check_consts.asm -o $(BUILD)/check_consts_216.o
	$(NASM_301) -I. -Wall -Werror -w-unknown-warning -f elf64 tests/check_consts.asm -o $(BUILD)/check_consts_301.o
	$(NASM_216) $(KFLAGS) -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 kernels/k_dsv41_moe_gu_w4a8.asm -o $(BUILD)/k_dsv41_moe_gu_w4a8_216.bin
	$(NASM_216) $(KFLAGS) -DDSV41_DN_K640=0 -DDSV41_MOE_CACHED=1 kernels/k_dsv41_moe_dn_w4a8.asm -o $(BUILD)/k_dsv41_moe_dn_w4a8_k576_216.bin
	$(NASM_216) $(KFLAGS) -DDSV41_DN_K640=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 kernels/k_dsv41_moe_dn_w4a8.asm -o $(BUILD)/k_dsv41_moe_dn_w4a8_k640_216.bin
	$(NASM_216) $(KFLAGS) -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 kernels/k_dsv41_moe_gu_w4a8.asm -o $(BUILD)/k_dsv41_moe_gu_w4a8_sh_216.bin
	$(NASM_216) $(KFLAGS) -DDSV41_DN_K640=1 -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 -DDSV41_MOE_DN_FAST=1 kernels/k_dsv41_moe_dn_w4a8.asm -o $(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_216.bin
	$(NASM_216) $(KFLAGS) -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 kernels/k_dsv41_moe_gu_w4a8.asm -o $(BUILD)/k_dsv41_moe_gu_w4a8_sh_pipe_216.bin
	$(NASM_216) $(KFLAGS) -DDSV41_DN_K640=1 -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 -DDSV41_MOE_DN_FAST=1 kernels/k_dsv41_moe_dn_w4a8.asm -o $(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_pipe_216.bin
	$(NASM_216) $(KFLAGS) -DDSV41_MOE_SHARED_FP8=1 -DDSV41_MOE_PIPE=1 -DDSV41_MOE_K4=1 -DDSV41_MOE_CACHED=1 -DDSV41_MOE_SH_FIRST=1 -DDSV41_MOE_K4_FAST=1 kernels/k_dsv41_moe_gu_w4a8.asm -o $(BUILD)/k_dsv41_moe_gu_w4a8_sh_k4_216.bin
	cmp -s $(BUILD)/k_dsv41_moe_gu_w4a8.bin $(BUILD)/k_dsv41_moe_gu_w4a8_216.bin
	cmp -s $(BUILD)/k_dsv41_moe_dn_w4a8_k576.bin $(BUILD)/k_dsv41_moe_dn_w4a8_k576_216.bin
	cmp -s $(BUILD)/k_dsv41_moe_dn_w4a8_k640.bin $(BUILD)/k_dsv41_moe_dn_w4a8_k640_216.bin
	cmp -s $(BUILD)/k_dsv41_moe_gu_w4a8_sh.bin $(BUILD)/k_dsv41_moe_gu_w4a8_sh_216.bin
	cmp -s $(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh.bin $(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_216.bin
	cmp -s $(BUILD)/k_dsv41_moe_gu_w4a8_sh_pipe.bin $(BUILD)/k_dsv41_moe_gu_w4a8_sh_pipe_216.bin
	cmp -s $(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_pipe.bin $(BUILD)/k_dsv41_moe_dn_w4a8_k640_sh_pipe_216.bin
	cmp -s $(BUILD)/k_dsv41_moe_gu_w4a8_sh_k4.bin $(BUILD)/k_dsv41_moe_gu_w4a8_sh_k4_216.bin
	@echo "[OK] dual-NASM byte identity verified (2.16.03 == 3.01) for 8/8 W4A8+Shared+Pipe+K4 kernels"

# Verify zero GPU/KFD/DRI/HIP/AMDGPU undefined symbols across all CPU library/test artifacts
sym-check: $(BUILD)/dsv41_weights.o $(BUILD)/libdsv41_weights.so $(BUILD)/test_dsv41_loader $(BUILD)/dsv41_moe_dispatch.o $(BUILD)/libdsv41_moe.so $(BUILD)/test_dsv41_moe_dispatch
	@! nm -u $^ | grep -iE 'kfd|dri|hip_|amdgpu'
	@echo "[OK] nm -u clean: zero kfd|dri|hip_|amdgpu symbols in CPU artifacts"

isa-check: $(MOE_BINS) tests/verify_moe_isa.py
	python3 tests/verify_moe_isa.py --build-dir $(BUILD) --nasm-216 $(NASM_216) --nasm-301 $(NASM_301) --llvm-mc $(LLVM_MC) --llvm-objdump $(LLVM_OD)

# Device-free dry-run check (enforces bwrap without /dev/kfd or /dev/dri when invoked on host)
moe-gpu-dry: kernels $(BUILD)/test_dsv41_moe_gpu $(MOE_CASE_STAMP)
	@if [ -e /dev/kfd ] || [ -d /dev/dri ]; then \
		bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --bind $(CURDIR) $(CURDIR) -- \
			$(CURDIR)/$(BUILD)/test_dsv41_moe_gpu $(CURDIR)/$(BUILD) $(addprefix $(CURDIR)/,$(MOE_CASE_BINS)) --dry; \
	else \
		./$(BUILD)/test_dsv41_moe_gpu $(BUILD) $(MOE_CASE_BINS) --dry; \
	fi

# Device-free dry-run check for additive E2-1 v4 (_sh) kernels & shared bounds
moe-gpu-sh-dry: kernels $(BUILD)/test_dsv41_moe_gpu $(MOE_CASE_STAMP)
	@if [ -e /dev/kfd ] || [ -d /dev/dri ]; then \
		bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --bind $(CURDIR) $(CURDIR) -- \
			$(CURDIR)/$(BUILD)/test_dsv41_moe_gpu $(CURDIR)/$(BUILD) $(addprefix $(CURDIR)/,$(MOE_CASE_BINS)) --dry --shared; \
	else \
		./$(BUILD)/test_dsv41_moe_gpu $(BUILD) $(MOE_CASE_BINS) --dry --shared; \
	fi

# Device-free dry-run check for additive software-pipelined (_sh_pipe) kernels
moe-gpu-pipe-dry: kernels $(BUILD)/test_dsv41_moe_gpu $(MOE_CASE_STAMP)
	@if [ -e /dev/kfd ] || [ -d /dev/dri ]; then \
		bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --bind $(CURDIR) $(CURDIR) -- \
			$(CURDIR)/$(BUILD)/test_dsv41_moe_gpu $(CURDIR)/$(BUILD) $(addprefix $(CURDIR)/,$(MOE_CASE_BINS)) --dry --shared --pipe; \
	else \
		./$(BUILD)/test_dsv41_moe_gpu $(BUILD) $(MOE_CASE_BINS) --dry --shared --pipe; \
	fi

# Device-free dry-run check for additive 4-wave split-K-in-LDS (_sh_k4) kernel
moe-gpu-k4-dry: kernels $(BUILD)/test_dsv41_moe_gpu $(MOE_CASE_STAMP)
	@if [ -e /dev/kfd ] || [ -d /dev/dri ]; then \
		bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --bind $(CURDIR) $(CURDIR) -- \
			$(CURDIR)/$(BUILD)/test_dsv41_moe_gpu $(CURDIR)/$(BUILD) $(addprefix $(CURDIR)/,$(MOE_CASE_BINS)) --dry --k4; \
	else \
		./$(BUILD)/test_dsv41_moe_gpu $(BUILD) $(MOE_CASE_BINS) --dry --k4; \
	fi

# 1-GPU hardware validation & microbenchmark — ONLY run explicitly during GPU window (09:30 ET)!
moe-gpu: kernels $(BUILD)/test_dsv41_moe_gpu $(MOE_CASE_STAMP)
	./$(BUILD)/test_dsv41_moe_gpu $(BUILD) $(MOE_CASE_BINS) --gpu $(GPU_DEV) --bench $(BENCH_ITERS)

moe-gpu-sh: kernels $(BUILD)/test_dsv41_moe_gpu $(MOE_CASE_STAMP)
	./$(BUILD)/test_dsv41_moe_gpu $(BUILD) $(MOE_CASE_BINS) --gpu $(GPU_DEV) --bench $(BENCH_ITERS) --shared

moe-gpu-pipe: kernels $(BUILD)/test_dsv41_moe_gpu $(MOE_CASE_STAMP)
	./$(BUILD)/test_dsv41_moe_gpu $(BUILD) $(MOE_CASE_BINS) --gpu $(GPU_DEV) --bench $(BENCH_ITERS) --shared --pipe

moe-gpu-k4: kernels $(BUILD)/test_dsv41_moe_gpu $(MOE_CASE_STAMP)
	./$(BUILD)/test_dsv41_moe_gpu $(BUILD) $(MOE_CASE_BINS) --gpu $(GPU_DEV) --bench $(BENCH_ITERS) --k4

test: all isa-check moe-gpu-dry moe-gpu-sh-dry moe-gpu-pipe-dry moe-gpu-k4-dry
	./$(BUILD)/test_dsv41_loader $(INDEX_JSON) $(MODEL_DIR)
	python3 tests/test_dsv41_plan.py $(CONFIG_JSON) $(MODEL_DIR)
	./$(BUILD)/test_dsv41_moe_dispatch
	python3 tests/test_dsv41_moe_cpu.py --lib $(BUILD)/libdsv41_moe.so

clean:
	rm -rf $(BUILD)
