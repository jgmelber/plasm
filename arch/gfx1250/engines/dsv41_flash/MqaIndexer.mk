# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# MQA indexer scorer (k_dsv41_mqa_indexer) and indexer top-k (k_dsv41_indexer_topk) blobs. Run from this
# directory; CPU only. Design and measurements: MQA_INDEXER.md.
LLVM_BIN ?= /opt/rocm/llvm/bin
NASM ?= nasm
BUILD ?= build
CO2PLASM ?= ../../tools/co2plasm.py
TESTS := ../../tests/dsv41_flash
MQ := k_dsv41_mqa_indexer
TK := k_dsv41_indexer_topk

.PHONY: mqa-indexer indexer-topk
mqa-indexer: $(BUILD)/$(MQ).bin
indexer-topk: $(BUILD)/$(TK).bin

$(BUILD)/mqa:
	mkdir -p $@

$(BUILD)/mqa/$(MQ).o: kernels/$(MQ).s | $(BUILD)/mqa
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $< -o $@

$(BUILD)/mqa/$(TK).s: kernels/$(TK).cpp dsv41_select.h | $(BUILD)/mqa
	$(LLVM_BIN)/clang++ --target=amdgcn-amd-amdhsa -mcpu=gfx1250 -nogpulib -O3 -ffreestanding -std=c++17 \
		-fno-exceptions -fno-rtti -S $< -o $@

$(BUILD)/mqa/$(TK).o: $(BUILD)/mqa/$(TK).s
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $< -o $@

$(BUILD)/mqa/%.co: $(BUILD)/mqa/%.o
	$(LLVM_BIN)/ld.lld -shared $< -o $@

$(BUILD)/$(MQ).bin: $(BUILD)/mqa/$(MQ).co $(CO2PLASM)
	NASM=$(NASM) python3 -B $(CO2PLASM) $< $(MQ) $(BUILD)/mqa/$(MQ).asm --objdump $(LLVM_BIN)/llvm-objdump \
		--blob $@ --verify

# 9 workgroup barriers (k_dsv41_select has 8: the cooperative emit adds one)
$(BUILD)/$(TK).bin: $(BUILD)/mqa/$(TK).co $(CO2PLASM) $(TESTS)/check_select_barriers.py
	python3 -B $(TESTS)/check_select_barriers.py $< --count 9 --objdump $(LLVM_BIN)/llvm-objdump
	NASM=$(NASM) python3 -B $(CO2PLASM) $< $(TK) $(BUILD)/mqa/$(TK).asm --objdump $(LLVM_BIN)/llvm-objdump \
		--blob $@ --verify
