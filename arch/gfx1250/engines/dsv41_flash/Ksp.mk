# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# Persistent routed-MoE GU / DN blobs (k_dsv41_moe_gu_ksp, k_dsv41_moe_dn_ksp) from the committed generator
# output kernels/k_*_ksp.s. Run from this directory. ksp-check regenerates the .s files and compares.
LLVM_BIN ?= /opt/rocm/llvm/bin
NASM ?= nasm
BUILD ?= build
CO2PLASM ?= ../../tools/co2plasm.py
KSP := k_dsv41_moe_gu_ksp k_dsv41_moe_dn_ksp

.PHONY: ksp ksp-check
ksp: $(addprefix $(BUILD)/,$(addsuffix .bin,$(KSP)))

$(BUILD)/ksp:
	mkdir -p $@

$(BUILD)/ksp/%.o: kernels/%.s | $(BUILD)/ksp
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $< -o $@

$(BUILD)/ksp/%.co: $(BUILD)/ksp/%.o
	$(LLVM_BIN)/ld.lld -shared $< -o $@

$(BUILD)/%_ksp.bin: $(BUILD)/ksp/%_ksp.co $(CO2PLASM)
	NASM=$(NASM) python3 -B $(CO2PLASM) $< $*_ksp $(BUILD)/ksp/$*_ksp.asm --objdump $(LLVM_BIN)/llvm-objdump \
		--blob $@ --verify

ksp-check: | $(BUILD)/ksp
	for k in $(KSP); do \
		python3 -B kernels/gen_$${k#k_}.py OUT=$(BUILD)/ksp/$$k.s > /dev/null && cmp kernels/$$k.s $(BUILD)/ksp/$$k.s || exit 1; \
	done
