# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
LLVM_BIN ?= /opt/rocm/llvm/bin
BUILD ?= build/head
CO2PLASM ?= ../../tools/co2plasm.py
TESTS := ../../tests/dsv41_flash
NASM ?= nasm
HEAD_KERNELS := k_dsv41_head k_dsv41_head48 k_dsv41_top_head k_dsv41_top_head48 k_dsv41_embed k_dsv41_markov k_dsv41_top_exchange
HEAD_KERNELS += k_dsv41_advance k_dsv41_draft_tap k_dsv41_draft_norm k_dsv41_draft_kv k_dsv41_confidence
.PHONY: head head-check
head: $(foreach kernel,$(HEAD_KERNELS),$(BUILD)/$(kernel).bin)
$(BUILD):
	mkdir -p $@
GPU_FLAGS := --target=amdgcn-amd-amdhsa -mcpu=gfx1250 -nogpulib -O3 -ffreestanding -std=c++17 -ffp-contract=off -fno-exceptions -fno-rtti
$(BUILD)/k_dsv41_head48.s: kernels/k_dsv41_head.cpp dsv41_head.h kernels/dsv41_index_ops.h dsv41_index_q.h | $(BUILD)
	$(LLVM_BIN)/clang++ $(GPU_FLAGS) -DDS_HEAD48 -S $< -o $@
$(BUILD)/%.s: kernels/%.cpp dsv41_draft.h kernels/dsv41_draft_ops.h kernels/dsv41_top.h dsv41_head.h kernels/dsv41_index_ops.h dsv41_index_q.h | $(BUILD)
	$(LLVM_BIN)/clang++ $(GPU_FLAGS) -S $< -o $@
$(BUILD)/%.co: $(BUILD)/%.s
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $< -o $(BUILD)/$*.o
	$(LLVM_BIN)/ld.lld -shared $(BUILD)/$*.o -o $@
$(BUILD)/%.bin: $(BUILD)/%.co $(CO2PLASM) $(TESTS)/check_select_barriers.py
	python3 -B $(TESTS)/check_select_barriers.py $< --count $(if $(filter k_dsv41_embed k_dsv41_draft_tap,$*),0,1) --objdump $(LLVM_BIN)/llvm-objdump
	NASM=$(NASM) python3 -B $(CO2PLASM) $< $* $(BUILD)/$*.asm --objdump $(LLVM_BIN)/llvm-objdump --blob $@ --verify
.SECONDARY:
$(BUILD)/k_dsv41_top_head.s $(BUILD)/k_dsv41_top_head48.s: kernels/k_dsv41_head.cpp dsv41_head.h kernels/dsv41_index_ops.h kernels/dsv41_top.h dsv41_index_q.h | $(BUILD)
	$(LLVM_BIN)/clang++ $(GPU_FLAGS) -DDS_GREEDY $(if $(findstring 48.s,$@),-DDS_HEAD48) -S $< -o $@
head-check: head
	python3 -B $(TESTS)/test_head_cpu.py
	python3 -B $(TESTS)/test_markov_cpu.py
	$(LLVM_BIN)/clang++ -Wall -Wextra -Werror -O2 -std=c++17 $(TESTS)/test_top_exchange.cpp -o $(BUILD)/exchange
	$(BUILD)/exchange
	python3 -B $(TESTS)/test_draft_cpu.py

$(BUILD)/k_dsv41_advance.s: dsv41_advance.h
DRAFT_CFLAGS := -std=c11 -O3 -ffreestanding -fno-stack-protector -Wall -Wextra -Werror
head: $(BUILD)/dsv41_draft_bind.o $(BUILD)/dsv41_advance.o
$(BUILD)/dsv41_draft_bind.o: dsv41_draft_bind.c dsv41_draft_bind.h dsv41_draft.h dsv41_advance.h dsv41_head.h | $(BUILD)
	$(CC) $(DRAFT_CFLAGS) -c $< -o $@
$(BUILD)/dsv41_advance.o: dsv41_advance.c dsv41_advance.h dsv41_head.h | $(BUILD)
	$(CC) $(DRAFT_CFLAGS) -c $< -o $@
.PHONY: draft-bind-check
head-check: draft-bind-check
draft-bind-check: $(BUILD)/dsv41_draft_bind.o $(BUILD)/dsv41_advance.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $(TESTS)/test_draft_bind.c $^ -o $(BUILD)/draft_bind
	$(BUILD)/draft_bind

# Device-free CPU replay by default. The separate adapter is build-only.
RT := ../../runtime
DRY_CXX := -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror
SIM_FLAGS := $(DRY_CXX) -Wno-psabi
DRAFT_TEST := $(TESTS)/test_draft_launch.cpp
DRAFT_SIM := $(addprefix $(BUILD)/,base.o base48.o top.o top48.o markov_cpu.o draft_cpu.o)
SIM_DEP := $(TESTS)/matrix_cpu.h $(wildcard kernels/*draft* kernels/*top* kernels/*index_ops* kernels/k_dsv41_*head* kernels/k_dsv41_markov.cpp kernels/k_dsv41_advance.cpp kernels/k_dsv41_embed.cpp kernels/k_dsv41_confidence.cpp) dsv41_advance.h dsv41_draft.h dsv41_head.h

$(BUILD)/base.o $(BUILD)/base48.o $(BUILD)/top.o $(BUILD)/top48.o: $(BUILD)/%.o: $(TESTS)/head_cpu.cpp $(SIM_DEP) | $(BUILD)
	$(LLVM_BIN)/clang++ $(SIM_FLAGS) -Dsimulate_head=sim_$* $(if $(findstring top,$*),-DDS_GREEDY) $(if $(findstring 48,$*),-DDS_HEAD48) -c $< -o $@

$(BUILD)/markov_cpu.o $(BUILD)/draft_cpu.o: $(BUILD)/%.o: $(TESTS)/%.cpp $(SIM_DEP) | $(BUILD)
	$(LLVM_BIN)/clang++ $(SIM_FLAGS) -c $< -o $@

$(BUILD)/draft_dry: $(DRAFT_TEST) $(TESTS)/index_launch_util.h $(DRAFT_SIM) $(BUILD)/dsv41_advance.o
	$(CXX) $(DRY_CXX) $< $(DRAFT_SIM) $(BUILD)/dsv41_advance.o -o $@

$(BUILD)/kfd_mgpu.o: $(RT)/kfd_mgpu.asm | $(BUILD)
	$(NASM) -I$(RT)/ -I../../tools/ -I../../../../tools/prof/ -f elf64 $< -o $@

$(BUILD)/draft_adapter: $(DRAFT_TEST) $(TESTS)/index_launch_util.h $(BUILD)/dsv41_advance.o $(BUILD)/kfd_mgpu.o
	$(CXX) $(DRY_CXX) -DINDEX_DEVICE -no-pie $< $(BUILD)/dsv41_advance.o $(BUILD)/kfd_mgpu.o -o $@

.PHONY: draft-dry draft-adapter
draft-dry: head $(BUILD)/draft_dry
	$(BUILD)/draft_dry $(BUILD)

draft-adapter: head $(BUILD)/draft_adapter

# Optional seed-only LM head. The standard head targets are unchanged.
.PHONY: seed-head
seed-head: $(BUILD)/k_dsv41_seed_head.bin
$(BUILD)/k_dsv41_seed_head.s: kernels/k_dsv41_head.cpp dsv41_head.h dsv41_seed_head.h kernels/dsv41_index_ops.h kernels/dsv41_top.h dsv41_index_q.h | $(BUILD)
	$(LLVM_BIN)/clang++ $(GPU_FLAGS) -DDS_GREEDY -DDS_SEED -S $< -o $@
