# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# CPU-only build for the Plasm H32 index wave. Run from this directory.
LLVM_BIN ?= /opt/rocm/llvm/bin
NASM ?= nasm
BUILD ?= build/index
TESTS := ../../tests/dsv41_flash
K := k_dsv41_index_h32

.PHONY: index index-check
index: $(BUILD)/$(K).bin $(BUILD)/dsv41_index.o $(BUILD)/dsv41_attention_rows.o

$(BUILD):
	mkdir -p $@

$(BUILD)/dsv41_index.o: dsv41_index.c dsv41_index.h | $(BUILD)
	$(CC) -std=c11 -O3 -ffreestanding -fno-stack-protector -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/$(K).o: kernels/$(K).s | $(BUILD)
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $< -o $@

$(BUILD)/$(K).text: $(BUILD)/$(K).o
	$(LLVM_BIN)/llvm-objcopy -O binary --only-section=.text $< $@

$(BUILD)/$(K).kd: $(BUILD)/$(K).o
	$(LLVM_BIN)/llvm-objcopy -O binary --only-section=.rodata $< $@

$(BUILD)/$(K).bin: kernels/$(K).asm $(BUILD)/$(K).text $(BUILD)/$(K).kd
	$(NASM) -I$(BUILD)/ -f bin $< -o $@

index-check: index
	python3 -B $(TESTS)/test_index_pages.py
	NASM=$(NASM) LLVM_BIN=$(LLVM_BIN) python3 -B $(TESTS)/check_h32_isa.py

# co2plasm.py is a separate tool from the serving integration.
CO2PLASM ?= ../../tools/co2plasm.py
S := k_dsv41_select
.PHONY: select select-check
select: $(BUILD)/$(S).bin

$(BUILD)/$(S).s: kernels/$(S).cpp dsv41_select.h | $(BUILD)
	$(LLVM_BIN)/clang++ --target=amdgcn-amd-amdhsa -mcpu=gfx1250 -nogpulib -O3 -ffreestanding -std=c++17 -fno-exceptions -fno-rtti -S $< -o $@

$(BUILD)/$(S).o: $(BUILD)/$(S).s
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $< -o $@

$(BUILD)/$(S).co: $(BUILD)/$(S).o
	$(LLVM_BIN)/ld.lld -shared $< -o $@

$(BUILD)/$(S).bin: $(BUILD)/$(S).co $(CO2PLASM) $(TESTS)/check_select_barriers.py
	python3 -B $(TESTS)/check_select_barriers.py $< --count 8 --objdump $(LLVM_BIN)/llvm-objdump
	NASM=$(NASM) python3 -B $(CO2PLASM) $< $(S) $(BUILD)/$(S).asm --objdump $(LLVM_BIN)/llvm-objdump --blob $@ --verify

select-check: select
	python3 -B $(TESTS)/test_select_cpu.py
	python3 -B $(TESTS)/test_attention_rows.py

$(BUILD)/dsv41_attention_rows.o: dsv41_attention_rows.c dsv41_attention_rows.h | $(BUILD)
	$(CC) -std=c11 -O3 -ffreestanding -fno-stack-protector -Wall -Wextra -Werror -c $< -o $@

.PHONY: pipeline-check
pipeline-check: index select
	NASM=$(NASM) LLVM_BIN=$(LLVM_BIN) python3 -B $(TESTS)/check_index_pipeline.py --prefix 32765 --rows 6

# Dry run has no device dependencies. index-adapter only builds the
# separate executable for a later device check by the runtime owner.
RT := ../../runtime
LAUNCH_TEST := $(TESTS)/test_index_launch.cpp
HOST_TEST_FLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unknown-pragmas
.PHONY: index-dry index-adapter
$(BUILD)/index_dry: $(LAUNCH_TEST) $(TESTS)/index_launch_util.h $(TESTS)/select_cpu.cpp kernels/$(S).cpp dsv41_select.h $(BUILD)/dsv41_index.o
	$(CXX) $(HOST_TEST_FLAGS) $(LAUNCH_TEST) $(TESTS)/select_cpu.cpp $(BUILD)/dsv41_index.o -o $@

index-dry: index select $(BUILD)/index_dry
	$(BUILD)/index_dry $(BUILD)/$(K).bin $(BUILD)/$(S).bin

$(BUILD)/kfd_mgpu.o: $(RT)/kfd_mgpu.asm | $(BUILD)
	$(NASM) -I$(RT)/ -I../../tools/ -I../../../../tools/prof/ -f elf64 $< -o $@

$(BUILD)/index_adapter: $(LAUNCH_TEST) $(TESTS)/index_launch_util.h dsv41_select.h $(BUILD)/dsv41_index.o $(BUILD)/kfd_mgpu.o
	$(CXX) $(HOST_TEST_FLAGS) -DINDEX_DEVICE -no-pie $(LAUNCH_TEST) $(BUILD)/dsv41_index.o $(BUILD)/kfd_mgpu.o -o $@

index-adapter: index select $(BUILD)/index_adapter

Q := k_dsv41_index_q
QW := k_dsv41_index_iqw
IK := k_dsv41_index_key
PROJECTIONS := $(addprefix $(BUILD)/,$(Q) $(QW) $(IK))
.PHONY: query query-weights index-key query-check
query: $(BUILD)/$(Q).bin
query-weights: $(BUILD)/$(QW).bin
index-key: $(BUILD)/$(IK).bin

$(addsuffix .s,$(PROJECTIONS)): $(BUILD)/%.s: kernels/%.cpp kernels/dsv41_index_ops.h dsv41_index_q.h | $(BUILD)
	$(LLVM_BIN)/clang++ --target=amdgcn-amd-amdhsa -mcpu=gfx1250 -nogpulib -O3 -ffreestanding -std=c++17 -ffp-contract=off -fno-exceptions -fno-rtti -S $< -o $@

$(BUILD)/$(QW).s: kernels/$(Q).cpp kernels/dsv41_weight_projection.h dsv41_index_iqw.h
$(BUILD)/$(IK).s: dsv41_index_key.h

$(addsuffix .o,$(PROJECTIONS)): %.o: %.s
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $< -o $@

$(addsuffix .co,$(PROJECTIONS)): %.co: %.o
	$(LLVM_BIN)/ld.lld -shared $< -o $@

$(addsuffix .bin,$(PROJECTIONS)): $(BUILD)/%.bin: $(BUILD)/%.co $(CO2PLASM) $(TESTS)/check_select_barriers.py
	python3 -B $(TESTS)/check_select_barriers.py $< --objdump $(LLVM_BIN)/llvm-objdump --count $(if $(filter $(QW),$*),2,1)
	NASM=$(NASM) python3 -B $(CO2PLASM) $< $* $(BUILD)/$*.asm --objdump $(LLVM_BIN)/llvm-objdump --blob $@ --verify

query-check: query query-weights index-key
	LLVM_BIN=$(LLVM_BIN) python3 -B $(TESTS)/test_index_q_cpu.py

PROJ_TEST := $(TESTS)/test_projection_launch.cpp
PROJ_HDR := $(TESTS)/index_launch_util.h dsv41_index_q.h dsv41_index_iqw.h dsv41_index_key.h
PROJ_SRC := kernels/dsv41_index_ops.h kernels/dsv41_weight_projection.h $(addprefix kernels/,$(Q).cpp $(QW).cpp $(IK).cpp)
PROJ_SIM := $(addprefix $(BUILD)/sim_,q.o iqw.o key.o)
$(BUILD)/sim_iqw.o: SIM_FLAGS := -DTEST_IQW
$(BUILD)/sim_key.o: SIM_FLAGS := -DTEST_IK
$(PROJ_SIM): $(BUILD)/sim_%.o: $(TESTS)/index_q_cpu.cpp $(PROJ_HDR) $(PROJ_SRC) | $(BUILD)
	$(LLVM_BIN)/clang++ $(HOST_TEST_FLAGS) -ffp-contract=off -Wno-psabi $(SIM_FLAGS) -Dsimulate=simulate_$* -Dconvert=convert_$* -c $< -o $@

.PHONY: projection-dry projection-adapter
$(BUILD)/projection_dry: $(PROJ_TEST) $(PROJ_HDR) $(PROJ_SIM)
	$(CXX) $(HOST_TEST_FLAGS) -ffp-contract=off $< $(PROJ_SIM) -o $@

projection-dry: query query-weights index-key $(BUILD)/projection_dry
	$(BUILD)/projection_dry $(addsuffix .bin,$(PROJECTIONS))

$(BUILD)/projection_adapter: $(PROJ_TEST) $(PROJ_HDR) $(BUILD)/kfd_mgpu.o
	$(CXX) $(HOST_TEST_FLAGS) -ffp-contract=off -DINDEX_DEVICE -no-pie $< $(BUILD)/kfd_mgpu.o -o $@

projection-adapter: query query-weights index-key $(BUILD)/projection_adapter

PLAN_HDR := dsv41_index_plan.h dsv41_index.h dsv41_select.h dsv41_index_q.h dsv41_index_key.h dsv41_index_iqw.h
$(BUILD)/dsv41_index_plan.o: dsv41_index_plan.c $(PLAN_HDR) | $(BUILD)
	$(CC) -std=c11 -O3 -ffreestanding -fno-stack-protector -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_index_plan: $(TESTS)/test_index_plan.cpp $(TESTS)/select_cpu.cpp kernels/$(S).cpp $(PLAN_HDR) $(BUILD)/dsv41_index_plan.o $(BUILD)/dsv41_index.o
	$(CXX) $(HOST_TEST_FLAGS) $< $(TESTS)/select_cpu.cpp $(BUILD)/dsv41_index_plan.o $(BUILD)/dsv41_index.o -o $@

.PHONY: plan-check
plan-check: $(BUILD)/test_index_plan
	$(BUILD)/test_index_plan

# Optional single-dispatch selection for rows of up to 2048 x 8 keys.
SW := k_dsv41_select_wide
.PHONY: select-wide select-wide-check
select-wide: $(BUILD)/$(SW).bin

$(BUILD)/$(SW).s: kernels/$(S).cpp dsv41_select.h | $(BUILD)
	$(LLVM_BIN)/clang++ --target=amdgcn-amd-amdhsa -mcpu=gfx1250 -nogpulib -O3 -ffreestanding -std=c++17 -fno-exceptions -fno-rtti -DDSV41_SELECT_WIDE -S $< -o $@

$(BUILD)/$(SW).o: $(BUILD)/$(SW).s
	$(LLVM_BIN)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj $< -o $@

$(BUILD)/$(SW).co: $(BUILD)/$(SW).o
	$(LLVM_BIN)/ld.lld -shared $< -o $@

$(BUILD)/$(SW).bin: $(BUILD)/$(SW).co $(CO2PLASM) $(TESTS)/check_select_barriers.py
	python3 -B $(TESTS)/check_select_barriers.py $< --objdump $(LLVM_BIN)/llvm-objdump
	NASM=$(NASM) python3 -B $(CO2PLASM) $< $(SW) $(BUILD)/$(SW).asm --objdump $(LLVM_BIN)/llvm-objdump --blob $@ --verify

$(BUILD)/dsv41_index_plan_wide.o: dsv41_index_plan.c $(PLAN_HDR) | $(BUILD)
	$(CC) -std=c11 -O3 -ffreestanding -fno-stack-protector -Wall -Wextra -Werror -DDSV41_SELECT_WIDE -c $< -o $@

$(BUILD)/test_index_wide: $(TESTS)/test_index_plan.cpp $(TESTS)/select_cpu.cpp kernels/$(S).cpp $(PLAN_HDR) $(BUILD)/dsv41_index_plan_wide.o $(BUILD)/dsv41_index.o
	$(CXX) $(HOST_TEST_FLAGS) -DDSV41_SELECT_WIDE $< $(TESTS)/select_cpu.cpp $(BUILD)/dsv41_index_plan_wide.o $(BUILD)/dsv41_index.o -o $@

select-wide-check: select-wide $(BUILD)/test_index_wide
	$(BUILD)/test_index_wide
	DSV41_SELECT_WIDE=1 python3 -B $(TESTS)/test_select_cpu.py

# Use the E2-4a ABI and CPU reference from the attention implementation.
E24A_DIR ?= e24a
$(BUILD)/dsv41_compression.o: dsv41_compression.c dsv41_compression.h $(PLAN_HDR) $(E24A_DIR)/dsv41_e24a_abi.h | $(BUILD)
	$(CC) -std=c11 -O3 -ffreestanding -fno-stack-protector -Wall -Wextra -Werror -I$(E24A_DIR) -c $< -o $@

$(BUILD)/test_compression: $(TESTS)/test_compression.c $(BUILD)/dsv41_index_plan.o $(BUILD)/dsv41_compression.o $(BUILD)/dsv41_index.o $(E24A_DIR)/dsv41_e24a_host.c
	$(CC) -std=c11 -O3 -ffp-contract=off -Wall -Wextra -Werror -I$(E24A_DIR) $^ -lm -o $@

.PHONY: compression-check
compression-check: $(BUILD)/test_compression
	$(BUILD)/test_compression
