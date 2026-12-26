# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx1201/tests/hotswap/Makefile - live kernel hot-swap test for the R9700 (gfx1201)
#
#   make            assemble the four AMDGPU kernels, pack them as sealed kernel bundles (each with the
#                   static-gate receipt of the packer) and link build/kfd_hotswap_test (static, zero libc)
#   make verify     static checks: bundles and receipts (kbundle.py check), code (amdgpu.py --strict), ELF
#   make test       CPU-only: run the real host code against the device model (needs no GPU)
#   make run        run on a GPU: needs /dev/kfd and a gfx1201 device
#   make clean
#
# Tools: NASM 3.0 or newer (host), llvm-mc + llvm-objdump (kernels, from $(LLVM)), a linker ($(LD)),
# readelf ($(READELF)), python3 3.10 or newer (bundle packer, device model). Without binutils:
# `make NASM=/path/nasm LD=$(LLVM)/ld.lld READELF=$(LLVM)/llvm-readelf`.
# build/kfd_hotswap_test is static and embeds its kernels: it can be built on one machine and run on another.

ROOT    := ../../../..
NASM    ?= nasm
LLVM    ?= /opt/rocm/llvm/bin
LD      ?= ld
READELF ?= readelf
PYTHON  ?= python3
BUILD   := build

NASM_INC   := -I$(ROOT)/hotswap/ -I$(ROOT)/hotswap/tests/ -I$(ROOT)/arch/gfx1201/runtime/
NASM_FLAGS := -Wall -Werror -w-reloc-rel -w-reloc-abs -f elf64
MC         := $(LLVM)/llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj
OBJDUMP    := $(LLVM)/llvm-objdump
KBUNDLE    := $(PYTHON) $(ROOT)/toolchain/verify/kbundle.py --objdump $(OBJDUMP)
CONTRACT   := 0x48530001
# the backend the bundles are sealed for: direct PM4 queue, RSRC3 from each image, per-launch LDS, no scratch
BACKEND    := --queue pm4 --backend-caps rsrc3,lds-dyn

GENS     := 0 1 2 3
BUNDLES  := $(patsubst %,$(BUILD)/k_hs_gen%.kbn,$(GENS))
RECEIPTS := $(patsubst %,$(BUILD)/k_hs_gen%.rcpt,$(GENS))
HOST_INC := $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_hotswap.inc \
            $(ROOT)/hotswap/hotswap.inc $(ROOT)/hotswap/kbundle.inc $(ROOT)/hotswap/tests/hs_e2e.inc
OBJS     := $(BUILD)/kfd.o $(BUILD)/kfd_hotswap.o $(BUILD)/hotswap_core.o $(BUILD)/kfd_hotswap_test.o
SIM_OBJS := $(patsubst $(BUILD)/%.o,$(BUILD)/sim/%.o,$(OBJS)) $(BUILD)/sim/kfd_sim_glue.o
# the same host code with a 16 KiB command ring: the ring tests lap it dozens of times
RING_OBJS := $(BUILD)/sim/ring16k_kfd.o $(filter-out $(BUILD)/sim/kfd.o,$(SIM_OBJS))

# generation N: golden?, workgroup size, grid shift, largest LDS a launch may ask for
PACK_0 := --golden --wg-size 256
PACK_1 := --generation 1 --wg-size 64
PACK_2 := --generation 2 --wg-size 128 --grid-shr 2
PACK_3 := --generation 3 --wg-size 64 --lds-dyn-max 8192

.PHONY: all verify test run clean
.SECONDARY:

all: $(BUILD)/kfd_hotswap_test

$(BUILD) $(BUILD)/sim:
	mkdir -p $@

$(BUILD)/k_hs_gen%.o: k_hs_gen%.s | $(BUILD)
	$(MC) $< -o $@

# one recipe writes the bundle and, once the static gate has accepted it, its receipt
$(BUILD)/k_hs_gen%.kbn $(BUILD)/k_hs_gen%.rcpt: $(BUILD)/k_hs_gen%.o $(ROOT)/toolchain/verify/kbundle.py $(ROOT)/toolchain/verify/amdgpu.py
	$(KBUNDLE) pack --target gfx1201 $(BACKEND) --elf $< --symbol k_hs_gen$* --slot any --contract $(CONTRACT) \
		--isa-id "$$($(LLVM)/llvm-mc --version | grep -m1 version)" $(PACK_$*) \
		-o $(BUILD)/k_hs_gen$*.kbn --receipt $(BUILD)/k_hs_gen$*.rcpt

$(BUILD)/kfd.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(HOST_INC) | $(BUILD)
	$(NASM) $(NASM_INC) $(NASM_FLAGS) $< -o $@
$(BUILD)/kfd_hotswap.o: $(ROOT)/arch/gfx1201/runtime/kfd_hotswap.asm $(HOST_INC) | $(BUILD)
	$(NASM) $(NASM_INC) $(NASM_FLAGS) $< -o $@
$(BUILD)/hotswap_core.o: $(ROOT)/hotswap/hotswap_core.asm $(HOST_INC) | $(BUILD)
	$(NASM) $(NASM_INC) $(NASM_FLAGS) $< -o $@
$(BUILD)/kfd_hotswap_test.o: kfd_hotswap_test.asm $(HOST_INC) $(BUNDLES) $(RECEIPTS) | $(BUILD)
	$(NASM) $(NASM_INC) $(NASM_FLAGS) $< -o $@

$(BUILD)/kfd_hotswap_test: $(OBJS)
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

verify: $(BUNDLES) $(RECEIPTS) $(BUILD)/kfd_hotswap_test
	@for g in $(GENS); do \
		$(KBUNDLE) check --target gfx1201 $(BACKEND) --receipt $(BUILD)/k_hs_gen$$g.rcpt \
			$(BUILD)/k_hs_gen$$g.kbn || exit 1; \
		$(PYTHON) $(ROOT)/toolchain/verify/amdgpu.py --strict --objdump $(OBJDUMP) --skip-desc 256 \
			$(BUILD)/k_hs_gen$$g.kbn > $(BUILD)/k_hs_gen$$g.listing || exit 1; \
		tail -n 1 $(BUILD)/k_hs_gen$$g.listing; \
	done
	! $(READELF) -lW $(BUILD)/kfd_hotswap_test | grep -q INTERP
	$(READELF) -lW $(BUILD)/kfd_hotswap_test | grep GNU_STACK | grep -qv RWE
	@echo "kfd_hotswap_test: static, no interpreter, non-executable stack"

# CPU-only: the same host objects, assembled with -DKFD_SIM (system calls go to the device model),
# linked into a shared object and driven by hs_sim.py against a pessimistic PM4 + gfx1201 model.
$(BUILD)/sim/kfd.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(HOST_INC) | $(BUILD)/sim
	$(NASM) -DKFD_SIM $(NASM_INC) $(NASM_FLAGS) $< -o $@
$(BUILD)/sim/ring16k_kfd.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(HOST_INC) | $(BUILD)/sim
	$(NASM) -DKFD_SIM -DKFD_RING_SIZE=0x4000 $(NASM_INC) $(NASM_FLAGS) $< -o $@
$(BUILD)/sim/kfd_hotswap.o: $(ROOT)/arch/gfx1201/runtime/kfd_hotswap.asm $(HOST_INC) | $(BUILD)/sim
	$(NASM) -DKFD_SIM $(NASM_INC) $(NASM_FLAGS) $< -o $@
$(BUILD)/sim/hotswap_core.o: $(ROOT)/hotswap/hotswap_core.asm $(HOST_INC) | $(BUILD)/sim
	$(NASM) -DKFD_SIM $(NASM_INC) $(NASM_FLAGS) $< -o $@
$(BUILD)/sim/kfd_hotswap_test.o: kfd_hotswap_test.asm $(HOST_INC) $(BUNDLES) $(RECEIPTS) | $(BUILD)/sim
	$(NASM) -DKFD_SIM $(NASM_INC) $(NASM_FLAGS) $< -o $@
$(BUILD)/sim/kfd_sim_glue.o: kfd_sim_glue.asm | $(BUILD)/sim
	$(NASM) $(NASM_FLAGS) $< -o $@
$(BUILD)/sim/libkfd_hotswap_sim.so: $(SIM_OBJS)
	$(LD) -shared -Bsymbolic -z noexecstack -o $@ $^
$(BUILD)/sim/libkfd_hotswap_ring16k.so: $(RING_OBJS)
	$(LD) -shared -Bsymbolic -z noexecstack -o $@ $^

test: $(BUILD)/sim/libkfd_hotswap_sim.so $(BUILD)/sim/libkfd_hotswap_ring16k.so $(BUNDLES) $(RECEIPTS)
	$(PYTHON) $(ROOT)/hotswap/tests/gfx12_pm4.py
	$(PYTHON) hs_sim.py --lib $(BUILD)/sim/libkfd_hotswap_sim.so --ring-lib $(BUILD)/sim/libkfd_hotswap_ring16k.so \
		--objdump $(OBJDUMP)

run: $(BUILD)/kfd_hotswap_test
	./$(BUILD)/kfd_hotswap_test

clean:
	rm -rf $(BUILD)
