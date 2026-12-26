# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# DSv4.1 layer-0 attention smoke test on one GPU (4 simulated TP ranks). GPU window only for `gpu`.
PLASM ?= ../../../../../..
NASM ?= nasm
CC    ?= cc
RT     = $(PLASM)/arch/gfx1250/runtime
NASM_INC = -I$(RT)/ -I$(PLASM)/arch/gfx1250/tools/ -I$(PLASM)/tools/prof/
E24A  ?= ../../e24a/build
DIRS   = ../gemm_build ../../hc/hc_build ../opus_build $(E24A)
FIX    = cases/l0_attn.bin

all: test_layer_smoke $(FIX)

kfd_mgpu.o: $(RT)/kfd_mgpu.asm
	$(NASM) $(NASM_INC) -f elf64 $< -o $@

test_layer_smoke: test_layer_smoke.c ../gemm_src/dsv41_gemm_epi.h kfd_mgpu.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -no-pie -o $@ test_layer_smoke.c kfd_mgpu.o -lm

$(FIX): gen_layer_smoke.py
	mkdir -p cases
	OPENBLAS_NUM_THREADS=2 python3 -I gen_layer_smoke.py $@ --check

cpu: $(FIX)
	$(MAKE) -C ../../hc/hc_test libhcseam_cpu.so
	$(MAKE) -C ../gemm_test libgemmepi_cpu.so
	OPENBLAS_NUM_THREADS=2 python3 -I cpu_seam_vs_golden.py $(FIX)
	OPENBLAS_NUM_THREADS=2 python3 -I cpu_epi_vs_golden.py $(FIX)

dry: test_layer_smoke $(FIX)
	./test_layer_smoke $(FIX) $(DIRS) --dry

gpu: test_layer_smoke $(FIX)
	./test_layer_smoke $(FIX) $(DIRS)

.PHONY: all cpu dry gpu
