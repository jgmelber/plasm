# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# GPU check of the DSv4.1 small-M MXFP8 GEMM (needs the GPU window to run).
PLASM ?= ../../../../../..
NASM  ?= nasm
CC    ?= cc
RT     = $(PLASM)/arch/gfx1250/runtime
NASM_INC = -I$(RT)/ -I$(PLASM)/arch/gfx1250/tools/ -I$(PLASM)/tools/prof/
BLOBS  = ../gemm_build

all: test_gemm_gpu cases/qkv_a_m6.bin

kfd_mgpu.o: $(RT)/kfd_mgpu.asm
	$(NASM) $(NASM_INC) -f elf64 $< -o $@

test_gemm_gpu: test_gemm_gpu.c gemm_epi_cpu.c ../gemm_src/dsv41_gemm_epi.h kfd_mgpu.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -Wno-unused-function -no-pie -o $@ test_gemm_gpu.c kfd_mgpu.o -lm

# CPU check of the fused epilogues
cpu: libgemmepi_cpu.so
	$(MAKE) -C ../../hc/hc_test libhcseam_cpu.so   # test_gemm_epi imports test_hc_seam, which loads it
	python3 -I test_gemm_epi.py

libgemmepi_cpu.so: gemm_epi_cpu.c ../gemm_src/dsv41_gemm_epi.h
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -Wno-unused-function -shared -fPIC -o $@ $< -lm

cases/qkv_a_m6.bin: gen_gemm_case.py
	mkdir -p cases && python3 -I gen_gemm_case.py cases --emulate

dry: all
	./test_gemm_gpu $(BLOBS) cases/*.bin --dry
	./test_gemm_gpu ../gemm_build cases/*.bin cases_mgrid/*.bin --mgrid --dry

# GPU window only.
gpu: all
	./test_gemm_gpu $(BLOBS) cases/*.bin --bench 200

# GPU window only, after the bring-up: the row-slab build (M > 96) on all fixtures. cases_mgrid/ holds the
# M > 96 fixtures; test_gemm_gpu refuses them without --mgrid, so `gpu` (old blobs) never launches them.
gpu-mgrid: all
	./test_gemm_gpu ../gemm_build cases/*.bin cases_mgrid/*.bin --mgrid --bench 50

# ISA rule: scaled WMMA scale operands come from VGPRs (an SGPR scaleA corrupts results without a fault).
# GEMM_ASM: the asm to check (default gemm_build: the fixed build = the GPU-verified served blobs).
GEMM_ASM ?= ../gemm_build
isa-check:
	python3 -I ../gemm_src/check_wmma_scale_vgpr.py $(GEMM_ASM)/k_dsv41_gemm_mxfp8_*.asm

clean:
	rm -f test_gemm_gpu kfd_mgpu.o
.PHONY: all cpu dry gpu gpu-mgrid isa-check clean
