# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# GPU check of the imported DSv4.1 H=16 attention kernel (needs the GPU window to run).
PLASM ?= ../../../../../..
NASM  ?= nasm
CC    ?= cc
RT     = $(PLASM)/arch/gfx1250/runtime
NASM_INC = -I$(RT)/ -I$(PLASM)/arch/gfx1250/tools/ -I$(PLASM)/tools/prof/

all: test_attn_gpu cases/b1_full.bin

kfd_mgpu.o: $(RT)/kfd_mgpu.asm
	$(NASM) $(NASM_INC) -f elf64 $< -o $@

test_attn_gpu: test_attn_gpu.c kfd_mgpu.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -no-pie -o $@ $^ -lm

cases/b1_full.bin: gen_attn_case.py
	mkdir -p cases && python3 -I gen_attn_case.py cases

KBIN = ../opus_build/k_dsv41_attn_a8w8_h16.bin
dry: all
	./test_attn_gpu $(KBIN) cases/*.bin --dry

# GPU window only.
gpu: all
	./test_attn_gpu $(KBIN) cases/*.bin --bench 200

clean:
	rm -f test_attn_gpu kfd_mgpu.o
.PHONY: all dry gpu clean
