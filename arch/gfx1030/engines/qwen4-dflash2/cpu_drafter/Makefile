# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1030/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
ifeq ($(origin CC),default)
CC      := gcc
endif
PLASM_CPU_MARCH ?= native
CFLAGS  := -O3 -march=$(PLASM_CPU_MARCH) -std=gnu11 -Wall -Wextra -Wno-unused-function -pthread
LDFLAGS := -pthread -lm
NASM    := nasm

K_LMHEAD_ASM := ../kernels/k_df_lmhead_q4_0_b7_topk16_r128.asm
K_TOPK2_ASM  := ../kernels/k_df_topk16_s2_r128.asm

all: libdflash2_cpu.a df_cpu_bridge.o df_crt_entry.o bench_dflash2_cpu test_df_cpu_bridge

df_lmhead_kbin.h: $(K_LMHEAD_ASM) $(K_TOPK2_ASM)
	$(NASM) $(NASM_INC) -Wall -Werror -I ../kernels -f bin $(K_LMHEAD_ASM) -o k_df_lmhead_q4_0_b7_topk16_r128.bin
	$(NASM) $(NASM_INC) -Wall -Werror -I ../kernels -f bin $(K_TOPK2_ASM)  -o k_df_topk16_s2_r128.bin
	python3 -c 'import pathlib; \
		b1=pathlib.Path("k_df_lmhead_q4_0_b7_topk16_r128.bin").read_bytes(); \
		b2=pathlib.Path("k_df_topk16_s2_r128.bin").read_bytes(); \
		fmt=lambda n,b: f"static const unsigned char {n}[{len(b)}] = {{" + ",".join(str(x) for x in b) + "};\n"; \
		pathlib.Path("df_lmhead_kbin.h").write_text(fmt("k_df_lmhead_q4_0_b7_topk16_r128_bin",b1)+fmt("k_df_topk16_s2_r128_bin",b2))'
	rm -f k_df_lmhead_q4_0_b7_topk16_r128.bin k_df_topk16_s2_r128.bin

dflash2_cpu.o: dflash2_cpu.c dflash2_cpu.h
	$(CC) $(CFLAGS) -c $< -o $@

df_cpu_bridge.o: df_cpu_bridge.c dflash2_cpu.h df_lmhead_kbin.h
	$(CC) $(CFLAGS) -c $< -o $@

df_crt_entry.o: df_crt_entry.c
	$(CC) $(CFLAGS) -c $< -o $@

libdflash2_cpu.a: dflash2_cpu.o df_cpu_bridge.o
	ar rcs $@ dflash2_cpu.o df_cpu_bridge.o

bench_dflash2_cpu: bench_dflash2_cpu.c libdflash2_cpu.a dflash2_cpu.h
	$(CC) $(CFLAGS) bench_dflash2_cpu.c libdflash2_cpu.a -o $@ $(LDFLAGS)

test_df_cpu_bridge: test_df_cpu_bridge.c libdflash2_cpu.a dflash2_cpu.h
	$(CC) $(CFLAGS) test_df_cpu_bridge.c libdflash2_cpu.a -o $@ $(LDFLAGS)

clean:
	rm -f dflash2_cpu.o df_cpu_bridge.o df_crt_entry.o df_lmhead_kbin.h libdflash2_cpu.a bench_dflash2_cpu test_df_cpu_bridge

.PHONY: all clean
