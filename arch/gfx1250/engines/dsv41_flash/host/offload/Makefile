# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# DSv4.1 KV offload copy kernel + backend (E4 engine side). `test` and `blob` are CPU only.
NASM ?= nasm
CLANG ?= /opt/rocm/llvm/bin/clang++
FLAGS = -x hip -std=c++20 -O3 --offload-arch=gfx1250 --cuda-device-only --no-gpu-bundle-output -nogpulib -D__HIPCC_RTC__

test: test_kv_xfer k_dsv41_seg_copy.bin
	./test_kv_xfer k_dsv41_seg_copy.bin

blob: k_dsv41_seg_copy.bin

k_dsv41_seg_copy.bin: dsv41_seg_copy.cpp dsv41_seg_copy.h header.txt
	$(CLANG) $(FLAGS) -c dsv41_seg_copy.cpp -o seg_copy.co
	cd .. && NASM=$(NASM) python3 -I ../../../tools/co2plasm.py offload/seg_copy.co k_dsv41_seg_copy \
	    offload/k_dsv41_seg_copy.asm --blob offload/k_dsv41_seg_copy.bin --header offload/header.txt --verify

seg_copy_cpu.o: dsv41_seg_copy.cpp dsv41_seg_copy.h
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -DSEG_CPU -c -o $@ dsv41_seg_copy.cpp

# dsv41_restore_fit.{c,h}: (xfer/, SHA256 4ee12bd0093e / 9e649e128ea3), admission check before restore_begin
test_kv_xfer: test_kv_xfer.c dsv41_kv_xfer.c dsv41_kv_xfer.h dsv41_restore_fit.c dsv41_restore_fit.h seg_copy_cpu.o ../engine/fake_kfd.c ../engine/fake_kfd.h
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -o $@ test_kv_xfer.c dsv41_kv_xfer.c dsv41_restore_fit.c ../engine/fake_kfd.c seg_copy_cpu.o

../smoke/kfd_mgpu.o:
	$(MAKE) -C ../smoke kfd_mgpu.o

test_kv_xfer_gpu: test_kv_xfer.c dsv41_kv_xfer.c dsv41_kv_xfer.h dsv41_restore_fit.c ../smoke/kfd_mgpu.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -DREAL_KFD -no-pie -o $@ test_kv_xfer.c dsv41_kv_xfer.c dsv41_restore_fit.c ../smoke/kfd_mgpu.o

# GPU window only: D2H / H2D through the real queue on GPU 0 (4 virtual ranks)
gpu: test_kv_xfer_gpu k_dsv41_seg_copy.bin
	./test_kv_xfer_gpu k_dsv41_seg_copy.bin

.PHONY: test blob gpu ../smoke/kfd_mgpu.o
