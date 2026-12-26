# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# DSv4.1 hc seam: CPU workgroup simulation (any time) and GPU check (GPU window only).
PLASM ?= ../../../../../..
NASM  ?= nasm
CC    ?= cc
RT     = $(PLASM)/arch/gfx1250/runtime
NASM_INC = -I$(RT)/ -I$(PLASM)/arch/gfx1250/tools/ -I$(PLASM)/tools/prof/
SRC    = ../hc_src/dsv41_hc_seam.cpp
BLOB   = ../hc_build/k_dsv41_hc_seam.bin
PBLOB  = ../hc_build/k_dsv41_ar_push.bin

MOE_TASKS ?= ../../kernels/dsv41_moe_dispatch.c
RBLOB  = ../hc_build/k_dsv41_router.bin

cpu: libhcseam_cpu.so librouter_cpu.so libmoetasks.so libarpush_cpu.so
	python3 -I test_hc_seam.py
	python3 -I test_router.py

libarpush_cpu.so: ../hc_src/dsv41_ar_push.cpp
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -DPUSH_CPU -shared -fPIC -o $@ $<

librouter_cpu.so: ../hc_src/dsv41_router.cpp ../hc_src/dsv41_router.h ../hc_src/dsv41_router_tail.h ../hc_src/dsv41_router_wave_cpu.h
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-unknown-pragmas -DRT_CPU -shared -fPIC -o $@ $<
librouter_cpu_m16.so: ../hc_src/dsv41_router.cpp ../hc_src/dsv41_router.h ../hc_src/dsv41_router_tail.h ../hc_src/dsv41_router_wave_cpu.h
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-unknown-pragmas -DRT_CPU -DRT_MAX_M=16 -shared -fPIC -o $@ $<
# the m16 build's CPU suite (M <= 16 cases)
router-m16: librouter_cpu_m16.so libmoetasks.so libhcseam_cpu.so
	RT_M16=1 python3 -I test_router.py

# the MoE task-list builder (E2-1), the reference for the router's task list
libmoetasks.so: $(MOE_TASKS)
	gcc -O2 -fPIC -shared -o $@ $< -lm

libhcseam_cpu.so: $(SRC) ../hc_src/dsv41_hc_seam.h ../hc_src/dsv41_router_wave_cpu.h
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-unknown-pragmas -DHC_CPU -shared -fPIC -o $@ $(SRC)
libhcseam_cpu_tg1.so: $(SRC) ../hc_src/dsv41_hc_seam.h ../hc_src/dsv41_router_wave_cpu.h
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-unknown-pragmas -DHC_CPU -DHC_TG=1 -shared -fPIC -o $@ $(SRC)
libhcseam_cpu_tg2.so: $(SRC) ../hc_src/dsv41_hc_seam.h ../hc_src/dsv41_router_wave_cpu.h
	g++ -O2 -std=c++17 -Wall -Wextra -Werror -Wno-unknown-pragmas -DHC_CPU -DHC_TG=2 -shared -fPIC -o $@ $(SRC)
seam-tg2: libhcseam_cpu_tg2.so libarpush_cpu.so bitexact/libref.so
	HC_TG=2 python3 -I test_hc_seam.py
	HC_TG=2 python3 -I bitexact/cmp_seam.py
# 1-token groups: the CPU suite, then byte-for-byte against the TG=4 morning reference
seam-tg1: libhcseam_cpu_tg1.so libarpush_cpu.so bitexact/libref.so
	HC_TG=1 python3 -I test_hc_seam.py
	HC_TG=1 python3 -I bitexact/cmp_seam.py

kfd_mgpu.o: $(RT)/kfd_mgpu.asm
	$(NASM) $(NASM_INC) -f elf64 $< -o $@

test_hc_gpu: test_hc_gpu.c kfd_mgpu.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -no-pie -o $@ $^ -lm

test_router_gpu: test_router_gpu.c kfd_mgpu.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -no-pie -o $@ $^ -lm

cases/rt_m6_e384.bin: gen_router_cases.py test_router.py libmoetasks.so
	mkdir -p cases && python3 -I gen_router_cases.py cases

cases/m6_src4.bin: gen_hc_cases.py test_hc_seam.py libhcseam_cpu.so
	mkdir -p cases && python3 -I gen_hc_cases.py cases

dry: test_hc_gpu test_router_gpu cases/m6_src4.bin cases/rt_m6_e384.bin
	./test_hc_gpu $(BLOB) $(filter-out cases/rt_%,$(wildcard cases/*.bin)) --push $(PBLOB) --dry
	./test_router_gpu $(RBLOB) cases/rt_*.bin --dry
	./test_router_gpu ../hc_build/k_dsv41_router_m16.bin cases/rt_*.bin --dry
	./test_router_gpu ../hc_build/k_dsv41_router_big.bin cases/rt_*.bin --big --dry

# GPU window only.
gpu: test_hc_gpu test_router_gpu cases/m6_src4.bin cases/rt_m6_e384.bin
	./test_hc_gpu $(BLOB) $(filter-out cases/rt_%,$(wildcard cases/*.bin)) --push $(PBLOB) --bench 200
	./test_router_gpu $(RBLOB) cases/rt_*.bin --bench 200
	./test_router_gpu ../hc_build/k_dsv41_router_m16.bin cases/rt_*.bin --bench 200

# GPU window only, after the bring-up: the big-M router (prefill), all fixtures incl. M = 300 / 500 / 1024
gpu-big: test_router_gpu cases/rt_m6_e384.bin
	./test_router_gpu ../hc_build/k_dsv41_router_big.bin cases/rt_*.bin --big --bench 50

clean:
	rm -f test_hc_gpu test_router_gpu kfd_mgpu.o libarpush_cpu.so libhcseam_cpu.so librouter_cpu.so libmoetasks.so
.PHONY: cpu dry gpu gpu-big clean

# byte-for-byte A/B of the seam CPU model against the morning reference (speed rewrites must keep every output)
bitexact/libref.so: bitexact/dsv41_hc_seam_ref.cpp ../hc_src/dsv41_hc_seam.h
	g++ -O2 -std=c++17 -Wno-unknown-pragmas -DHC_CPU -I../hc_src -shared -fPIC -o $@ $<
seam-bitexact: libhcseam_cpu.so libarpush_cpu.so bitexact/libref.so
	python3 -I bitexact/cmp_seam.py

.PHONY: seam-poll
seam-poll:
	set -e; for tg in 1 2 4; do \
		$(CXX) -std=c++17 -O2 -Wno-unknown-pragmas -DHC_TG=$$tg -fsanitize=undefined -fno-sanitize-recover=all test_lamport_batch.cpp -o test_lamport_batch$$tg; \
		./test_lamport_batch$$tg; \
	done

# served blobs from the committed asm (hc_src/build.sh regenerates the asm from the C++)
BLOBS = $(patsubst %.asm,%.bin,$(wildcard ../hc_build/k_*.asm))
blobs: $(BLOBS)
../hc_build/%.bin: ../hc_build/%.asm
	$(NASM) -f bin $< -o $@
