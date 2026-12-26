# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# DSv4.1 step executor (E3-X). `test` and `dry` are CPU only (fake kfd); `gpu` is for the GPU window.
CC ?= cc
PLAN = ../plan
E24A_INC = ../../e24a
MOE_INC = ../../kernels
FLASH_DIR = ../..
BLOBS = ../../hc/hc_build ../gemm_build ../opus_build \
        ../../build \
        ../../e24a/build \
        ../../e24b/build \
        ../../build/index ../../build/head
FIX = ../smoke/cases/l0_attn.bin
# negative tests: the hc blob dir without the push builds (nopush) or without the tg16 push build (notg16)
NOHC = $(filter-out ../../hc/hc_build,$(BLOBS))
LUT = ../loader/engram_lut.u32
E24B = ../../e24b
# text/dsv41_text.{c,h}: step/meta2 (SHA256 dad349c552f3 / 8d5f25af3cdb)
TEXT_SRC = text/dsv41_text.c $(FLASH_DIR)/dsv41_advance.c $(FLASH_DIR)/dsv41_attention_rows.c $(E24B)/dsv41_engram_host.c
CFLAGS = -O2 -std=c11 -Wall -Wextra -Werror -I$(PLAN) -I$(E24A_INC) -I$(MOE_INC) -I$(FLASH_DIR)
ENGINE = dsv41_engine.c dsv41_engine.h $(PLAN)/plan_all.o
OBJS = $(PLAN)/plan_all.o

test: test_engine test_engine_l0_dry test_engine_text test_kvmem test_text_window $(FIX) nopush notg16
	./test_text_window
	./test_engine $(BLOBS)
	DSV41_SEAM_PUSH=1 ./test_engine $(BLOBS) > push.log 2>&1
	grep -x "ENGINE_OK" push.log
	rc=0; DSV41_SEAM_PUSH=1 ./test_engine nopush $(NOHC) > push_missing.log 2>&1 || rc=$$?; test "$$rc" -eq 1
	grep -Fxq "  FAIL seam push blobs not loaded" push_missing.log && echo "push on without the _push blobs: caught PASS"
	DSV41_SEAM_PUSH=1 DSV41_SEAM_TG16=1 ./test_engine $(BLOBS) > tg16.log 2>&1
	grep -x "ENGINE_OK" tg16.log
	rc=0; DSV41_SEAM_PUSH=1 DSV41_SEAM_TG16=1 ./test_engine notg16 $(NOHC) > tg16_missing.log 2>&1 || rc=$$?; test "$$rc" -eq 1
	grep -Fxq "  FAIL seam tg16 blob not loaded" tg16_missing.log && echo "tg16 on without the _tg16_push blob: caught PASS"
	rc=0; DSV41_SEAM_PUSH=0 DSV41_SEAM_TG16=1 ./test_engine $(BLOBS) > tg16_nopush.log 2>&1 || rc=$$?; test "$$rc" -eq 1
	grep -Fxq "  FAIL seam tg16 blob not loaded" tg16_nopush.log && grep -Fxq "  FAIL seam tg16 without push" tg16_nopush.log && echo "tg16 on without push: caught PASS"
	DSV41_KV4=1 ./test_kvmem $(BLOBS) > kv4.log 2>&1
	grep -x "KVMEM_OK" kv4.log
	DSV41_EARLY_KICK=7 ./test_engine $(BLOBS) > early_kick.log
	grep -q "^ENGINE_OK" early_kick.log && grep "early kick checked" early_kick.log
	./test_kvmem $(BLOBS)
	./test_engine_text $(LUT) $(BLOBS)
	ENGINE_THREADS=1 ./test_engine_text $(LUT) $(BLOBS)
	ENGINE_READBACK=1 ENGINE_THREADS=1 ./test_engine_text $(LUT) $(BLOBS)
	rc=0; ENGINE_READBACK=1 RB_MUTATE=1 ./test_engine_text $(LUT) $(BLOBS) > rb_mutate.log 2>&1 || rc=$$?; test "$$rc" -eq 1
	grep -q "^ENGINE_TEXT_FAIL (" rb_mutate.log && echo "mutation readback copies not run: caught PASS"
	./test_engine_l0_dry $(FIX) $(BLOBS) --dry

nopush notg16: $(wildcard ../../hc/hc_build/*.bin)
	rm -rf $@ && mkdir $@ && cp ../../hc/hc_build/*.bin $@/
	if [ $@ = nopush ]; then rm -f $@/*_push.bin; else rm -f $@/*_tg16_push.bin; fi

dry: test_engine_l0_dry $(FIX)
	./test_engine_l0_dry $(FIX) $(BLOBS) --dry

# GPU window only: layer-0 attention through planner + builders + executor on GPU 0
gpu: test_engine_l0
	./test_engine_l0 $(FIX) $(BLOBS)

$(PLAN)/plan_all.o:
	$(MAKE) -C $(PLAN) plan_all.o

../smoke/kfd_mgpu.o:
	$(MAKE) -C ../smoke kfd_mgpu.o

test_engine: test_engine.c fake_kfd.c fake_kfd.h $(ENGINE)
	$(CC) $(CFLAGS) -o $@ test_engine.c dsv41_engine.c fake_kfd.c $(OBJS) -lm -lpthread

text_objs.o: $(TEXT_SRC) text/dsv41_text.h
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -I$(PLAN) -I$(E24A_INC) -I$(E24B) -I$(MOE_INC) -I$(FLASH_DIR) -c text/dsv41_text.c -o text_t.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -I$(PLAN) -I$(E24A_INC) -I$(E24B) -I$(MOE_INC) -I$(FLASH_DIR) -c $(FLASH_DIR)/dsv41_advance.c -o text_a.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -I$(PLAN) -I$(E24A_INC) -I$(E24B) -I$(MOE_INC) -I$(FLASH_DIR) -c $(FLASH_DIR)/dsv41_attention_rows.c -o text_r.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -I$(PLAN) -I$(E24A_INC) -I$(E24B) -I$(MOE_INC) -I$(FLASH_DIR) -c $(E24B)/dsv41_engram_host.c -o text_e.o
	ld -r text_t.o text_a.o text_r.o text_e.o -o $@

test_engine_text: test_engine_text.c dsv41_engine_text.c dsv41_engine_text.h fake_kfd.c fake_kfd.h text_objs.o $(ENGINE) ../offload/seg_copy_cpu.o
	$(CC) $(CFLAGS) -I$(E24B) -o $@ test_engine_text.c dsv41_engine_text.c dsv41_engine.c fake_kfd.c text_objs.o ../offload/seg_copy_cpu.o $(OBJS) -lm -lpthread -lstdc++

# differential test of the text SWA window check (hash vs the original scan)
test_text_window: test_text_window.c text/dsv41_text.c text/dsv41_text.h
	$(CC) $(CFLAGS) -I$(E24B) -Itext -o $@ test_text_window.c $(FLASH_DIR)/dsv41_advance.c $(FLASH_DIR)/dsv41_attention_rows.c $(E24B)/dsv41_engram_host.c $(OBJS) -lm

../offload/seg_copy_cpu.o:
	$(MAKE) -C ../offload seg_copy_cpu.o

test_kvmem: test_kvmem.c dsv41_kvmem.c dsv41_kvmem.h ../offload/dsv41_kv_xfer.c fake_kfd.c $(ENGINE)
	$(CC) $(CFLAGS) -I$(E24B) -o $@ test_kvmem.c dsv41_kvmem.c dsv41_engine.c ../offload/dsv41_kv_xfer.c fake_kfd.c $(OBJS) -lm -lpthread

test_engine_l0_dry: test_engine_l0.c fake_kfd.c fake_kfd.h $(ENGINE)
	$(CC) $(CFLAGS) -DFAKE_KFD -o $@ test_engine_l0.c dsv41_engine.c fake_kfd.c $(OBJS) -lm -lpthread

test_engine_l0: test_engine_l0.c $(ENGINE) ../smoke/kfd_mgpu.o
	$(CC) $(CFLAGS) -no-pie -o $@ test_engine_l0.c dsv41_engine.c ../smoke/kfd_mgpu.o $(OBJS) -lm -lpthread

$(FIX):
	$(MAKE) -C ../smoke cases/l0_attn.bin

.PHONY: test dry gpu $(PLAN)/plan_all.o ../smoke/kfd_mgpu.o
