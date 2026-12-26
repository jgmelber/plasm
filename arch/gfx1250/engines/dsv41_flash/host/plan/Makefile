# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# DSv4.1 step planner (E3) and kernarg builders (E3-K): CPU checks only.
# With index3 (combined.patch): DSpark draft bind, index plan and compression tables from tree.
CC ?= cc
BLOBS = ../../hc/hc_build ../gemm_build ../opus_build \
        ../../build \
        ../../e24a/build \
        ../../e24b/build \
        ../../build/index ../../build/head
E24A_INC = ../../e24a
MOE_INC = ../../kernels
E24B_INC = ../../e24b
FLASH_DIR = ../..
FREE = -O2 -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin -I. -I$(E24A_INC) -I$(MOE_INC) -I$(FLASH_DIR) -I$(E24B_INC)
KARGS_DEPS = $(MOE_INC)/dsv41_moe_abi.h dsv41_kargs.h dsv41_kargs_abi.h dsv41_step_plan.h ../gemm_src/dsv41_gemm_epi.h \
             ../../hc/hc_src/dsv41_hc_seam.h ../../hc/hc_src/dsv41_router.h $(E24A_INC)/dsv41_e24a_abi.h \
             dsv41_index_step.h index_glue.inc draft_glue.inc append.inc
FLASH_OBJS = draft_bind.o index.o index_plan.o compression.o

test: test_plan test_kargs index_test index_validate index_resume_test test_index_tiles test_index_tiles_san
	./test_index_tiles
	./test_index_tiles_san
	./test_plan $(BLOBS)
	./test_kargs
	DSV41_SEAM_TG1=1 ./test_kargs
	DSV41_SEAM_TG2=1 ./test_kargs
	DSV41_SEAM_TG1=1 DSV41_SEAM_TG2=1 ./test_kargs
	DSV41_SEAM_TG1=1 DSV41_SEAM_TG2=1 DSV41_SEAM_TG16=1 ./test_kargs
	DSV41_KV4=1 ./test_kargs
	./index_test
	./index_validate
	./index_resume_test

# index3 suites (index_test asserts grid 0 for unbuilt launches)
index_test: index_test.c plan_all.o
	$(CC) $(FREE) -o $@ $^
index_validate: index_validate.c plan_all.o
	$(CC) $(FREE) -o $@ $^
index_resume_test: index_resume_test.c index_test.c plan_all.o $(E24A_INC)/dsv41_e24a_host.c
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -I. -I$(E24A_INC) -I$(MOE_INC) -I$(FLASH_DIR) -I$(E24B_INC) -o $@ index_resume_test.c plan_all.o $(E24A_INC)/dsv41_e24a_host.c -lm

# the planner and the builders are freestanding: no libc symbols allowed
plan.o: dsv41_step_plan.c dsv41_step_plan.h
	$(CC) $(FREE) -c -o $@ $<
	sh nm_clean.sh $@

draft_bind.o: $(FLASH_DIR)/dsv41_draft_bind.c
	$(CC) $(FREE) -c -o $@ $<
index.o: $(FLASH_DIR)/dsv41_index.c
	$(CC) $(FREE) -c -o $@ $<
index_plan.o: $(FLASH_DIR)/dsv41_index_plan.c
	$(CC) $(FREE) -c -o $@ $<
compression.o: $(FLASH_DIR)/dsv41_compression.c
	$(CC) $(FREE) -c -o $@ $<

kargs.o: dsv41_kargs.c $(KARGS_DEPS) plan.o $(FLASH_OBJS)
	$(CC) $(FREE) -c -o $@ $<

# one relocatable object for the engine: planner + builders + index/draft; no undefined symbols
test_index_tiles: test_index_tiles.c ref_index_tiles.inc $(FLASH_DIR)/dsv41_index.c $(FLASH_DIR)/dsv41_index.h
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -I. -I$(FLASH_DIR) -o $@ test_index_tiles.c $(FLASH_DIR)/dsv41_index.c

test_index_tiles_san: test_index_tiles.c ref_index_tiles.inc $(FLASH_DIR)/dsv41_index.c $(FLASH_DIR)/dsv41_index.h
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined,bounds -fno-sanitize-recover=all -I. -I$(FLASH_DIR) -o $@ test_index_tiles.c $(FLASH_DIR)/dsv41_index.c

plan_all.o: plan.o kargs.o $(FLASH_OBJS)
	ld -r -o $@ plan.o kargs.o $(FLASH_OBJS)
	sh nm_clean.sh $@

test_plan: test_plan.c plan_all.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -I. -I$(FLASH_DIR) -o $@ $^

test_kargs: test_kargs.c plan_all.o
	$(CC) -O2 -std=c11 -Wall -Wextra -Werror -I. -I$(E24A_INC) -I$(MOE_INC) -I$(FLASH_DIR) -I$(E24B_INC) -o $@ $^

.PHONY: test
