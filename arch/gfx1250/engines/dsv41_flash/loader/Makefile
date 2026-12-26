# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# Self-contained CPU-only Makefile for E0 TP4 DSv4.1-Flash Model Loader.
# Writes ONLY inside loader/; never modifies parent or sibling workspaces.

CC ?= cc

ROOT_AGY = ..
E24A_DIR = $(ROOT_AGY)/e24a
E24B_DIR = $(ROOT_AGY)/e24b
MOE_DIR  = $(ROOT_AGY)/kernels
CDE_PLAN ?= ../host/plan
CDX_E    ?= ..

INC_LOADER = -I. -I$(ROOT_AGY) -I$(E24B_DIR) -I$(E24A_DIR) -I$(MOE_DIR) -I$(CDE_PLAN) -I$(CDX_E)
CFLAGS     = -O2 -std=c11 -Wall -Wextra -Werror $(INC_LOADER)
FREE_FLAGS = -O2 -std=c11 -Wall -Wextra -Werror -ffreestanding -fno-builtin \
             -I$(CDE_PLAN) -I$(E24A_DIR) -I$(MOE_DIR) -I$(CDX_E) -I$(E24B_DIR)

LOADER_OBJS = dsv41_model_loader.o gu_pack.o dn_pack.o dsv41_weights.o dsv41_engram_host.o
PLAN_OBJS   = plan_step.o plan_kargs.o cdx_draft_bind.o cdx_index.o cdx_index_plan.o cdx_compression.o
MOE_REF_OBJ = dsv41_moe_dispatch.o

BWRAP_CPU_ONLY = bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp -- taskset -c 128-255 nice -n 15

.PHONY: all test test-real-math nm_check clean

all: libdsv41_model_loader.a test_dsv41_model_loader test_loader_real_math

dsv41_model_loader.o: dsv41_model_loader.c dsv41_model_loader.h dense_plane_pack.h $(ROOT_AGY)/dsv41_weights.h $(ROOT_AGY)/dsv41_consts.h $(E24B_DIR)/dsv41_engram_abi.h
	$(CC) $(CFLAGS) -c -o $@ $<

dsv41_weights.o: $(ROOT_AGY)/dsv41_weights.c $(ROOT_AGY)/dsv41_weights.h $(ROOT_AGY)/dsv41_consts.h
	$(CC) -O2 -std=c99 -Wall -Wextra -Werror -I$(ROOT_AGY) -c -o $@ $<

dsv41_engram_host.o: $(E24B_DIR)/dsv41_engram_host.c $(E24B_DIR)/dsv41_engram_abi.h
	$(CC) -O2 -std=c99 -Wall -Wextra -Werror -I$(E24B_DIR) -c -o $@ $<

libdsv41_model_loader.a: $(LOADER_OBJS)
	ar rcs $@ $(LOADER_OBJS)

# Real E3 planner + E3-K kernarg builders + cdx index/draft binders (compiled locally for Test 1 closure)
plan_step.o: $(CDE_PLAN)/dsv41_step_plan.c
	$(CC) $(FREE_FLAGS) -c -o $@ $<

plan_kargs.o: $(CDE_PLAN)/dsv41_kargs.c
	$(CC) $(FREE_FLAGS) -c -o $@ $<

cdx_draft_bind.o: $(CDX_E)/dsv41_draft_bind.c
	$(CC) $(FREE_FLAGS) -c -o $@ $<

cdx_index.o: $(CDX_E)/dsv41_index.c
	$(CC) $(FREE_FLAGS) -c -o $@ $<

cdx_index_plan.o: $(CDX_E)/dsv41_index_plan.c
	$(CC) $(FREE_FLAGS) -c -o $@ $<

cdx_compression.o: $(CDX_E)/dsv41_compression.c
	$(CC) $(FREE_FLAGS) -c -o $@ $<

dsv41_moe_dispatch.o: $(MOE_DIR)/dsv41_moe_dispatch.c $(MOE_DIR)/dsv41_moe_abi.h
	$(CC) -O2 -std=c99 -Wall -Wextra -Werror -I$(MOE_DIR) -c -o $@ $<

test_dsv41_model_loader: test_dsv41_model_loader.c libdsv41_model_loader.a $(PLAN_OBJS)
	$(CC) $(CFLAGS) -o $@ test_dsv41_model_loader.c $(PLAN_OBJS) libdsv41_model_loader.a -lm

test_loader_real_math: test_loader_real_math.c libdsv41_model_loader.a $(PLAN_OBJS) $(MOE_REF_OBJ)
	$(CC) $(CFLAGS) -o $@ test_loader_real_math.c $(PLAN_OBJS) $(MOE_REF_OBJ) libdsv41_model_loader.a -lm

nm_check: dsv41_model_loader.o
	@echo "=== nm -u dsv41_model_loader.o (verifying ZERO GPU/KFD/HIP/DRM symbols) ==="
	@nm -u dsv41_model_loader.o
	@if nm -u dsv41_model_loader.o | grep -iE 'kfd|hip|hsa|rocm|drm|amdgpu|ioctl'; then \
	    echo "ERROR: forbidden GPU/KFD symbol found in dsv41_model_loader.o"; exit 1; \
	fi
	@echo "NM_CLEAN_OK (zero GPU/KFD/HIP/DRM symbols)"

test: nm_check test_dsv41_model_loader
	./test_dsv41_model_loader

test-real-math: nm_check test_loader_real_math
	@if nm -u test_loader_real_math | grep -iE 'kfd|hip|hsa|rocm|drm|amdgpu|ioctl'; then \
	    echo "ERROR: forbidden GPU/KFD symbol found in test_loader_real_math"; exit 1; \
	fi
	$(BWRAP_CPU_ONLY) ./test_loader_real_math

clean:
	rm -f $(LOADER_OBJS) $(PLAN_OBJS) $(MOE_REF_OBJ) libdsv41_model_loader.a test_dsv41_model_loader test_loader_real_math
