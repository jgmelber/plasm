# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# DSv4.1 serving core (plasm scheduler + text + step executor). `test` is CPU only (fake kfd).
CC ?= cc
NASM ?= nasm
PLASM = ../../../../../..
SERV = $(PLASM)/serving
NASM_INC = -I$(PLASM)/toolchain/isa/ -I$(PLASM)/tools/prof/ -I$(SERV)/
NASMFLAGS = -f elf64 -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DKV_SWA_WINDOW_DEFAULT=128 -DKV_SWA_MAX_PAGES_DEFAULT=8 -DSCHED_MAX_REQS=512
PLAN = ../plan
ENG = ../engine
E24A_INC = ../../e24a
E24B = ../../e24b
MOE_INC = ../../kernels
FLASH_DIR = ../..
CFLAGS = -O2 -std=c11 -Wall -Wextra -Werror -I$(PLAN) -I$(E24A_INC) -I$(E24B) -I$(MOE_INC) -I$(FLASH_DIR)
LUT = ../loader/engram_lut.u32
BLOBS = ../../hc/hc_build ../gemm_build ../opus_build \
        ../../build \
        ../../e24a/build \
        ../../e24b/build \
        ../../build/index ../../build/head
SCHED_OBJS = paged_kv_w128.o radix_tree_w128.o scheduler_w128.o kv_offload_w128.o kv_host_tier_w128.o

test: test_serve test_http test_http_asan test_offload conf_test/cs_cli
	python3 -I conf_test/test_conf_sched.py conf_test/cs_cli
	python3 -I conf_test/fit_sts.py --selftest
	./test_serve $(LUT) $(BLOBS)
	./test_offload $(LUT) $(BLOBS)
	! OFFLOAD_MUTATE=1 timeout 120 ./test_offload $(LUT) $(BLOBS) > offload_mutate.log 2>&1
	grep -q "FAIL" offload_mutate.log && echo "mutation no idle kick: caught PASS"
	./test_http $(LUT) $(BLOBS)
	DSV41_HTTP_READ_BUDGET=2097152 ./test_http $(LUT) $(BLOBS)
	DSV41_HTTP_READ_BUDGET=1 ./test_http $(LUT) $(BLOBS)
	ASAN_OPTIONS=detect_leaks=1 ./test_http_asan $(LUT) $(BLOBS)
	! SERVE_MUTATE=1 ./test_serve $(LUT) $(BLOBS) > mutate.log 2>&1
	grep -q "request 3" mutate.log && echo "mutation model wrong once for request 3: caught PASS"

%_w128.o: $(SERV)/%.asm $(SERV)/serving_consts.inc $(SERV)/scheduler_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

$(ENG)/text_objs.o:
	$(MAKE) -C $(ENG) text_objs.o

$(PLAN)/plan_all.o:
	$(MAKE) -C $(PLAN) plan_all.o

test_serve: test_serve.c dsv41_serve.c dsv41_offload.c dsv41_serve.h $(SCHED_OBJS) $(ENG)/text_objs.o $(ENG)/dsv41_engine.c $(ENG)/dsv41_engine_text.c $(PLAN)/plan_all.o
	$(CC) $(CFLAGS) -no-pie -o $@ test_serve.c dsv41_serve.c dsv41_offload.c $(ENG)/dsv41_engine.c $(ENG)/dsv41_engine_text.c $(ENG)/fake_kfd.c \
	    $(ENG)/text_objs.o $(PLAN)/plan_all.o $(SCHED_OBJS) -lm -lpthread

http_epoll.o: $(SERV)/http_epoll.asm
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

test_offload: test_offload.c test_serve.c dsv41_serve.c dsv41_serve.h dsv41_offload.c dsv41_offload.h $(SCHED_OBJS) $(ENG)/text_objs.o $(PLAN)/plan_all.o
	$(CC) $(CFLAGS) -no-pie -o $@ test_offload.c dsv41_serve.c dsv41_offload.c $(ENG)/dsv41_engine.c $(ENG)/dsv41_engine_text.c \
	    $(ENG)/fake_kfd.c $(ENG)/text_objs.o $(PLAN)/plan_all.o $(SCHED_OBJS) -lm -lpthread

test_http: test_http.c test_serve.c dsv41_http.c dsv41_http.h dsv41_serve.c dsv41_offload.c dsv41_serve.h $(SCHED_OBJS) http_epoll.o $(ENG)/text_objs.o $(PLAN)/plan_all.o
	$(CC) $(CFLAGS) -D_DEFAULT_SOURCE -no-pie -o $@ test_http.c dsv41_http.c dsv41_serve.c dsv41_offload.c $(ENG)/dsv41_engine.c $(ENG)/dsv41_engine_text.c \
	    $(ENG)/fake_kfd.c $(ENG)/text_objs.o $(PLAN)/plan_all.o $(SCHED_OBJS) http_epoll.o -lm -lpthread

test_http_asan: test_http.c test_serve.c dsv41_http.c dsv41_http.h dsv41_serve.c dsv41_offload.c dsv41_serve.h $(SCHED_OBJS) http_epoll.o $(ENG)/text_objs.o $(PLAN)/plan_all.o
	$(CC) $(CFLAGS) -D_DEFAULT_SOURCE -no-pie -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ test_http.c dsv41_http.c dsv41_serve.c dsv41_offload.c $(ENG)/dsv41_engine.c $(ENG)/dsv41_engine_text.c \
	    $(ENG)/fake_kfd.c $(ENG)/text_objs.o $(PLAN)/plan_all.o $(SCHED_OBJS) http_epoll.o -lm -lpthread

conf_test/cs_cli: conf_test/cs_cli.c dsv41_conf_sched.h
	$(CC) -O2 -Wall -Wextra -Werror -o $@ conf_test/cs_cli.c -lm

.PHONY: test $(PLAN)/plan_all.o

# ---- server: E0 loader + engine + kvmem + serve + http
LDR = ../../loader
SRV_SRC = dsv41_server_main.c dsv41_http.c dsv41_serve.c dsv41_offload.c $(ENG)/dsv41_engine.c $(ENG)/dsv41_engine_text.c $(ENG)/dsv41_kvmem.c \
          ../offload/dsv41_kv_xfer.c ../offload/dsv41_restore_fit.c $(LDR)/dsv41_model_loader.c $(LDR)/gu_pack.c $(LDR)/dn_pack.c
SRV_DEPS = $(SRV_SRC) dsv41_http.h dsv41_serve.h $(LDR)/dsv41_model_loader.h $(LDR)/dense_plane_pack.h $(ENG)/dsv41_kvmem.h dsv41_weights.o \
           $(SCHED_OBJS) http_epoll.o $(ENG)/text_objs.o $(PLAN)/plan_all.o
SRV_FLAGS = $(CFLAGS) -D_DEFAULT_SOURCE -I. -I$(ENG) -I$(LDR) -I../offload -no-pie

dsv41_weights.o: ../../dsv41_weights.c ../../dsv41_weights.h ../../dsv41_consts.h
	$(CC) -O2 -std=c99 -Wall -Wextra -Werror -I../.. -c -o $@ $<

dsv41_server_dry: $(SRV_DEPS) $(ENG)/fake_kfd.c ../offload/seg_copy_cpu.o
	$(CC) $(SRV_FLAGS) -DSV_DRY -o $@ $(SRV_SRC) $(ENG)/fake_kfd.c ../offload/seg_copy_cpu.o -lstdc++ dsv41_weights.o $(ENG)/text_objs.o $(PLAN)/plan_all.o \
	    $(SCHED_OBJS) http_epoll.o -lm -lpthread

dsv41_server: $(SRV_DEPS) ../smoke/kfd_mgpu.o
	$(CC) $(SRV_FLAGS) -o $@ $(SRV_SRC) ../smoke/kfd_mgpu.o dsv41_weights.o $(ENG)/text_objs.o $(PLAN)/plan_all.o \
	    $(SCHED_OBJS) http_epoll.o -lm -lpthread

../smoke/kfd_mgpu.o:
	$(MAKE) -C ../smoke kfd_mgpu.o

# CPU: the dry server on the real checkpoint headers (read only) + 4 concurrent streams (mock device)
DRY_BLOBS = ../big_build:../../hc/hc_build:../gemm_build:../opus_build:../../build:../../e24a/build:../../e24b/build:../../build/index:../../build/head
server-dry-test: dsv41_server_dry
	./server_dry_test.sh $(DRY_BLOBS) $(LUT)

../offload/seg_copy_cpu.o:
	$(MAKE) -C ../offload seg_copy_cpu.o
