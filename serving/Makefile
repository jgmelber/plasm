# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
NASM      ?= nasm
CC        ?= gcc
SPX_TP4   ?= 0
EXTRA_NASM :=
ifeq ($(SPX_TP4),1)
EXTRA_NASM += -DMS_SPX_TP4
ifeq ($(CB_H1),1)
EXTRA_NASM += -DCB_H1
endif
endif
NASMFLAGS := -f elf64 -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I. $(EXTRA_NASM)
CFLAGS    := -O2 -Wall -Wextra -Werror -std=c11
PYTHON    ?= python3

CORE_OBJS := http_epoll.o paged_kv.o radix_tree.o scheduler.o kv_host_tier.o kv_offload.o
LIB_OBJS  := $(CORE_OBJS) plasm_serve.o
TEST_OBJS := paged_kv.o radix_tree.o
SCHED_TEST_OBJS := paged_kv.o radix_tree.o scheduler.o
TOOL_OBJS := tool_call.o qwen4_tokenizer.o
TOOL_LIB  := libplasm_tool_call.so
SERVE_BIN := plasm_openai_serve
TOOL_TEST := test_tool_call
CONN_TEST := test_openai_serve_conn
TARGET    := test_serving_phase1
EVICT_TEST := test_scheduler_evict
PREEMPT_TEST := test_scheduler_preempt
SWA_MATCH_TEST := test_radix_swa_match
STALL_TEST := test_http_write_stall
BIG_TEST := test_scheduler_big
RR_TEST := test_scheduler_512
SWA_COMMIT_TEST := test_scheduler_swa_commit
HOST_TIER_TEST := test_kv_host_tier
SWA_PRESSURE_TEST := test_scheduler_swa_pressure
# DSv4.1 window (128 tokens = 8 pages): the host tier, offload and SWA pressure tests link objects
# built with that window (the DSv4.1 server's settings) so the planner and the radix hit rule agree.
HOST_TIER_TEST_OBJS := paged_kv_w128.o radix_tree_w128.o kv_host_tier_w128.o
OFFLOAD_TEST := test_kv_offload
OFFLOAD_TEST_OBJS := $(HOST_TIER_TEST_OBJS) kv_offload_w128.o

%_w128.o: %.asm serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) -DKV_SWA_WINDOW_DEFAULT=128 -DKV_SWA_MAX_PAGES_DEFAULT=8 $< -o $@

.PHONY: all objs test test-sanitize verify-zero-libc clean

all: $(LIB_OBJS) $(TARGET) $(EVICT_TEST) $(PREEMPT_TEST) $(SWA_MATCH_TEST) $(STALL_TEST) $(BIG_TEST) $(RR_TEST) \
     $(SWA_COMMIT_TEST) $(SWA_PRESSURE_TEST) $(HOST_TIER_TEST) $(OFFLOAD_TEST) \
     $(TOOL_OBJS) $(TOOL_LIB) $(SERVE_BIN) $(TOOL_TEST) $(CONN_TEST)

objs: $(LIB_OBJS) $(TOOL_OBJS)

http_epoll.o: http_epoll.asm
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

paged_kv.o: paged_kv.asm serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

radix_tree.o: radix_tree.asm serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

kv_host_tier.o: kv_host_tier.asm serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

kv_offload.o: kv_offload.asm serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

scheduler.o: scheduler.asm scheduler_consts.inc serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) $< -o $@

plasm_serve.o: plasm_serve.c plasm_serve.h
	$(CC) $(CFLAGS) -c $< -o $@

# Tool calling + reasoning (tool_call.c) and the GGUF / Qwen4 BPE tokenizer (qwen4_tokenizer.c): libc only.
tool_call.o: tool_call.c tool_call.h
	$(CC) $(CFLAGS) -c $< -o $@

qwen4_tokenizer.o: qwen4_tokenizer.c qwen4_tokenizer.h qwen4_ucls.h tool_call.h
	$(CC) $(CFLAGS) -c $< -o $@

# ctypes library for openai_proxy.py
$(TOOL_LIB): tool_call.c tool_call.h
	$(CC) $(CFLAGS) -fPIC -shared $< -o $@

plasm_openai_serve.o: plasm_openai_serve.c tool_call.h qwen4_tokenizer.h
	$(CC) $(CFLAGS) -c $< -o $@

# Native OpenAI-compatible HTTP/1.1 + SSE front: sockets and epoll go through http_epoll.o (raw syscalls).
$(SERVE_BIN): plasm_openai_serve.o http_epoll.o $(TOOL_OBJS)
	$(CC) $(CFLAGS) $^ -o $@

$(TOOL_TEST): test_tool_call.c $(TOOL_OBJS)
	$(CC) $(CFLAGS) $< $(TOOL_OBJS) -o $@

# plasm_openai_serve.c's connection handling with the http_epoll.o syscalls mocked (no sockets)
$(CONN_TEST): test_openai_serve_conn.c plasm_openai_serve.c $(TOOL_OBJS)
	$(CC) $(CFLAGS) $< $(TOOL_OBJS) -o $@

$(TARGET): test_serving_phase1.c $(TEST_OBJS)
	$(CC) $(CFLAGS) $< $(TEST_OBJS) -o $@

$(EVICT_TEST): test_scheduler_evict.c $(SCHED_TEST_OBJS)
	$(CC) $(CFLAGS) $< $(SCHED_TEST_OBJS) -o $@

$(PREEMPT_TEST): test_scheduler_preempt.c $(SCHED_TEST_OBJS)
	$(CC) $(CFLAGS) $< $(SCHED_TEST_OBJS) -o $@

$(SWA_MATCH_TEST): test_radix_swa_match.c $(SCHED_TEST_OBJS)
	$(CC) $(CFLAGS) -DWIN=2048u $< $(SCHED_TEST_OBJS) -o $@

$(STALL_TEST): test_http_write_stall.c http_epoll.o
	$(CC) $(CFLAGS) $< http_epoll.o -lpthread -o $@

$(BIG_TEST): test_scheduler_big.c $(SCHED_TEST_OBJS)
	$(CC) $(CFLAGS) $< $(SCHED_TEST_OBJS) -o $@

scheduler_512_w128.o: scheduler.asm scheduler_consts.inc serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) -DSCHED_MAX_REQS=512 -DKV_SWA_WINDOW_DEFAULT=128 -DKV_SWA_MAX_PAGES_DEFAULT=8 $< -o $@

$(RR_TEST): test_scheduler_big.c paged_kv_w128.o radix_tree_w128.o scheduler_512_w128.o
	$(CC) $(CFLAGS) -DSCHED_MAX_REQS=512 $^ -o $@

$(HOST_TIER_TEST): test_kv_host_tier.c $(HOST_TIER_TEST_OBJS)
	$(CC) $(CFLAGS) -DWIN_PAGES=8 $< $(HOST_TIER_TEST_OBJS) -o $@

$(OFFLOAD_TEST): test_kv_offload.c $(OFFLOAD_TEST_OBJS)
	$(CC) $(CFLAGS) -DWIN_PAGES=8 $< $(OFFLOAD_TEST_OBJS) -o $@

$(SWA_COMMIT_TEST): test_scheduler_swa_commit.c $(SCHED_TEST_OBJS)
	$(CC) $(CFLAGS) $< $(SCHED_TEST_OBJS) -o $@

scheduler_pressure_w128.o: scheduler.asm scheduler_consts.inc serving_consts.inc
	$(NASM) $(NASM_INC) $(NASMFLAGS) -DKV_SWA_WINDOW_DEFAULT=128 -DKV_SWA_MAX_PAGES_DEFAULT=8 $< -o $@

$(SWA_PRESSURE_TEST): test_scheduler_swa_pressure.c paged_kv_w128.o radix_tree_w128.o scheduler_pressure_w128.o
	$(CC) $(CFLAGS) $^ -o $@

test: $(TARGET) $(EVICT_TEST) $(PREEMPT_TEST) $(SWA_MATCH_TEST) $(STALL_TEST) $(BIG_TEST) $(RR_TEST) \
      $(SWA_COMMIT_TEST) $(SWA_PRESSURE_TEST) $(HOST_TIER_TEST) $(OFFLOAD_TEST) \
      $(TOOL_TEST) $(CONN_TEST) $(TOOL_LIB) $(SERVE_BIN)
	./$(TARGET)
	./$(HOST_TIER_TEST)
	./$(OFFLOAD_TEST)
	./$(EVICT_TEST)
	./$(PREEMPT_TEST)
	./$(SWA_MATCH_TEST)
	./$(STALL_TEST)
	./$(BIG_TEST)
	./$(RR_TEST)
	./$(SWA_COMMIT_TEST)
	./$(SWA_PRESSURE_TEST)
	./$(TOOL_TEST)
	./$(CONN_TEST)
	$(PYTHON) -I gen_qwen4_ucls.py --check
	$(PYTHON) -I test_tool_call_cpu.py
	$(MAKE) --no-print-directory test-sanitize

# The C front under AddressSanitizer + UndefinedBehaviorSanitizer (no recovery; leaks fail the run): the unit
# tests, then the CLI and both engine-protocol suites of test_tool_call_cpu.py against the sanitized server.
SAN_DIR   := san
SAN_FLAGS := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra \
             -Werror -std=c11
# libm: a static libasan (e.g. a standalone gcc 14) references signgam from its lgamma interceptors
SAN_LIBS  := -lm
SAN_ENV   := ASAN_OPTIONS=detect_leaks=1:abort_on_error=0:exitcode=86 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1

$(SAN_DIR)/$(TOOL_TEST): test_tool_call.c tool_call.c tool_call.h qwen4_tokenizer.c qwen4_tokenizer.h qwen4_ucls.h
	@mkdir -p $(SAN_DIR)
	$(CC) $(SAN_FLAGS) test_tool_call.c tool_call.c qwen4_tokenizer.c -o $@ $(SAN_LIBS)

$(SAN_DIR)/$(SERVE_BIN): plasm_openai_serve.c tool_call.c tool_call.h qwen4_tokenizer.c qwen4_tokenizer.h qwen4_ucls.h \
                         http_epoll.o
	@mkdir -p $(SAN_DIR)
	$(CC) $(SAN_FLAGS) plasm_openai_serve.c tool_call.c qwen4_tokenizer.c http_epoll.o -o $@ $(SAN_LIBS)

$(SAN_DIR)/$(CONN_TEST): test_openai_serve_conn.c plasm_openai_serve.c tool_call.c tool_call.h qwen4_tokenizer.c \
                          qwen4_tokenizer.h qwen4_ucls.h
	@mkdir -p $(SAN_DIR)
	$(CC) $(SAN_FLAGS) test_openai_serve_conn.c tool_call.c qwen4_tokenizer.c -o $@ $(SAN_LIBS)

test-sanitize: $(SAN_DIR)/$(TOOL_TEST) $(SAN_DIR)/$(CONN_TEST) $(SAN_DIR)/$(SERVE_BIN) $(TOOL_LIB)
	$(SAN_ENV) ./$(SAN_DIR)/$(TOOL_TEST)
	$(SAN_ENV) ./$(SAN_DIR)/$(CONN_TEST)
	$(SAN_ENV) PLASM_OPENAI_SERVE=$(CURDIR)/$(SAN_DIR)/$(SERVE_BIN) TOOL_CALL_ONLY='^(cli|stdin|cb)/' \
		$(PYTHON) -I test_tool_call_cpu.py

# Audited libc imports (exact names, nothing else). Fortified variants are listed one by one. The lists are
# wrapped, and make joins wrapped lines with a space: NOSP drops those spaces from the regex.
EMPTY     :=
NOSP       = $(subst $(EMPTY) $(EMPTY),,$(1))
FORTIFY   := __memcpy_chk|__memmove_chk|__memset_chk|__snprintf_chk|__vsnprintf_chk|__stack_chk_fail
# tool_call.o / qwen4_tokenizer.o: memory, strings, formatting, and file mapping (the GGUF vocabulary).
TOOL_LIBC := $(call NOSP,abort|calloc|free|malloc|realloc|qsort|memchr|memcmp|memcpy|memmove|memset|strcmp|strlen|strncmp|\
             strstr|strtod|snprintf|vsnprintf|fwrite|stderr|open|open64|close|fstat|fstat64|stat|stat64|mmap|mmap64|\
             munmap|opendir|readdir|readdir64|closedir|__errno_location|$(FORTIFY))
# plasm_openai_serve.o: no libc network or socket IO at all (sockets and epoll are http_epoll.o's raw syscalls);
# only the engine child process (fork, pipe2, dup2, execv, waitpid, kill), time, randomness and strings.
SERVE_LIBC := $(call NOSP,_exit|abort|calloc|free|malloc|realloc|clock_gettime|time|gmtime_r|strftime|nanosleep|close|dup2|\
              execv|fcntl|fork|getenv|setenv|getpid|getrandom|kill|pipe2|sigaction|signal|waitpid|memchr|memcmp|\
              memcpy|memmem|memmove|memset|snprintf|vsnprintf|strchr|strcmp|strdup|strlen|strncasecmp|strpbrk|strtod|\
              strtol|__isoc23_strtol|__isoc99_strtol|$(FORTIFY))

verify-zero-libc: $(CORE_OBJS) $(TOOL_OBJS) plasm_openai_serve.o
	@for f in $(CORE_OBJS); do \
		ext=$$(nm -u "$$f" | awk '{print $$2}' | grep -Ev '^(kv_|radix_|sched_|plasm_|host_tier_)' || true); \
		if [ -n "$$ext" ]; then \
			echo "ERROR: $$f has unexpected external symbols: $$ext"; \
			exit 1; \
		fi; \
	done
	@echo "ZERO_LIBC_OK: $(CORE_OBJS)"
	@for f in $(TOOL_OBJS); do \
		ext=$$(nm -u "$$f" | awk '{print $$2}' | grep -Ev '^($(TOOL_LIBC)|plasm_[a-z0-9_]+)$$' || true); \
		if [ -n "$$ext" ]; then \
			echo "ERROR: $$f imports more than the audited libc subset: $$ext"; \
			exit 1; \
		fi; \
	done
	@ext=$$(nm -u plasm_openai_serve.o | awk '{print $$2}' | grep -Ev '^($(SERVE_LIBC)|plasm_[a-z0-9_]+)$$' || true); \
	if [ -n "$$ext" ]; then \
		echo "ERROR: plasm_openai_serve.o imports more than the audited libc subset: $$ext"; \
		exit 1; \
	fi
	@echo "LIBC_SUBSET_OK: $(TOOL_OBJS) plasm_openai_serve.o (network IO via http_epoll.o)"

clean:
	rm -f $(LIB_OBJS) $(TARGET) $(EVICT_TEST) $(PREEMPT_TEST) $(SWA_MATCH_TEST) $(STALL_TEST) $(BIG_TEST) \
		$(RR_TEST) $(SWA_COMMIT_TEST) $(SWA_PRESSURE_TEST) $(HOST_TIER_TEST) $(HOST_TIER_TEST_OBJS) \
		$(OFFLOAD_TEST) kv_offload_w128.o scheduler_pressure_w128.o scheduler_512_w128.o \
		$(TOOL_OBJS) $(TOOL_LIB) $(SERVE_BIN) plasm_openai_serve.o $(TOOL_TEST) $(CONN_TEST)
	rm -rf $(SAN_DIR)
