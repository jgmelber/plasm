# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root.

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1201/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/ -I../llama3/kernels/
BUILD := build
MAX_SEQ ?= 32768
MAX_SLOTS ?= 16
DF_B ?= 16
# DFlash-2 block size of the TP engines: verify all-reduce traffic grows with the
# block, and 8 measured best on 4x R9700 (greedy code/prose, 512 tokens).
TP_DF_B ?= 8
# Concurrent requests of a TP server replica
TP_SLOTS ?= 16
OBJDUMP ?= $(if $(wildcard /opt/rocm/llvm/bin/llvm-objdump),/opt/rocm/llvm/bin/llvm-objdump,$(if $(wildcard /usr/lib/llvm-21/bin/llvm-objdump),/usr/lib/llvm-21/bin/llvm-objdump,$(shell command -v llvm-objdump-21 || command -v llvm-objdump)))

KERNELS := k_rmsnorm_q8 k_postnorm_res_prenorm_q8 k_q4k_wmma_b16 k_q4k_wmma_pf \
           k_q4k_wmma_pf_gu k_embed_q4k k_qk_norm_rope_kv k_qk_norm_rope_kv_kv8 \
           k_gqa_gate_q8 k_gqa_gate_q8_kv8 k_gqa_wmma_pf \
           k_gqa_wmma_pf_i8 k_gqa_wmma_pf_kv8 k_gqa_wmma_pf_i8_kv8 \
           k_gqa_splitkv_s1 k_gqa_splitkv_s1_i8 k_gqa_splitkv_s1_kv8 k_gqa_splitkv_s1_i8_kv8 \
           k_gqa_splitkv_s2 k_swiglu_q8 \
           k_lmhead_q4k_argmax k_argmax_partials k_gqa_dec_sk_s1 k_gqa_dec_sk_s1_i8 \
           k_gqa_dec_sk_s1_kv8 k_gqa_dec_sk_s1_i8_kv8 k_gqa_dec_sk_s2 k_gather_rows k_row_nll \
           k_df_concat_q8 k_df_bf16_mm k_df_bf16_mm_i8 k_df_dyn_conv_q8 \
           k_df_qk_rope_kv k_df_noncausal_gqa_q8 k_df_topk16_s1 k_df_topk16_s2 \
           k_logit_sample k_ar_sandwich_q8 k_q4k_wmma_sk
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

DEFS := -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=$(MAX_SLOTS) -DDF_B=$(DF_B) $(EXTRA_DEFS)

# Tensor-parallel engines: muse_glimmer_tp<N> drives N GPUs in one process.
TP_SIZES := 1 2 4 8
TP_KERNELS := k_qk_norm_rope_kv k_gqa_gate_q8 k_swiglu_q8 k_gqa_splitkv_s1 k_gqa_splitkv_s2
TP_ENGINES := $(patsubst %,$(BUILD)/muse_glimmer_tp%,$(TP_SIZES)) $(patsubst %,$(BUILD)/muse_glimmer_tp%_serve,$(TP_SIZES))
TP_KERNEL_BINS := $(foreach n,$(TP_SIZES),$(TP_KERNELS:%=$(BUILD)/tp$(n)/%.bin))
HOST_FLAGS := $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1201/runtime -I. -Ikernels -f elf64

.PHONY: all serve tp kernels verify-kernels verify-tp verify clean

all: $(BUILD)/muse_glimmer_kfd $(BUILD)/muse_glimmer_kfd_cb $(TP_ENGINES)

tp: $(TP_ENGINES)

serve: $(BUILD)/muse_glimmer_kfd_cb

kernels: $(KERNEL_BINS)

$(BUILD):
	mkdir -p $@

# Make does not track changes in NASM flags. Each stamp holds the flags of the last build; when
# this invocation's differ, the stamp is remade and everything that depends on it rebuilds, so
# `make KDEFS=-DMG_SAFE_LOADCNT` after a default build rebuilds the kernels, and a new MAX_SEQ /
# MAX_SLOTS / DF_B / EXTRA_DEFS the engine objects, without `make clean`.
KDEFS_STAMP := $(BUILD)/.kdefs.stamp
DEFS_STAMP := $(BUILD)/.defs.stamp
ifneq ($(strip $(KDEFS)),$(strip $(shell cat $(KDEFS_STAMP) 2>/dev/null)))
.PHONY: $(KDEFS_STAMP)
endif
ifneq ($(strip $(DEFS)),$(strip $(shell cat $(DEFS_STAMP) 2>/dev/null)))
.PHONY: $(DEFS_STAMP)
endif
$(KDEFS_STAMP): | $(BUILD)
	@printf '%s\n' '$(KDEFS)' > $@
$(DEFS_STAMP): | $(BUILD)
	@printf '%s\n' '$(DEFS)' > $@

$(BUILD)/%.bin: kernels/%.asm $(wildcard kernels/*.inc) $(ROOT)/toolchain/isa/rdna4_gfx12.inc $(KDEFS_STAMP) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror $(KDEFS) -I kernels -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1201/runtime -f elf64 $< -o $@

$(BUILD)/gguf_muse.o: gguf_muse.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/gguf_muse_cli.o: gguf_muse.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=1 -DDF_B=$(DF_B) $(EXTRA_DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/gguf_dflash2.o: gguf_dflash2.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/gguf_dflash2_cli.o: gguf_dflash2.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(DEFS_STAMP) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=1 -DDF_B=$(DF_B) $(EXTRA_DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/main.o: main.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(DEFS_STAMP) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=1 -DDF_B=$(DF_B) $(EXTRA_DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/main_cb.o: main.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(DEFS_STAMP) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(DEFS) -DSERVE_CB -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/muse_glimmer_kfd: $(BUILD)/main.o $(BUILD)/gguf_muse_cli.o $(BUILD)/gguf_dflash2_cli.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/muse_glimmer_kfd_cb: $(BUILD)/main_cb.o $(BUILD)/gguf_muse.o $(BUILD)/gguf_dflash2.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1201/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1201/runtime -f elf64 $< -o $@

# k_ar_sandwich_q8 includes the llama3 engine's all-reduce stripe macros
$(BUILD)/k_ar_sandwich_q8.bin: ../llama3/kernels/k_lamport_ar_res.asm

$(BUILD)/sample_tp.o: sample_tp.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(HOST_FLAGS) -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=1 -DDF_B=$(TP_DF_B) $< -o $@

define TP_RULES
$(BUILD)/dflash_tp$(1).o: dflash_tp.asm muse_tp.inc muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(KERNEL_BINS) $(BUILD)/tp$(1)/k_swiglu_q8.bin | $(BUILD)
	nasm $(HOST_FLAGS) -DMG_TP=$(1) -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=1 -DDF_B=$(TP_DF_B) $$< -o $$@

$(BUILD)/gguf_dflash2_tp$(1).o: gguf_dflash2.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(HOST_FLAGS) -DMG_TP=$(1) -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=1 -DDF_B=$(TP_DF_B) -DDF_MGPU $$< -o $$@

$(BUILD)/tp$(1)/%.bin: kernels/%.asm $(wildcard kernels/*.inc) $(ROOT)/toolchain/isa/rdna4_gfx12.inc
	mkdir -p $$(@D)
	nasm $(NASM_INC) -Wall -Werror -I kernels -DMG_TP=$(1) -f bin $$< -o $$@

$(BUILD)/main_tp$(1).o: main_tp.asm muse_tp.inc muse_glimmer_consts.inc kernels/mg_tp.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(TP_KERNELS:%=$(BUILD)/tp$(1)/%.bin)
	nasm $(HOST_FLAGS) -DMG_TP=$(1) -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=1 -DDF_B=$(TP_DF_B) $$< -o $$@

$(BUILD)/main_tp$(1)_serve.o: main_tp.asm serve_tp.inc muse_tp.inc muse_glimmer_consts.inc kernels/mg_tp.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(TP_KERNELS:%=$(BUILD)/tp$(1)/%.bin)
	nasm $(HOST_FLAGS) -DMG_TP=$(1) -DTP_SERVE -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=$(TP_SLOTS) -DDF_B=$(TP_DF_B) $$< -o $$@

$(BUILD)/gguf_tp$(1)_s.o: gguf_tp.asm muse_tp.inc muse_glimmer_consts.inc kernels/mg_tp.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(HOST_FLAGS) -DMG_TP=$(1) -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=$(TP_SLOTS) -DDF_B=$(TP_DF_B) $$< -o $$@

$(BUILD)/dflash_tp$(1)_s.o: dflash_tp.asm muse_tp.inc muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(KERNEL_BINS) $(BUILD)/tp$(1)/k_swiglu_q8.bin | $(BUILD)
	nasm $(HOST_FLAGS) -DMG_TP=$(1) -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=$(TP_SLOTS) -DDF_B=$(TP_DF_B) $$< -o $$@

$(BUILD)/gguf_dflash2_tp$(1)_s.o: gguf_dflash2.asm muse_glimmer_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(HOST_FLAGS) -DMG_TP=$(1) -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=$(TP_SLOTS) -DDF_B=$(TP_DF_B) -DDF_MGPU $$< -o $$@

$(BUILD)/muse_glimmer_tp$(1)_serve: $(BUILD)/main_tp$(1)_serve.o $(BUILD)/gguf_tp$(1)_s.o $(BUILD)/sample_tp.o $(BUILD)/dflash_tp$(1)_s.o $(BUILD)/gguf_dflash2_tp$(1)_s.o $(BUILD)/kfd_mgpu.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $$@ $$^

$(BUILD)/gguf_tp$(1).o: gguf_tp.asm muse_tp.inc muse_glimmer_consts.inc kernels/mg_tp.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(HOST_FLAGS) -DMG_TP=$(1) -DMG_MAX_SEQ=$(MAX_SEQ) -DMG_MAX_SLOTS=1 -DDF_B=$(TP_DF_B) $$< -o $$@

$(BUILD)/muse_glimmer_tp$(1): $(BUILD)/main_tp$(1).o $(BUILD)/gguf_tp$(1).o $(BUILD)/sample_tp.o $(BUILD)/dflash_tp$(1).o $(BUILD)/gguf_dflash2_tp$(1).o $(BUILD)/kfd_mgpu.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $$@ $$^
endef
$(foreach n,$(TP_SIZES),$(eval $(call TP_RULES,$(n))))

verify-kernels: $(KERNEL_BINS)
	@for k in $(KERNELS); do \
		out=$$(python3 $(ROOT)/toolchain/verify/amdgpu.py --objdump "$(OBJDUMP)" --skip-desc 256 $(BUILD)/$$k.bin) || exit 1; \
		printf '%s\n' "$$out" | tail -n 1; \
	done

verify: verify-kernels $(BUILD)/muse_glimmer_kfd $(BUILD)/muse_glimmer_kfd_cb
	! readelf -lW $(BUILD)/muse_glimmer_kfd | grep -q INTERP
	readelf -lW $(BUILD)/muse_glimmer_kfd | grep GNU_STACK
	! readelf -lW $(BUILD)/muse_glimmer_kfd_cb | grep -q INTERP
	readelf -lW $(BUILD)/muse_glimmer_kfd_cb | grep GNU_STACK

# verify also covers the per-rank kernel builds (build/tp<N>/) and the TP executables
verify: verify-tp
verify-tp: $(TP_KERNEL_BINS) $(TP_ENGINES)
	@set -e; for bin in $(TP_KERNEL_BINS); do \
		out=$$(python3 $(ROOT)/toolchain/verify/amdgpu.py --objdump "$(OBJDUMP)" --skip-desc 256 $$bin); \
		echo "$$(basename $$(dirname $$bin)): $$(printf '%s\n' "$$out" | tail -n 1)"; \
	done
	@set -e; for program in $(TP_ENGINES); do \
		headers=$$(readelf -lW $$program); \
		if echo "$$headers" | grep -q INTERP; then echo "$$program: INTERP segment"; exit 1; fi; \
		stack=$$(echo "$$headers" | grep 'GNU_STACK.* RW ') || { echo "$$program: no RW GNU_STACK segment"; exit 1; }; \
		echo "$$program: $$stack"; \
	done

clean:
	rm -rf $(BUILD)
