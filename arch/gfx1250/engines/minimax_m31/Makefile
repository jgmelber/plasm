# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1250/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
NASM_INC += -I$(BUILD)/
# Same build switch and executable path in both modes, as in muse_spark.
SPX_TP4 ?= 0
BF16_ACT ?= 0
TP_EXPERTS ?= 0
EXTRA_NASM_FLAGS :=
ifeq ($(SPX_TP4),1)
EXTRA_NASM_FLAGS += -DMM_SPX_TP4
else ifneq ($(SPX_TP4),0)
$(error SPX_TP4 must be 0 or 1)
endif
ifeq ($(BF16_ACT),1)
EXTRA_NASM_FLAGS += -DMM_BF16_ACT
else ifneq ($(BF16_ACT),0)
$(error BF16_ACT must be 0 or 1)
endif
TP_EXPERT_FLAGS :=
ifeq ($(TP_EXPERTS),1)
TP_EXPERT_FLAGS := -DMM_TP_EXPERTS
EXTRA_NASM_FLAGS += $(TP_EXPERT_FLAGS)
else ifneq ($(TP_EXPERTS),0)
$(error TP_EXPERTS must be 0 or 1)
endif
TARGET ?=
ifneq ($(TARGET),)
ARCH := $(TARGET)
endif
ARCH ?= gfx1250
STRICT_NASM_FLAGS :=
ifeq ($(ARCH),gfx1250-strict)
STRICT_NASM_FLAGS := -DGFX1250_STRICT=1
endif
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump

KERNELS := \
	k_embed_bf16 \
	k_rmsnorm_gemma \
	k_gemv_mxfp8 \
	k_gemv_mxfp4 \
	k_gemv_bf16 \
	k_gemv_f32 \
	k_qk_norm_rope_kv \
	k_gqa_decode \
	k_gqa_merge \
	k_swigluoai \
	k_router_topk4 \
	k_allreduce_8gpu_res \
	k_argmax_f32 \
	k_mlp_gu_swigluoai_mxfp8 \
	k_moe_gu_swigluoai_mxfp4 \
	k_moe_dn_accum_mxfp4 \
	k_lamport_ar_8gpu_res

KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))
CHECK_BINS := $(addprefix $(BUILD)/k_math_rate_,4.bin 8.bin 16.bin 32.bin) \
	$(BUILD)/k_read_bw.bin $(addprefix $(BUILD)/k_verify_,6144x6144.bin 6144x3072.bin 1536x6144.bin 6144x768.bin)

.PHONY: all verify clean

all: $(BUILD)/minimax_m31_kfd

$(BUILD):
	mkdir -p $@

# Make does not track changes in NASM flags. Keep the sharding, launch ABI
# and embedded reduction kernel in sync when switching modes without clean.
MODE_DEPS := $(BUILD)/minimax_main.o $(BUILD)/safetensors_minimax.o $(BUILD)/k_allreduce_8gpu_res.bin
MODE_DEPS += $(BUILD)/k_lamport_ar_8gpu_res.bin $(BUILD)/k_moe_gu_swigluoai_mxfp4.bin \
             $(BUILD)/k_moe_dn_accum_mxfp4.bin $(BUILD)/k_gqa_decode.bin \
             $(BUILD)/k_gqa_merge.bin $(BUILD)/k_router_topk4.bin $(BUILD)/k_gemv_mxfp4.bin
$(MODE_DEPS): $(BUILD)/.spx_tp4 $(BUILD)/.bf16_act minimax_parallel.inc
$(MODE_DEPS): private NASM_INC += $(EXTRA_NASM_FLAGS)

.PHONY: FORCE
$(BUILD)/.spx_tp4: FORCE | $(BUILD)
	@if [ "$$(cat $@ 2>/dev/null)" != "$(SPX_TP4)" ]; then echo "$(SPX_TP4)" > $@; fi
$(BUILD)/.bf16_act: FORCE | $(BUILD)
	@if [ "$$(cat $@ 2>/dev/null)" != "$(BF16_ACT)" ]; then echo "$(BF16_ACT)" > $@; fi

$(BUILD)/k_gemv_mxfp4.bin $(BUILD)/k_gemv_mxfp8.bin \
$(BUILD)/k_moe_gu_swigluoai_mxfp4.bin $(BUILD)/k_moe_dn_accum_mxfp4.bin: kernels/mx_dot.inc

$(BUILD)/%.bin: kernels/%.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1250/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -w-unknown-warning -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

$(BUILD)/safetensors_minimax.o: safetensors_minimax.asm minimax_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -w-unknown-warning -I. -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

$(BUILD)/minimax_main.o: minimax_main.asm minimax_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(KERNEL_BINS) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -w-unknown-warning -I. -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

$(BUILD)/http_epoll.o: $(ROOT)/serving/http_epoll.asm | $(BUILD)
	nasm -Wall -Werror -f elf64 $< -o $@

$(BUILD)/serve_c1.o: serve_c1.c $(ROOT)/serving/plasm_serve.h | $(BUILD)
	$(CC) -I$(ROOT)/serving -std=c11 -O2 -Wall -Wextra -Werror -ffreestanding -fno-stack-protector -fno-pie -c $< -o $@

$(BUILD)/minimax_m31_kfd: $(BUILD)/serve_c1.o $(BUILD)/http_epoll.o $(BUILD)/minimax_main.o $(BUILD)/safetensors_minimax.o $(BUILD)/kfd_mgpu.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(CHECK_BINS) $(BUILD)/minimax_m31_kfd
	@for k in $(KERNEL_BINS) $(CHECK_BINS); do \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done
	! readelf -lW $(BUILD)/minimax_m31_kfd | grep -q INTERP
	@echo "STATIC_ELF_OK: $(BUILD)/minimax_m31_kfd"

clean:
	rm -rf $(BUILD)

.PHONY: checks
checks: $(BUILD)/check_gqa $(BUILD)/reference.so $(BUILD)/bench_gemv $(BUILD)/bench_verify $(CHECK_BINS)

$(BUILD)/reference.so: reference.c | $(BUILD)
	$(CC) -O3 -Wall -Wextra -march=native -fopenmp -fPIC -shared $< -lm -o $@

$(BUILD)/bench_gemv: bench_gemv.c reference.c $(BUILD)/kfd_mgpu.o | $(BUILD)
	$(CC) -O3 -Wall -Wextra -march=native -fopenmp -no-pie $^ -lm -o $@

$(BUILD)/k_verify_%.bin: kernels/k_verify_mxfp4.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -DN=$(word 1,$(subst x, ,$*)) -DK=$(word 2,$(subst x, ,$*)) -f bin $< -o $@

$(BUILD)/bench_verify: bench_verify.c $(BUILD)/kfd_mgpu.o | $(BUILD)
	$(CC) -O3 -Wall -Wextra -no-pie $^ -lm -o $@

$(BUILD)/check_gqa: check_gqa.c $(BUILD)/kfd_mgpu.o | $(BUILD)
	$(CC) -O3 -Wall -Wextra -no-pie $^ -lm -o $@

$(BUILD)/k_math_rate_%.bin: kernels/k_math_rate.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -DWIDTH=$* -f bin $< -o $@

# Standalone SPX MXFP8 split-K GEMM kernels with packed panels and loader packing.
MXFP8_FLAGS := $(NASM_INC) $(STRICT_NASM_FLAGS) -DMM_SPX_TP4 -DMM_BF16_ACT -Wall -Werror
T4_MXFP8_FLAGS := $(MXFP8_FLAGS) -DMM_T4_PAGED

MXFP8_BINS := \
	$(BUILD)/k_gemm_mxfp8_linear_batch.bin \
	$(BUILD)/k_gemm_mxfp8_gate_batch.bin \
	$(BUILD)/k_gemm_mxfp8_linear_prefill.bin \
	$(BUILD)/k_gemm_mxfp8_gate_prefill.bin \
	$(BUILD)/k_gemm_mxfp8_bf16.bin \
	$(BUILD)/t4/k_gemm_mxfp8_linear_t4.bin \
	$(BUILD)/t4/k_gemm_mxfp8_gate_t4.bin \
	$(BUILD)/t4/k_gemm_mxfp8_linear8_t4.bin \
	$(BUILD)/t4/k_gemm_mxfp8_gate8_t4.bin \
	$(BUILD)/t4/k_gemm_mxfp8_linear_packed_t4.bin \
	$(BUILD)/t4/k_gemm_mxfp8_gate_packed_t4.bin

$(BUILD)/k_gemm_mxfp8_linear_batch.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/mx_dot.inc kernels/activation.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_BATCH -DMM_CHUNK_ROWS=256 -f bin $< -o $@
$(BUILD)/k_gemm_mxfp8_gate_batch.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/activation.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_BATCH -DSWIGLU -DMM_CHUNK_ROWS=256 -f bin $< -o $@
$(BUILD)/k_gemm_mxfp8_linear_prefill.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/mx_dot.inc kernels/activation.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_gemm_mxfp8_gate_prefill.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/activation.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_PREFILL -DSWIGLU -f bin $< -o $@
$(BUILD)/k_gemm_mxfp8_bf16.bin: kernels/k_gemm_mxfp8_bf16.asm kernels/chunk_attention.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -Ikernels/ -DSWIGLU -f bin $< -o $@
$(BUILD)/t4/k_gemm_mxfp8_linear_t4.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/mx_dot.inc kernels/activation.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_BATCH -f bin $< -o $@
$(BUILD)/t4/k_gemm_mxfp8_gate_t4.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/activation.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_BATCH -DSWIGLU -f bin $< -o $@
$(BUILD)/t4/k_gemm_mxfp8_linear8_t4.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/mx_dot.inc kernels/activation.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_PREFILL -f bin $< -o $@
$(BUILD)/t4/k_gemm_mxfp8_gate8_t4.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/activation.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_PREFILL -DSWIGLU -f bin $< -o $@
$(BUILD)/t4/k_gemm_mxfp8_linear_packed_t4.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/mx_dot.inc kernels/activation.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -DMM_BATCH -DMM_PACKED_STRIDE -f bin $< -o $@
$(BUILD)/t4/k_gemm_mxfp8_gate_packed_t4.bin: kernels/k_gemm_mxfp8_split.asm kernels/chunk_attention.inc kernels/activation.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -DMM_BATCH -DSWIGLU -DMM_PACKED_STRIDE -f bin $< -o $@
$(BUILD)/safetensors_minimax_packed.o: safetensors_minimax.asm minimax_consts.inc moe_pack.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_PREFILL -w-reloc-rel -w-reloc-abs -w-unknown-warning -I. -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

.PHONY: mxfp8-kernels
mxfp8-kernels: $(MXFP8_BINS) $(BUILD)/safetensors_minimax_packed.o
	@for k in $(MXFP8_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done
	python3 $(ROOT)/toolchain/isa/tests/test_gfx1250_wmma.py $(MXFP8_BINS)

# Standalone SPX BF16 head, parallel argmax, GemmaRMSNorm, embed, and F32 GEMV kernels.
HEAD_NORM_BINS := \
	$(BUILD)/k_head_bf16.bin \
	$(BUILD)/k_head_bf16_prefill.bin \
	$(BUILD)/k_argmax_parallel.bin \
	$(BUILD)/k_rmsnorm_gemma_bf16.bin \
	$(BUILD)/k_rmsnorm_gemma_batch.bin \
	$(BUILD)/k_gemv_f32_bf16.bin \
	$(BUILD)/t4/k_head_bf16_t4.bin \
	$(BUILD)/t4/k_rmsnorm_gemma_t4.bin \
	$(BUILD)/t4/k_embed_bf16_t4.bin \
	$(BUILD)/t4/k_gemv_f32_t4.bin

HEAD_NORM_WMMA_BINS := \
	$(BUILD)/k_head_bf16.bin \
	$(BUILD)/k_head_bf16_prefill.bin \
	$(BUILD)/t4/k_head_bf16_t4.bin

$(BUILD)/k_head_bf16.bin: kernels/k_head_bf16.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_head_bf16_prefill.bin: kernels/k_head_bf16.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_argmax_parallel.bin: kernels/k_argmax_parallel.asm | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_rmsnorm_gemma_bf16.bin: kernels/k_rmsnorm_gemma.asm kernels/prefill.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_rmsnorm_gemma_batch.bin: kernels/k_rmsnorm_gemma.asm kernels/prefill.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -DMM_BATCH -DMM_CHUNK_ROWS=256 -f bin $< -o $@
$(BUILD)/k_gemv_f32_bf16.bin: kernels/k_gemv_f32.asm kernels/chunk_attention.inc kernels/prefill.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/t4/k_head_bf16_t4.bin: kernels/k_head_bf16.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/t4/k_rmsnorm_gemma_t4.bin: kernels/k_rmsnorm_gemma.asm kernels/prefill.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/t4/k_embed_bf16_t4.bin: kernels/k_embed_bf16.asm kernels/chunk_attention.inc kernels/prefill.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/t4/k_gemv_f32_t4.bin: kernels/k_gemv_f32.asm kernels/chunk_attention.inc kernels/prefill.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -DMM_BATCH -f bin $< -o $@

.PHONY: head-norm-kernels
head-norm-kernels: $(HEAD_NORM_BINS)
	@for k in $(HEAD_NORM_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done
	python3 $(ROOT)/toolchain/isa/tests/test_gfx1250_wmma.py $(HEAD_NORM_WMMA_BINS)

# Standalone SPX TP4 Lamport all-reduce kernels (fused residual+RMSNorm, unfused, variable-M).
LAMPORT_BINS := \
	$(BUILD)/k_lamport_ar_8gpu_res_prefill.bin \
	$(BUILD)/k_lamport_ar_8gpu_res_batch.bin \
	$(BUILD)/t4/k_lamport_ar_8gpu_res_t4.bin \
	$(BUILD)/t4/k_lamport_ar_8gpu_res_unfused_t4.bin

$(BUILD)/k_lamport_ar_8gpu_res_prefill.bin: kernels/k_lamport_ar_8gpu_res.asm kernels/prefill.inc minimax_parallel.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_lamport_ar_8gpu_res_batch.bin: kernels/k_lamport_ar_8gpu_res.asm kernels/prefill.inc minimax_parallel.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -DMM_BATCH -DMM_CHUNK_ROWS=256 -f bin $< -o $@
$(BUILD)/t4/k_lamport_ar_8gpu_res_t4.bin: kernels/k_lamport_ar_8gpu_res.asm kernels/prefill.inc minimax_parallel.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/t4/k_lamport_ar_8gpu_res_unfused_t4.bin: kernels/k_lamport_ar_8gpu_res.asm kernels/prefill.inc minimax_parallel.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -DMM_T4_UNFUSED_AR -f bin $< -o $@

.PHONY: lamport-kernels
lamport-kernels: $(BUILD)/.spx_tp4 $(BUILD)/.bf16_act $(BUILD)/k_lamport_ar_8gpu_res.bin $(LAMPORT_BINS)
	@for k in $(BUILD)/k_lamport_ar_8gpu_res.bin $(LAMPORT_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done

# Standalone SPX QK-norm/RoPE/KV, KV CoW copy, and sparse index score + top-k kernels.
SPARSE_INDEX_WMMA_BINS := \
	$(BUILD)/k_index_score.bin \
	$(BUILD)/k_index_score_prefill.bin \
	$(BUILD)/k_index_score_wmma.bin \
	$(BUILD)/t4/k_index_score_t4.bin

SPARSE_INDEX_BINS := \
	$(BUILD)/k_qk_norm_rope_kv_spx.bin \
	$(BUILD)/k_qk_norm_rope_kv_prefill.bin \
	$(BUILD)/k_qk_norm_rope_kv_batch.bin \
	$(BUILD)/t4/k_qk_norm_rope_kv_t4.bin \
	$(BUILD)/k_kv_cow_copy.bin \
	$(SPARSE_INDEX_WMMA_BINS) \
	$(BUILD)/k_index_score_f32.bin \
	$(BUILD)/k_index_topk.bin \
	$(BUILD)/k_index_topk_prefill.bin \
	$(BUILD)/k_index_topk_chunk.bin \
	$(BUILD)/k_index_topk_f32.bin

$(BUILD)/k_qk_norm_rope_kv_spx.bin: kernels/k_qk_norm_rope_kv.asm kernels/prefill.inc kernels/activation.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_qk_norm_rope_kv_prefill.bin: kernels/k_qk_norm_rope_kv.asm kernels/prefill.inc kernels/activation.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_qk_norm_rope_kv_batch.bin: kernels/k_qk_norm_rope_kv.asm kernels/prefill.inc kernels/activation.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -DMM_BATCH -DMM_CHUNK_ROWS=256 -f bin $< -o $@
$(BUILD)/t4/k_qk_norm_rope_kv_t4.bin: kernels/k_qk_norm_rope_kv.asm kernels/chunk_attention.inc kernels/activation.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_kv_cow_copy.bin: kernels/k_kv_cow_copy.asm kernels/chunk_attention.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_index_score.bin: kernels/k_index_score_wmma.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_SCORE_GQA_ABI -f bin $< -o $@
$(BUILD)/k_index_score_prefill.bin: kernels/k_index_score_wmma.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_SCORE_GQA_ABI -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_index_score_wmma.bin: kernels/k_index_score_wmma.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/t4/k_index_score_t4.bin: kernels/k_index_score_wmma.asm kernels/chunk_attention.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_index_score_f32.bin: kernels/k_index_score.asm kernels/prefill.inc prefill_layout.inc | $(BUILD)
	nasm $(NASM_INC) -DMM_SPX_TP4 -Wall -Werror -f bin $< -o $@
$(BUILD)/k_index_topk.bin: kernels/k_index_topk_chunk.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_TOPK_GQA_ABI -f bin $< -o $@
$(BUILD)/k_index_topk_prefill.bin: kernels/k_index_topk_chunk.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_TOPK_GQA_ABI -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_index_topk_chunk.bin: kernels/k_index_topk_chunk.asm kernels/chunk_attention.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_index_topk_f32.bin: kernels/k_index_topk.asm kernels/prefill.inc prefill_layout.inc | $(BUILD)
	nasm $(NASM_INC) -DMM_SPX_TP4 -Wall -Werror -f bin $< -o $@

.PHONY: sparse-index-kernels
sparse-index-kernels: $(BUILD)/.spx_tp4 $(BUILD)/.bf16_act $(SPARSE_INDEX_BINS)
	@for k in $(SPARSE_INDEX_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done
	python3 $(ROOT)/toolchain/isa/tests/test_gfx1250_wmma.py $(SPARSE_INDEX_WMMA_BINS)

# Standalone SPX sparse & paged GQA decode/chunk/heads/merge kernels.
SPARSE_GQA_BINS := \
	$(BUILD)/k_gqa_decode.bin \
	$(BUILD)/k_gqa_decode_prefill.bin \
	$(BUILD)/k_gqa_merge.bin \
	$(BUILD)/k_gqa_merge_prefill.bin \
	$(BUILD)/k_gqa_chunk.bin \
	$(BUILD)/k_gqa_heads.bin \
	$(BUILD)/k_gqa_merge_chunk.bin

$(BUILD)/.chunk_gqa: FORCE | $(BUILD)
	@printf '%s\n' 1 > $@.tmp; cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@
$(BUILD)/k_gqa_decode_prefill.bin: kernels/k_gqa_decode.asm kernels/prefill.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_gqa_merge_prefill.bin: kernels/k_gqa_merge.asm kernels/prefill.inc prefill_layout.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_gqa_chunk.bin: kernels/k_gqa_chunk.asm kernels/chunk_attention.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_gqa_heads.bin: kernels/k_gqa_heads.asm kernels/chunk_attention.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_gqa_merge_chunk.bin: kernels/k_gqa_merge_chunk.asm kernels/chunk_attention.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@

.PHONY: sparse-gqa-kernels
sparse-gqa-kernels: sparse-index-kernels $(BUILD)/.chunk_gqa $(SPARSE_GQA_BINS)
	@for k in $(SPARSE_GQA_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done
	@python3 -c 'import struct, sys; b=open(sys.argv[1],"rb").read(); rsrc1=struct.unpack_from("<I",b,48)[0]; vgprs=((rsrc1&0x3F)+1)*16; assert 192<=vgprs<=256, f"{sys.argv[1]}: RSRC1 allocates {vgprs} VGPRs (expected 192..256; update GFX1250_KERNEL_DESC VGPR count for 16-VGPR granule)"' $(BUILD)/k_gqa_heads.bin

# Standalone SPX grouped/chunked/TP4 MoE and router kernels.
$(BUILD)/.grouped_moe: FORCE | $(BUILD)
	@printf '%s\n' 1 > $@.tmp; cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@
$(BUILD)/.tp_experts: FORCE | $(BUILD)
	@if [ "$$(cat $@ 2>/dev/null)" != "$(TP_EXPERTS)" ]; then echo "$(TP_EXPERTS)" > $@; fi

MOE_GROUPED_BINS := \
	$(BUILD)/k_router_topk4.bin \
	$(BUILD)/k_router_topk4_prefill.bin \
	$(BUILD)/t4/k_router_topk4_t4.bin \
	$(BUILD)/k_moe_group8.bin \
	$(BUILD)/k_moe_group1.bin \
	$(BUILD)/k_moe_w4a16.bin \
	$(BUILD)/k_moe_w4a16_dn.bin \
	$(BUILD)/k_moe_fold.bin \
	$(BUILD)/k_moe_gu_swigluoai_mxfp4.bin \
	$(BUILD)/k_moe_dn_accum_mxfp4.bin \
	$(BUILD)/k_gemv_mxfp4.bin

CHUNK_MOE_BINS := \
	$(BUILD)/large/k_moe_group_chunk.bin \
	$(BUILD)/large/k_moe_fold.bin \
	$(BUILD)/large/k_moe_w4a16.bin \
	$(BUILD)/large/k_moe_w4a16_dn.bin

MOE_WMMA_BINS := \
	$(BUILD)/k_moe_w4a16.bin \
	$(BUILD)/k_moe_w4a16_dn.bin \
	$(BUILD)/large/k_moe_w4a16.bin \
	$(BUILD)/large/k_moe_w4a16_dn.bin

$(BUILD)/k_router_topk4_prefill.bin: kernels/k_router_topk4.asm kernels/prefill.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -f bin $< -o $@
$(BUILD)/t4/k_router_topk4_t4.bin: kernels/k_router_topk4.asm kernels/prefill.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_moe_group8.bin: kernels/k_moe_group8.asm $(BUILD)/.tp_experts | $(BUILD)
	nasm $(MXFP8_FLAGS) $(TP_EXPERT_FLAGS) -f bin $< -o $@
$(BUILD)/k_moe_group1.bin: kernels/k_moe_group8.asm $(BUILD)/.tp_experts | $(BUILD)
	nasm $(MXFP8_FLAGS) $(TP_EXPERT_FLAGS) -DSINGLE_ROW -f bin $< -o $@
$(BUILD)/k_moe_w4a16.bin: kernels/k_moe_w4a16.asm kernels/activation.inc moe_layout.inc $(BUILD)/.tp_experts | $(BUILD)
	nasm $(MXFP8_FLAGS) $(TP_EXPERT_FLAGS) -f bin $< -o $@
$(BUILD)/k_moe_w4a16_dn.bin: kernels/k_moe_w4a16.asm kernels/activation.inc moe_layout.inc $(BUILD)/.tp_experts | $(BUILD)
	nasm $(MXFP8_FLAGS) $(TP_EXPERT_FLAGS) -DDOWN -f bin $< -o $@
$(BUILD)/k_moe_fold.bin: kernels/k_moe_fold.asm kernels/activation.inc $(BUILD)/.tp_experts | $(BUILD)
	nasm $(MXFP8_FLAGS) $(TP_EXPERT_FLAGS) -f bin $< -o $@

$(BUILD)/large/k_moe_group_chunk.bin: kernels/k_moe_group_chunk.asm $(BUILD)/.tp_experts | $(BUILD)
	mkdir -p $(@D)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_MOE $(TP_EXPERT_FLAGS) -f bin $< -o $@
$(BUILD)/large/k_moe_fold.bin: kernels/k_moe_fold.asm kernels/activation.inc $(BUILD)/.tp_experts | $(BUILD)
	mkdir -p $(@D)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_MOE $(TP_EXPERT_FLAGS) -f bin $< -o $@
$(BUILD)/large/k_moe_w4a16.bin: kernels/k_moe_w4a16.asm kernels/activation.inc moe_layout.inc $(BUILD)/.tp_experts | $(BUILD)
	mkdir -p $(@D)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_MOE $(TP_EXPERT_FLAGS) -f bin $< -o $@
$(BUILD)/large/k_moe_w4a16_dn.bin: kernels/k_moe_w4a16.asm kernels/activation.inc moe_layout.inc $(BUILD)/.tp_experts | $(BUILD)
	mkdir -p $(@D)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_MOE $(TP_EXPERT_FLAGS) -DDOWN -f bin $< -o $@

$(BUILD)/safetensors_minimax_moe.o: safetensors_minimax.asm minimax_consts.inc moe_pack.inc moe_layout.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_GROUPED_MOE -w-reloc-rel -w-reloc-abs -w-unknown-warning -I. -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@
$(BUILD)/safetensors_minimax_moe_tpe.o: safetensors_minimax.asm minimax_consts.inc moe_pack.inc moe_layout.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_CHUNK_PREFILL -DMM_GROUPED_MOE -DMM_TP_EXPERTS -w-reloc-rel -w-reloc-abs -w-unknown-warning -I. -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

.PHONY: chunk-kernels moe-kernels
chunk-kernels: $(BUILD)/.spx_tp4 $(BUILD)/.bf16_act $(BUILD)/.tp_experts $(CHUNK_MOE_BINS)
	@for k in $(CHUNK_MOE_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done

moe-kernels: $(BUILD)/.spx_tp4 $(BUILD)/.bf16_act $(BUILD)/.grouped_moe $(BUILD)/.tp_experts $(MOE_GROUPED_BINS) chunk-kernels $(BUILD)/safetensors_minimax_moe.o $(BUILD)/safetensors_minimax_moe_tpe.o
	@for k in $(MOE_GROUPED_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done
	python3 $(ROOT)/toolchain/isa/tests/test_gfx1250_wmma.py $(MOE_WMMA_BINS)

# Standalone DSpark draft backbone kernels (aux capture, FC, RoPE ring, 4096-window GQA + merge).
DSPARK_BACKBONE_WMMA_BINS := \
	$(BUILD)/k_dspark_fc_bf16.bin \
	$(BUILD)/t4/k_dspark_fc_bf16_t4.bin

DSPARK_BACKBONE_BINS := \
	$(BUILD)/k_aux_capture_bf16.bin \
	$(BUILD)/k_aux_capture_bf16_prefill.bin \
	$(BUILD)/k_aux_capture_bf16_batch.bin \
	$(BUILD)/t4/k_aux_capture_t4.bin \
	$(DSPARK_BACKBONE_WMMA_BINS) \
	$(BUILD)/k_dspark_rope_ring.bin \
	$(BUILD)/t4/k_dspark_rope_ring_t4.bin \
	$(BUILD)/k_dspark_attn_4096.bin \
	$(BUILD)/t4/k_dspark_attn_4096_t4.bin \
	$(BUILD)/k_dspark_attn_merge.bin \
	$(BUILD)/t4/k_dspark_attn_merge_t4.bin

$(BUILD)/k_aux_capture_bf16.bin: kernels/k_aux_capture_bf16.asm kernels/prefill.inc kernels/activation.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_aux_capture_bf16_prefill.bin: kernels/k_aux_capture_bf16.asm kernels/prefill.inc kernels/activation.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -f bin $< -o $@
$(BUILD)/k_aux_capture_bf16_batch.bin: kernels/k_aux_capture_bf16.asm kernels/prefill.inc kernels/activation.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -DMM_PREFILL -DMM_BATCH -DMM_CHUNK_ROWS=256 -f bin $< -o $@
$(BUILD)/t4/k_aux_capture_t4.bin: kernels/k_aux_capture_bf16.asm kernels/chunk_attention.inc kernels/activation.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -f bin $< -o $@
$(BUILD)/k_dspark_fc_bf16.bin: kernels/k_dspark_fc_bf16.asm kernels/dspark_common.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@
$(BUILD)/t4/k_dspark_fc_bf16_t4.bin: kernels/k_dspark_fc_bf16.asm kernels/dspark_common.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@
$(BUILD)/k_dspark_rope_ring.bin: kernels/k_dspark_rope_ring.asm kernels/dspark_common.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@
$(BUILD)/t4/k_dspark_rope_ring_t4.bin: kernels/k_dspark_rope_ring.asm kernels/dspark_common.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@
$(BUILD)/k_dspark_attn_4096.bin: kernels/k_dspark_attn_4096.asm kernels/dspark_common.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@
$(BUILD)/t4/k_dspark_attn_4096_t4.bin: kernels/k_dspark_attn_4096.asm kernels/dspark_common.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@
$(BUILD)/k_dspark_attn_merge.bin: kernels/k_dspark_attn_merge.asm kernels/dspark_common.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@
$(BUILD)/t4/k_dspark_attn_merge_t4.bin: kernels/k_dspark_attn_merge.asm kernels/dspark_common.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@

.PHONY: dspark-backbone-kernels
dspark-backbone-kernels: $(BUILD)/.spx_tp4 $(BUILD)/.bf16_act $(DSPARK_BACKBONE_BINS)
	@for k in $(DSPARK_BACKBONE_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done
	python3 $(ROOT)/toolchain/isa/tests/test_gfx1250_wmma.py $(DSPARK_BACKBONE_WMMA_BINS)

# Standalone DSpark persistent TP4 Markov + confidence head kernels.
DSPARK_MARKOV_BINS := \
	$(BUILD)/k_dspark_markov_conf.bin \
	$(BUILD)/t4/k_dspark_markov_conf_t4.bin

$(BUILD)/k_dspark_markov_conf.bin: kernels/k_dspark_markov_conf.asm kernels/dspark_common.inc | $(BUILD)
	nasm $(MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@
$(BUILD)/t4/k_dspark_markov_conf_t4.bin: kernels/k_dspark_markov_conf.asm kernels/dspark_common.inc | $(BUILD)
	mkdir -p $(@D)
	nasm $(T4_MXFP8_FLAGS) -Ikernels/ -f bin $< -o $@

.PHONY: dspark-markov-kernels
dspark-markov-kernels: $(BUILD)/.spx_tp4 $(BUILD)/.bf16_act $(DSPARK_MARKOV_BINS)
	@for k in $(DSPARK_MARKOV_BINS); do \
		test "$$(wc -c < $$k)" -le 4096 || { echo "OVER 4096B: $$k"; exit 1; }; \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $$k > $$k.verify || { cat $$k.verify; exit 1; }; \
		tail -n 1 $$k.verify; \
	done
