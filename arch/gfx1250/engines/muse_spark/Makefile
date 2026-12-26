# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1250/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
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
SPX_TP4 ?= 0
CB_PROFILE ?= 0
EXTRA_NASM_FLAGS :=
ifeq ($(SPX_TP4),1)
EXTRA_NASM_FLAGS += -DMS_SPX_TP4
ifeq ($(CB_S3),1)
EXTRA_NASM_FLAGS += -DCB_S3
endif
ifeq ($(CB_S4),1)
EXTRA_NASM_FLAGS += -DCB_S4
endif
ifeq ($(CB_S7),1)
EXTRA_NASM_FLAGS += -DCB_S7
endif
ifeq ($(CB_D3),1)
EXTRA_NASM_FLAGS += -DCB_D3
endif
ifeq ($(CB_H1),1)
EXTRA_NASM_FLAGS += -DCB_H1
endif
ifeq ($(CB_DECODE_KNOBS),1)
EXTRA_NASM_FLAGS += -DCB_DECODE_KNOBS
endif
ifeq ($(CB_KV_SWA),98K)
EXTRA_NASM_FLAGS += -DCB_KV_SWA_98K
endif
ifeq ($(CB_KV_SWA),128K)
EXTRA_NASM_FLAGS += -DCB_KV_SWA_128K
endif
endif
ifeq ($(CB_PROFILE),1)
EXTRA_NASM_FLAGS += -DCB_PROFILE
endif
CB_META_VRAM ?= 0
ifeq ($(SPX_TP4):$(CB_META_VRAM),1:1)
EXTRA_NASM_FLAGS += -DCB_META_VRAM
endif

KERNELS := \
	k_rmsnorm_muse \
	k_gemv_mxfp4 \
	k_allreduce_4gpu \
	k_allreduce_8gpu \
	k_gemm_mxfp4_wmma \
	k_gemm_bf16_wmma \
	k_moe_router_muse \
	k_qk_rope_kv_muse \
	k_gqa_decode_muse \
	k_lmhead_softcap_argmax \
	k_swiglu_muse \
	k_attn_gate_muse \
	k_residual_gate_muse \
	k_quant_mxfp4 \
	k_f32_to_bf16 \
	k_router_gemv_f32 \
	k_expert_accum_f32 \
	k_moe_grouped_mxfp4 \
	k_xgmi_barrier_8gpu \
	k_gemm_bf16_wmma_sk \
	k_gemm_mxfp4_wmma_sk \
	k_reduce_splitk \
	k_expert_accum_all8_f32 \
	k_gemm_bf16_wmma_n64 \
	k_moe_grouped_gu_swiglu_mxfp4 \
	k_moe_dedup_b8 \
	k_moe_b8_scatter_accum \
	k_quant_mxfp4_active \
	k_rmsnorm_muse_active \
	k_allgather_8gpu \
	k_split_qkvg_b8 \
	k_rmsnorm_bf16_fused \
	k_res_gate_b8 \
	k_router_gemv_b8 \
	k_gqa_verify_b8_fused \
	k_moe_grouped_gu_swiglu_n64_q4 \
	k_moe_grouped_dn_n64 \
	k_moe_b8_norm_scatter \
	k_moe_grouped_bf16_n64 \
	k_xgmi_ar_postnorm_resgate_b8 \
	k_xgmi_ag_norm_b8 \
	k_router_gemv_b8_sk \
	k_moe_dedup_compact_b8 \
	k_qk_rope_kv_bf16 \
	k_gqa_verify_bf16_fused \
	k_moe_grouped_dn_n256_tdm \
	k_lamport_ar_8gpu_bf16 \
	k_lamport_ag_8gpu \
	k_split_router_preexp_b8 \
	k_moe_grouped_gu_swiglu_n128_tdm_q4 \
	k_gemm_bf16_wmma_n128_tdm \
	k_lamport_ar_8gpu_b128 \
	k_lamport_ag_8gpu_b128 \
	k_moe_grouped_bf16_n128_tdm \
	k_lamport_moe_finalize_8gpu_b128 \
	k_embed_lookup_b8 \
	k_lamport_ar_attn_tail_b8 \
	k_lamport_ag_postffn_tail_b8 \
	k_gqa_verify_splitkv_bf16 \
	k_gqa_splitkv_merge_bf16 \
	k_reduce_split_qkvg_b8 \
	k_reduce_router_dedup_b8 \
	k_reduce_lamport_ag_norm_q4_b8 \
	k_embed_lookup_b16 \
	k_reduce_router_dedup_b16 \
	k_moe_grouped_gu_swiglu_n64_tdm3_q4 \
	k_moe_grouped_dn_n64_tdm3 \
	k_reduce_qkvg_rope_kv_bf16 \
	k_reduce_qkvg_rope_kv_fp8 \
	k_gqa_verify_splitkv_fp8 \
	k_attn_tail_local_b8 \
	k_moe_norm_scatter_local_b8 \
	k_reduce_lamport_ag_64wg_b128 \
	k_postffn_tail_local_b8 \
	k_preexp_norm_q4_local_b8 \
	k_gemm_bf16_wmma_n64_tdm3 \
	k_lamport_ar_attn_tail_32wg_b8 \
	k_lamport_moe_finalize_32wg_b8 \
	k_moe_grouped_gu_highbw \
	k_reduce_qkvg_rope_kv_bf16_w8g \
	k_gqa_splitkv_merge_bf16_w8g \
	k_moe_grouped_gu_highbw_pipe \
	k_moe_grouped_dn_n256_tdm_pipe \
	k_gemm_bf16_wmma_n64_tdm3_sig \
	k_lamport_ar_attn_tail_pipe_b8 \
	k_lamport_ag_postffn_tail_pipe_b8 \
	k_reduce_lamport_ag_norm_q4_pipe_b8 \
	k_reduce_router_dedup_pipe_b8 \
	k_lamport_ag_postffn_tail_1hop_b8 \
	k_reduce_lamport_ag_norm_q4_1hop_b8 \
	k_gqa_verify_splitkv_bf16_b8 \
	k_moe_grouped_gu_highbw_persist \
	k_moe_grouped_dn_n256_tdm_persist \
	k_moe_grouped_bf16_gu_swiglu_tdm \
	k_moe_grouped_bf16_dn_bf16_tdm \
	k_lmhead_reduce_softcap_argmax \
	k_moe_grouped_gu_dn_mega \
	k_postexp_lamport_ag_mega_b8 \
	k_oproj_lamport_ar_mega_b8 \
	k_moe_router_muse_remap \
	k_reduce_router_dedup_b8_remap \
	k_lamport_ar_attn_tail_fast_b8 \
	k_lamport_ag_postffn_tail_1hop_fast_b8 \
	k_reduce_preexp_norm_q4_local_b8 \
	k_reduce_postffn_tail_local_b8 \
	k_reduce_lamport_ag_norm_q4_32wg_b8 \
	k_lamport_ag_postffn_tail_32wg_b8 \
	k_moe_grouped_gu_highbw_v2 \
	k_gqa_verify_fused_w64g_bf16 \
	k_moe_grouped_dn_n256_tdm_v2 \
	k_reduce_router_dedup_preexp_33wg_b8 \
	k_lamport_ag_postffn_tail_32wg_u4_b8 \
	k_gqa_verify_fused_1k_bf16 \
	k_gqa_verify_wmma_splitkv_bf16 \
	k_gqa_verify_wmma_splitkv_merge_bf16 \
	k_moe_grouped_gu_highbw_v3 \
	k_moe_grouped_dn_n256_tdm_v3 \
	k_gemm_bf16_wmma_n64_w2_tdm \
	k_lamport_ar_attn_tail_64wg_b8 \
	k_lamport_moe_finalize_32wg_dev_b8 \
	k_reduce_router_dedup_preexp_33wg_dev_b8 \
	k_lamport_ag_postffn_tail_32wg_u4_dev_b8 \
	k_lxe_moe_gu_v3_pipe \
	k_lxe_moe_dn_v3_pipe \
	k_lmhead_screen_rescore_argmax
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))
DFLASH2_OBJS := dflash2/build/dflash2_runner.o dflash2/build/safetensors_dflash2.o
TOP_SERVE_DIR := $(ROOT)/serving
TOP_SERVE_OBJS := $(TOP_SERVE_DIR)/http_epoll.o $(TOP_SERVE_DIR)/paged_kv.o $(TOP_SERVE_DIR)/radix_tree.o $(TOP_SERVE_DIR)/scheduler.o
MUSE_SERVE_OBJS := serving/muse_serve_816b.o serving/muse_prefill_chunked.o serving/muse_batch_816b.o serving/atom_v16_bridge.o
SERVE_OBJS := $(TOP_SERVE_OBJS) $(MUSE_SERVE_OBJS)

.PHONY: all dflash2_objs top_serving_objs serving_objs verify clean

all: $(KERNEL_BINS) $(BUILD)/kfd_mgpu.o $(BUILD)/safetensors_muse.o $(BUILD)/muse_main.o $(BUILD)/muse_spark_kfd

$(BUILD):
	mkdir -p $@

PATCH_KDESC = python3 -c 'import sys,pathlib; p=pathlib.Path(sys.argv[1]); b=bytearray(p.read_bytes()); b[44:48]=(min(255,(len(b)-256+127)//128)<<4).to_bytes(4,"little"); b[48]=(b[48]&192)|((b[48]&63)//2); pathlib.Path(sys.argv[2]).write_bytes(b); p.unlink()'

$(BUILD)/k_lxe_moe_gu_v3_pipe.bin: kernels/k_lxe_moe_gu_v3_pipe.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc Makefile | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -DTILE_ORDER=1 -DTDM_SCALE_FLAGS=TDM_FLAG_DEFAULT -f bin $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

# The engine launches KID 123 with 2 waves/WG and 45056 B of LDS (muse_main.asm .dn_flag_done).
# That is WAVES_PER_WG=2, STAGES=4, WS_PAD=0: 2 * (4*4608 + 4096). The kernel default WS_PAD=1
# needs 46080 B and must not be paired with that launch.
$(BUILD)/k_lxe_moe_dn_v3_pipe.bin: kernels/k_lxe_moe_dn_v3_pipe.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc Makefile | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -DWAVES_PER_WG=2 -DSTAGES=4 -DWS_PAD=0 -DPOLL_BEFORE_TDM=0 -DTILE_ORDER=1 -f bin $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/%.bin: kernels/%.asm $(ROOT)/toolchain/isa/gfx1250_strict.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc Makefile | $(BUILD)
	nasm $(NASM_INC) $(STRICT_NASM_FLAGS) -Wall -Werror -I $(ROOT)/toolchain/isa -f bin $< -o $@.raw
	$(PATCH_KDESC) $@.raw $@

$(BUILD)/kfd_mgpu.o: $(ROOT)/arch/gfx1250/runtime/kfd_mgpu.asm $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ROOT)/tools/prof/plasm_prof.asm $(ROOT)/tools/prof/plasm_prof.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -f elf64 $< -o $@

$(BUILD)/safetensors_muse.o: safetensors_muse.asm muse_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -I. $(EXTRA_NASM_FLAGS) -f elf64 $< -o $@

$(BUILD)/muse_main.o: muse_main.asm muse_consts.inc $(ROOT)/arch/gfx1250/runtime/kfd_consts.inc $(ROOT)/tools/prof/plasm_prof.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1250/runtime -I. $(EXTRA_NASM_FLAGS) -f elf64 $< -o $@

$(DFLASH2_OBJS): dflash2_objs
	@:

dflash2_objs:
	$(MAKE) -C dflash2 ARCH=$(ARCH) SPX_TP4=$(SPX_TP4) build/dflash2_runner.o build/safetensors_dflash2.o kernel-bins

$(TOP_SERVE_OBJS): top_serving_objs
	@:

top_serving_objs:
	$(MAKE) -C $(TOP_SERVE_DIR) SPX_TP4=$(SPX_TP4) CB_H1=$(CB_H1) http_epoll.o paged_kv.o radix_tree.o scheduler.o

$(MUSE_SERVE_OBJS): serving_objs
	@:

serving_objs:
	$(MAKE) -C serving ARCH=$(ARCH) SPX_TP4=$(SPX_TP4) CB_PROFILE=$(CB_PROFILE) CB_S3=$(CB_S3) CB_S4=$(CB_S4) CB_S7=$(CB_S7) CB_D3=$(CB_D3) CB_META_VRAM=$(CB_META_VRAM) CB_DECODE_KNOBS=$(CB_DECODE_KNOBS) CB_KV_SWA=$(CB_KV_SWA) muse_serve_816b.o muse_prefill_chunked.o muse_batch_816b.o atom_v16_bridge.o kernels

$(BUILD)/muse_spark_kfd: $(BUILD)/muse_main.o $(BUILD)/safetensors_muse.o $(BUILD)/kfd_mgpu.o $(DFLASH2_OBJS) $(SERVE_OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(BUILD)/muse_spark_kfd
	@for k in $(KERNELS); do \
		python3 $(ROOT)/toolchain/verify/amdgpu.py --arch $(ARCH) --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/$$k.bin | tail -n 1 || exit 1; \
	done
	! readelf -lW $(BUILD)/muse_spark_kfd | grep -q INTERP
	readelf -lW $(BUILD)/muse_spark_kfd | grep GNU_STACK

clean:
	rm -rf $(BUILD)
