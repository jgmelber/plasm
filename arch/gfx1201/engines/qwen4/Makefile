# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

ROOT := ../../../..
Q4CTX := $(ROOT)/arch/gfx1151/engines/qwen4ctx
BUILD := build
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx1201/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/ -I$(BUILD)/pf_gemm/src/ -I$(Q4CTX)/pf_gemm/
MTP_K ?= 3
# SERVE_CB slots (make cb). Each slot owns two 64 MiB recurrent buffers and, with PF=1, a QSA context store of
# 26.0 KB/pos (QSA_KV_F16=1 default, matching llama.cpp f16 KV; or 48.6 KB/pos with QSA_KV_F16=0). Together
# with in-place weight repacking (~1.49 GiB saved), a 32 GB R9700 holds 8 x 32768 (this default, with room
# for opt-in DFlash-2), 16 x 16384, 4 x 65536, or 1 x 262144: see "VRAM budget of the SERVE_CB build" below.
Q4_MAX_SLOTS ?= 8
PF ?= 1
PF_C ?= 512
MAX_SEQ ?= 32768
QSA_KV_F16 ?= 1
LLVM ?= $(if $(wildcard /opt/rocm/llvm/bin/llvm-mc),/opt/rocm/llvm/bin,$(if $(wildcard /usr/lib/llvm-21/bin/llvm-mc),/usr/lib/llvm-21/bin,))
OBJDUMP_FLAG := $(if $(LLVM),--objdump $(LLVM)/llvm-objdump,)

KERNELS := k_gemv_q8 k_gemv_f32 k_gemv_bf16 k_gemv_q5k k_moe_q4k k_moe_q5k k_moe_q6k k_moe_iq4xs \
           k_hc_norm k_hc_pre_mix k_hc_combine k_ple_gate k_ple_conv_add \
           k_conv4_silu k_delta128 k_qk_norm_rope k_gqa_gate \
           k_moe_router k_swiglu k_scale_silu k_add_shexp \
           k_argmax_s1 k_argmax_s2 k_zero_f32 k_init_hc k_quant_q8_1 \
           k_mtp_pack_eh k_copy_f32 k_gemv_q8_b4 k_delta128_b4 k_conv4_silu_b4 k_gemv_q4_0 k_hc_comb_norm \
           k_moe_gu_q4k k_moe_gu_q5k k_moe_gu_iq4xs k_gemv_q4_0_b4 k_moe_dedup_b4 \
           k_moe_dn_q5k k_moe_dn_q6k k_hc_up_mix_b4 k_router_select_dedup_b4 \
           k_gemv_q4_0_b6 k_gemv_q8_b6 k_conv4_silu_b6 k_delta128_b6 k_moe_dedup_b6 \
           k_moe_gu_q4k_b128 k_moe_gu_q5k_b128 k_moe_gu_iq4xs_b128 \
           k_moe_dn_q5k_b128 k_moe_dn_q6k_b128 \
           k_gemv_q4_0_b4_fast k_gemv_q8_b4_fast \
           k_delta128_b4_fast k_gdn_norm_gate_q8 \
           k_lmhead_q4_0_b4_r128 k_lmhead_q4_0_b1_r128 k_argmax_partials \
           k_gqa_gate_fast k_gemv_q8_b4_k256 k_gemv_q8_b4_k8192 k_delta128_cb \
           k_gemv_q4_0_b8_fast k_gemv_q4_0_b8 k_gemv_q4_0_b8_k512 \
           k_gemv_q8_b8_fast k_gemv_q8_b8_k256 k_gemv_q8_b8_k8192 \
           k_hc_up_mix_b8 k_gemv_bf16_b8 k_gemv_bf16_b8_fast k_gemv_f32_b8 \
           k_shexp_gu_q4_0_b8 k_router_dedup_b8 \
           k_moe_gu_q4k_b8_sr k_moe_gu_q5k_b8_sr k_moe_gu_iq4xs_b8_sr \
           k_moe_dn_q5k_b8_pipe k_moe_dn_q6k_b8_pipe k_lmhead_q4_0_b8_r128 \
           k_head_screen_2bit_b8 k_head_pick_toph k_head_pick_top4x64 k_head_verify_q4_0_b8 \
           k_conv4_silu_b8 k_ple_conv_add_b8 k_delta128_b8_fast \
           k_df_quant_q8_1 k_df_swiglu k_df_rmsnorm k_df_dyn_conv \
           k_df_qk_norm_rope k_df_causal_gqa k_df_gemv_q8_b8 k_df_gemv_q4_0_b8 \
           k_df_topk16_s1 k_df_topk16_s2 k_head_verify_topk16_q4_0_b7 \
           k_df_q8_wmma_i8 k_q4_0_wmma_b16_i8 k_head_screen_2bit_b8_i8
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

ifeq ($(PF),1)
QSA_KERNELS := k_qsa_qk_rope k_qsa_qk_rope_kv8 k_qsa_iprep k_qsa_score k_qsa_topk k_qsa_attn k_qsa_attn_kv8 k_qsa_combine k_qsa_attn_pf k_qsa_attn_pf_kv8 k_qsa_attn_pf_f16_kv8 k_qsa_attn_pf_i8 k_qsa_attn_pf_i8_kv8 k_qsa_pack_w2bit k_qsa_samp_topk
PF_KERNELS := pf_gdn_scan pf_conv_c pf_misc_ple_gate pf_misc_ple_conv \
              pf_misc_attn_dense pf_misc_rowdot pf_misc_mtp_pack pf_misc_rowcopy
PF_GEMM_BASE := gdn_in gdn_ba qsa_in out hc_dn hc_up shexp_gu shexp_dn bf16_router bf16_ple bf16_indexer \
                i8_router i8_ple i8_indexer \
                moe_group moe_gu_q4k moe_gu_q5k moe_gu_iq4xs moe_dn_q5k moe_dn_q6k \
                mtp_eh mtp_hc_dn mtp_hc_up mtp_qsa_in
PF_GEMM_BINS := $(patsubst %,$(BUILD)/pf_gemm_%_c$(PF_C).bin,$(PF_GEMM_BASE)) $(BUILD)/pf_gemm_moe_combine.bin
EXTRA_BINS := $(patsubst %,$(BUILD)/%.bin,$(QSA_KERNELS) $(PF_KERNELS)) $(PF_GEMM_BINS)
CB_BINS :=
ifeq ($(QSA_KV_F16),1)
QSA_KV_DEF := -DQSA_KV_F16
QSA_KV_BPP := 2368
else
QSA_KV_DEF :=
QSA_KV_BPP := 4416
endif
COMMON_DEFS := -DQSA_CTX -DQ4_MAX_SEQ=$(MAX_SEQ) $(QSA_KV_DEF)
PF_DEFS := -DPF_CHUNK -DPF_C=$(PF_C) -DPF_QSA
PF_OBJS := $(BUILD)/prefill_qwen4.o
CB_VRAM_FIXED := 23303749632 + 11 * 640 * 2048 * 2 \
                 + 0xD2000 + 0x28000000 + 0x080E0000 + $(PF_C) * 588160 + 0x100000 + 0x90000
CB_VRAM_SLOT := 0x8000 + 2 * 0x4000000 \
                + (11 * $(MAX_SEQ) * $(QSA_KV_BPP) + 64 * ($(MAX_SEQ) / 4 + 64) * 4 + 0xFFFF) / 0x10000 * 0x10000
else
EXTRA_BINS :=
# qwen4_kfd_cb takes sampled requests (cmd=3) in every build. With PF=0 it is the one engine that needs a
# QSA kernel: the sampling collector.
CB_BINS := $(BUILD)/k_qsa_samp_topk.bin
COMMON_DEFS :=
PF_DEFS :=
PF_OBJS :=
CB_VRAM_FIXED := 23303749632 + 0xD2000 + 0x28000000
CB_VRAM_SLOT := 0x8000 + 2 * 0x4000000 + 0x5800000
endif

# --- VRAM budget of the SERVE_CB build (make cb, make verify) ---
# qwen4_kfd_cb allocates everything below once, before READY, as KFD_ALLOC_VRAM_PUBLIC. A build that does
# not fit cannot start (0xDEAD0004 from the weight chunks or 0xE102 from the context stores), so it
# is refused here instead. CB_VRAM_FIXED and CB_VRAM_SLOT (bytes, above) follow the allocation sites:
#   gguf_qwen4.asm  exact 64 KiB-aligned weight window (23,303,749,632 B = 21.70 GiB, 1 GiB chunks +
#                   exact tail; Q4_0 trunk/LM repack, 64K draft head alias and BF16 routers live in-place
#                   inside it) and, with PF=1, 11 x 640 x 2048 x 2 QSA indexer
#   main.asm        KSLOT_CODE_SIZE 0xD2000, ST_TOTAL_SIZE 0x28000000 and, with PF=1, LM_W2BIT_SIZE
#                   0x080E0000; per slot 32 KiB h_mtp + two ST_SLOT_STRIDE recurrent buffers + the context store
#                   CTX_TOTAL of qwen4_ctx.inc (2368 B/pos/layer with QSA_KV_F16=1, 4416 with F32;
#                   PF=0: CB_KV_SLOT_BYTES 0x5800000 of dense KV)
#   prefill (PF=1)  PF_BO_SIZE = PF_C x 588,160 B of activation rows (the PFS_* strides of
#                   prefill_qwen4.inc) + under 1 MiB of 64 KiB alignment, PF_CODE_SIZE 0x90000
# Not counted: DFlash-2, which is opt-in (about 453 MiB + (Q4_MAX_SLOTS - 1) * 20 MiB for per-slot
# batched rings at PF_C=512) and stays on MTP=3 when it does not fit. With QSA_KV_F16=1, 8 x 32768 (~30.1 GiB),
# 16 x 16384 (~31.1 GiB), 4 x 65536 (~29.6 GiB) and 1 x 262144 (~29.3 GiB) fit a 32 GB R9700 with headroom
# for DFlash-2 (batched rings fall back to single-ring if the extra per-slot rings do not fit).
# VRAM_MIB is mem_info_vram_total of the 32 GB Radeon AI PRO R9700 (34,208,743,424 B). VRAM_RESERVE_MIB
# is what the engine cannot have: amdgpu's own 60 MB on an idle card and the page-table reserve of amdkfd
# (total system + GPU memory >> 14, 64 MiB at 1 TiB). Set VRAM_MIB to check against another card.
VRAM_MIB ?= 32624
VRAM_RESERVE_MIB ?= 128

.PHONY: all cb serve verify run clean cb-vram-check FORCE

all: $(BUILD)/qwen4_kfd

cb: cb-vram-check $(BUILD)/qwen4_kfd_cb

cb-vram-check:
	@for v in "$(Q4_MAX_SLOTS)" "$(MAX_SEQ)" "$(PF_C)" "$(VRAM_MIB)" "$(VRAM_RESERVE_MIB)"; do \
	  case "$$v" in ''|*[!0-9]*|0?*|????????*) \
	    echo "qwen4_kfd_cb: Q4_MAX_SLOTS=$(Q4_MAX_SLOTS) MAX_SEQ=$(MAX_SEQ) PF_C=$(PF_C) VRAM_MIB=$(VRAM_MIB) VRAM_RESERVE_MIB=$(VRAM_RESERVE_MIB) must be decimal integers below 10000000" >&2; \
	    exit 1;; \
	  esac; \
	done; \
	need=$$(( ($(CB_VRAM_FIXED) + $(Q4_MAX_SLOTS) * ($(CB_VRAM_SLOT)) + 0xFFFFF) / 0x100000 )); \
	room=$$(( $(VRAM_MIB) - $(VRAM_RESERVE_MIB) )); \
	if [ "$$need" -gt "$$room" ]; then \
	  echo "qwen4_kfd_cb: Q4_MAX_SLOTS=$(Q4_MAX_SLOTS) x MAX_SEQ=$(MAX_SEQ) needs about $$need MiB of VRAM, more than the $$room MiB a $(VRAM_MIB) MiB card leaves (VRAM_MIB - VRAM_RESERVE_MIB)." >&2; \
	  echo "Lower Q4_MAX_SLOTS or MAX_SEQ (8 x 32768, 16 x 16384, 4 x 65536 and 1 x 262144 fit a 32 GB R9700), or set VRAM_MIB for a larger card." >&2; \
	  exit 1; \
	fi; \
	echo "qwen4_kfd_cb VRAM estimate: $$need MiB of $$room MiB (Q4_MAX_SLOTS=$(Q4_MAX_SLOTS) x MAX_SEQ=$(MAX_SEQ), QSA_KV_F16=$(QSA_KV_F16))"

serve: $(BUILD)/qwen4_kfd_serve

$(BUILD):
	mkdir -p $@

# The build parameters reach the objects as -D defines, not through their names. Each has a stamp in
# $(BUILD) holding its value, rewritten only when the value changes, and every rule lists the stamps of the
# parameters it uses: changing one rebuilds the objects that take it and no others. PF_C is also a
# prerequisite of the pf_gemm kernels, whose generated pf_abi.inc holds one PF_C variant at a time.
CFG_COMMON := $(BUILD)/.cfg_PF $(BUILD)/.cfg_MAX_SEQ $(BUILD)/.cfg_QSA_KV_F16
CFG_ENGINE := $(CFG_COMMON) $(BUILD)/.cfg_PF_C $(BUILD)/.cfg_MTP_K
CFG_CB := $(CFG_ENGINE) $(BUILD)/.cfg_Q4_MAX_SLOTS

$(CFG_CB): $(BUILD)/.cfg_%: FORCE | $(BUILD)
	@echo '$($*)' | cmp -s - $@ || echo '$($*)' > $@

FORCE:

$(BUILD)/%.bin: kernels/%.asm kernels/q8_1_inline.inc $(ROOT)/toolchain/isa/rdna4_gfx12.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels -f bin $< -o $@

ifeq ($(PF),1)
$(BUILD)/.qsa_stamp: $(wildcard $(Q4CTX)/qsa_*.s $(Q4CTX)/qsa_*.inc $(Q4CTX)/k_qsa_attn_pf_*.gfx1201.s) $(Q4CTX)/gfx12_asm.py $(Q4CTX)/build_qsa.sh $(BUILD)/.cfg_QSA_KV_F16 | $(BUILD)
	@test -n "$(LLVM)" || { echo "PF=1 requires LLVM (llvm-mc/ld.lld/llvm-objdump); pass LLVM=<dir> or PF=0" >&2; exit 1; }
	MCPU=gfx1201 QSA_KV_F16=$(QSA_KV_F16) LLVM=$(LLVM) OUT=$(CURDIR)/$(BUILD)/qsa bash $(Q4CTX)/build_qsa.sh
	cp $(BUILD)/qsa/k_qsa_*.bin $(BUILD)/
	touch $@

$(BUILD)/.pf_stamp: $(Q4CTX)/gen_pf.py $(Q4CTX)/gfx12_asm.py $(Q4CTX)/build_prefill.sh | $(BUILD)
	@test -n "$(LLVM)" || { echo "PF=1 requires LLVM (llvm-mc/ld.lld/llvm-objdump); pass LLVM=<dir> or PF=0" >&2; exit 1; }
	MCPU=gfx1201 LLVM=$(LLVM) OUT=$(CURDIR)/$(BUILD)/pf bash $(Q4CTX)/build_prefill.sh
	cp $(BUILD)/pf/pf_*.bin $(BUILD)/
	touch $@

$(BUILD)/.pf_gemm_c$(PF_C)_stamp: $(Q4CTX)/pf_gemm/gen/pfgen.py $(Q4CTX)/gfx12_asm.py $(Q4CTX)/pf_gemm/build_pf.sh $(BUILD)/.cfg_PF_C | $(BUILD)
	@test -n "$(LLVM)" || { echo "PF=1 requires LLVM (llvm-mc/ld.lld/llvm-objdump); pass LLVM=<dir> or PF=0" >&2; exit 1; }
	MCPU=gfx1201 LLVM=$(LLVM) OUT=$(CURDIR)/$(BUILD)/pf_gemm bash $(Q4CTX)/pf_gemm/build_pf.sh $(PF_C)
	cp $(BUILD)/pf_gemm/bin/pf_gemm_*.bin $(BUILD)/
	touch $@

$(patsubst %,$(BUILD)/%.bin,$(QSA_KERNELS)): $(BUILD)/.qsa_stamp
$(patsubst %,$(BUILD)/%.bin,$(PF_KERNELS)): $(BUILD)/.pf_stamp
$(PF_GEMM_BINS): $(BUILD)/.pf_gemm_c$(PF_C)_stamp

$(BUILD)/prefill_qwen4.o: prefill_qwen4.asm prefill_qwen4.inc qwen4_consts.inc qwen4_ctx.inc $(EXTRA_BINS) $(CFG_ENGINE) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(COMMON_DEFS) -DKBIN_DIR=$(BUILD) -DMTP_K=$(MTP_K) $(PF_DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/prefill_qwen4_cb.o: prefill_qwen4.asm prefill_qwen4.inc qwen4_consts.inc qwen4_ctx.inc $(EXTRA_BINS) $(CFG_CB) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(COMMON_DEFS) -DKBIN_DIR=$(BUILD) -DMTP_K=$(MTP_K) $(PF_DEFS) -DSERVE_CB -DCB_PREFIX_CACHE -DQ4_MAX_SLOTS=$(Q4_MAX_SLOTS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@
else
$(CB_BINS): $(Q4CTX)/qsa_samp_topk.s $(Q4CTX)/gfx12_asm.py $(Q4CTX)/build_qsa.sh | $(BUILD)
	@test -n "$(LLVM)" || { echo "qwen4_kfd_cb requires LLVM (llvm-mc/ld.lld/llvm-objdump) for its sampling kernel; pass LLVM=<dir>" >&2; exit 1; }
	MCPU=gfx1201 LLVM=$(LLVM) OUT=$(CURDIR)/$(BUILD)/qsa bash $(Q4CTX)/build_qsa.sh $(Q4CTX)/qsa_samp_topk.s
	cp $(BUILD)/qsa/$(@F) $@
endif

$(BUILD)/kfd.o: $(ROOT)/arch/gfx1201/runtime/kfd.asm $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx1201/runtime -f elf64 $< -o $@

$(BUILD)/gguf_qwen4.o: gguf_qwen4.asm qwen4_consts.inc qwen4_ctx.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(CFG_COMMON) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(COMMON_DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/tokenizer_qwen4.o: tokenizer_qwen4.asm qwen4_consts.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(CFG_COMMON) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(COMMON_DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/main.o: main.asm dflash2_qwen4.asm sampling_qwen4.asm qwen4_consts.inc qwen4_ctx.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(EXTRA_BINS) $(CFG_ENGINE) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(COMMON_DEFS) -DKBIN_DIR=$(BUILD) -DMTP_K=$(MTP_K) $(PF_DEFS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/qwen4_kfd: $(BUILD)/main.o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o $(PF_OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/main_cb.o: main.asm dflash2_qwen4.asm sampling_qwen4.asm qwen4_consts.inc qwen4_ctx.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(EXTRA_BINS) $(CB_BINS) $(CFG_CB) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(COMMON_DEFS) -DKBIN_DIR=$(BUILD) -DMTP_K=$(MTP_K) $(PF_DEFS) -DSERVE_CB -DCB_PREFIX_CACHE -DQ4_MAX_SLOTS=$(Q4_MAX_SLOTS) -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/qwen4_kfd_cb: $(BUILD)/main_cb.o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o $(patsubst $(BUILD)/prefill_qwen4.o,$(BUILD)/prefill_qwen4_cb.o,$(PF_OBJS)) | cb-vram-check
	ld -static -nostdlib -z noexecstack -o $@ $^

$(BUILD)/main_serve.o: main.asm dflash2_qwen4.asm sampling_qwen4.asm qwen4_consts.inc qwen4_ctx.inc $(ROOT)/arch/gfx1201/runtime/kfd_consts.inc $(ROOT)/arch/gfx1201/runtime/model_paths.inc $(KERNEL_BINS) $(EXTRA_BINS) $(CFG_ENGINE) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs $(COMMON_DEFS) -DKBIN_DIR=$(BUILD) -DMTP_K=$(MTP_K) $(PF_DEFS) -DSERVE_STDIN -I$(ROOT)/arch/gfx1201/runtime -I. -f elf64 $< -o $@

$(BUILD)/qwen4_kfd_serve: $(BUILD)/main_serve.o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o $(PF_OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^

# The rope kernels of the QSA build end with their frequency table (qsa_rope_tab.inc) behind s_endpgm. The
# verifier takes it as data only when it is declared with its size, as build_qsa.sh does when it builds them.
QSA_ROPE_BINS := $(patsubst qsa_%.s,$(BUILD)/k_qsa_%.bin,$(notdir $(shell grep -l 'qsa_rope_tab\.inc' $(Q4CTX)/qsa_*.s)))
QSA_ROPE_TAB_BYTES := $(shell expr 4 \* `grep -c '^ *\.long' $(Q4CTX)/qsa_rope_tab.inc`)

# A kernel the verifier rejects stops the target: its exit status is taken before the listing is cut to one line.
verify: cb-vram-check $(KERNEL_BINS) $(EXTRA_BINS) $(CB_BINS) $(BUILD)/qwen4_kfd $(BUILD)/qwen4_kfd_cb
	@for k in $(KERNELS); do \
		out=$$(python3 $(ROOT)/toolchain/verify/amdgpu.py $(OBJDUMP_FLAG) --skip-desc 256 $(BUILD)/$$k.bin) || exit 1; \
		echo "$$out" | tail -n 1; \
	done
	@for b in $(EXTRA_BINS) $(CB_BINS); do \
		tab=0; case " $(QSA_ROPE_BINS) " in *" $$b "*) tab=$(QSA_ROPE_TAB_BYTES);; esac; \
		out=$$(python3 $(ROOT)/toolchain/verify/amdgpu.py $(OBJDUMP_FLAG) --skip-desc 256 --data-tail $$tab $$b) || exit 1; \
		echo "$$out" | tail -n 1; \
	done
	! readelf -lW $(BUILD)/qwen4_kfd | grep -q INTERP
	readelf -lW $(BUILD)/qwen4_kfd | grep GNU_STACK
	! readelf -lW $(BUILD)/qwen4_kfd_cb | grep -q INTERP
	readelf -lW $(BUILD)/qwen4_kfd_cb | grep GNU_STACK

# Host code of the three engines of this build (PF=1, or PF=0 with its dense attention): no register
# is read after a call clobbered it. Rules: toolchain/verify/x86_call_clobber.py.
HOST_OBJS := $(BUILD)/main.o $(BUILD)/main_cb.o $(BUILD)/main_serve.o $(BUILD)/gguf_qwen4.o \
             $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o $(PF_OBJS) \
             $(patsubst $(BUILD)/prefill_qwen4.o,$(BUILD)/prefill_qwen4_cb.o,$(PF_OBJS))
.PHONY: verify-host
verify-host: $(HOST_OBJS)
	python3 $(ROOT)/toolchain/verify/x86_call_clobber.py $(HOST_OBJS)
verify: verify-host

# verify covers the PF_C of this build. verify-pf-c assembles and links the three engines at the other chunk
# sizes prefill_qwen4.inc accepts, each in its own directory under $(BUILD): a build directory holds the
# pf_abi.inc of one PF_C.
ifeq ($(PF),1)
VERIFY_PF_C := $(patsubst %,verify-pf-c-%,$(filter-out $(PF_C),128 256 512))
endif
.PHONY: verify-pf-c $(VERIFY_PF_C)

verify-pf-c: $(VERIFY_PF_C)

$(VERIFY_PF_C): verify-pf-c-%:
	$(MAKE) BUILD=$(BUILD)/pf_c$* PF_C=$* all cb serve

run: $(BUILD)/qwen4_kfd
	./$(BUILD)/qwen4_kfd

clean:
	rm -rf $(BUILD)
