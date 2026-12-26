# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# arch/gfx90a/engines/qwen4/Makefile - Qwen4-35B-A3B engine for MI250 / MI210 (gfx90a)
ROOT := ../../../..
NASM_INC := -I$(ROOT)/toolchain/isa/ -I$(ROOT)/arch/gfx90a/runtime/ -I$(ROOT)/tools/prof/ -I$(ROOT)/serving/
BUILD := build
MTP_K ?= 3
DF2 ?= 0
SAMPLING ?= 0
SMPX := $(if $(filter 1,$(SAMPLING)),_smp)
SMP_BINS := $(if $(filter 1,$(SAMPLING)),$(BUILD)/k_sample.bin $(BUILD)/k_lmhead_q4_0_b4_r128_smp.bin $(BUILD)/k_lmhead_q4_0_b4_r128_hs_smp.bin smp_host.inc)
DF_BINS := $(if $(filter 1,$(DF2)),$(patsubst %,$(BUILD)/%.bin,k_df_gemv_q8_b8 k_df_norm k_df_conv0 k_df_attn \
           k_df_kv_ring k_df_select k_df_lmhead_q4_0_b7 k_df_topk16 k_df_topk16_merge k_df_tapcopy k_df_lmhead_q4_0_b7_hs) df_host.inc)
OBJDUMP ?= /opt/rocm/llvm/bin/llvm-objdump
NASMH := nasm -Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx90a/runtime -I.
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
           k_gqa_gate_fast k_gemv_q8_b4_k256 k_gemv_q8_b4_k8192 k_gdn_conv_delta_b4 \
           k_shexp_gu_swiglu_b4 k_gemv_q4_0_b4_dual \
           k_hc_dn_b4 k_hc_up_c8_b4 \
           k_gemv_q4_0_b4_lx k_gemv_q5k_sk \
           k_tok_embed k_ple_lookup k_step_accept
KERNEL_BINS := $(patsubst %,$(BUILD)/%.bin,$(KERNELS))

.PHONY: all verify clean force-host-config

ifneq ($(filter-out 0,$(FP8) $(C4) $(C4_EXPSTAT) $(PF_C1)),)
$(error gfx90a (CDNA2) has no FP8 support; FP8, C4, C4_EXPSTAT and PF_C1 are unavailable)
endif
MAX_SEQ ?= 2048
ifneq ($(MAX_SEQ),2048)
$(error gfx90a (CDNA2) has no FP8 indexer; only MAX_SEQ=2048 is supported)
endif

BENCHDEF := $(if $(filter 1,$(PROMPT_IDS)),-DPROMPT_IDS) $(if $(filter 1,$(MULTI_PROMPT)),-DPROMPT_IDS -DMULTI_PROMPT)
BENCHDEF += $(if $(filter 1,$(PF_DUMP)),-DPF_DUMP)

ENGINE := $(BUILD)/qwen4_kfd$(SMPX)
all: $(ENGINE)

$(BUILD):
	mkdir -p $@

$(BUILD)/%.bin: kernels/%.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -f bin $< -o $@

$(BUILD)/k_step_accept7.bin: kernels/k_step_accept.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DACC_N=7 -f bin $< -o $@

$(BUILD)/k_gemv_q4_0_b8_lx.bin: kernels/k_gemv_q4_0_b4_lx.asm kernels/reduce_scatter.inc $(ROOT)/toolchain/isa/cdna2_gfx90a.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_hc_dn_b8.bin: kernels/k_hc_dn_b4.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_shexp_gu_swiglu_b8.bin: kernels/k_shexp_gu_swiglu_b4.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8G -f bin $< -o $@

$(BUILD)/k_gdn_norm_gate_b8.bin: kernels/k_gdn_norm_gate_q8.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_gemv_q8_b8_fast.bin: kernels/k_gemv_q8_b4_fast.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/%_hs.bin: kernels/%.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DHEAD_SPLIT -f bin $< -o $@

# SAMPLING=1 (GPU sampling, smp_host.inc): LM head that also stores the logits
$(BUILD)/%_smp.bin: kernels/%.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DSMP -f bin $< -o $@

$(BUILD)/%_hs_smp.bin: kernels/%.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DSMP -DHEAD_SPLIT -f bin $< -o $@

MOE_B8_BINS := $(patsubst %,$(BUILD)/k_moe_%_b128_b8.bin,gu_q4k gu_q5k gu_iq4xs dn_q5k dn_q6k)
$(BUILD)/k_moe_%_b128_b8.bin: kernels/k_moe_%_b128.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc kernels/moe_common.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

ATT_B8_BINS := $(BUILD)/k_qk_norm_rope_b8.bin $(BUILD)/k_gqa_gate_fast_b8.bin $(BUILD)/k_gemv_q4_0_b4_dual_b8.bin $(BUILD)/k_lmhead_q4_0_b4_r128_b8.bin $(BUILD)/k_quant_q8_1_b8.bin $(BUILD)/k_hc_norm_b8.bin $(BUILD)/k_ple_gate_b8.bin $(BUILD)/k_gdn_conv_delta_b4_b8.bin
$(ATT_B8_BINS): $(BUILD)/%_b8.bin: kernels/%.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_router_select_dedup_b8.bin: kernels/k_router_select_dedup_b4.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_gemv_q4_0_b8.bin: kernels/k_gemv_q4_0_b4.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_hc_up_c8_b8.bin: kernels/k_hc_up_c8_b4.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/k_gemv_bf16_b8.bin: kernels/k_gemv_bf16.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DB8 -f bin $< -o $@

$(BUILD)/kfd.o: $(ROOT)/arch/gfx90a/runtime/kfd.asm $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx90a/runtime -f elf64 $< -o $@

$(BUILD)/gguf_qwen4.o: gguf_qwen4.asm qwen4_consts.inc $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	$(NASMH) -f elf64 $< -o $@

$(BUILD)/tokenizer_qwen4.o: tokenizer_qwen4.asm $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	$(NASMH) $(if $(filter 1,$(EFFORT_HIGH)),-DEFFORT_HIGH) -f elf64 $< -o $@
$(BUILD)/tokenizer_qwen4.o: $(shell mkdir -p $(BUILD); echo '$(EFFORT_HIGH)' | cmp -s - $(BUILD)/.effort_high || echo '$(EFFORT_HIGH)' > $(BUILD)/.effort_high; echo $(BUILD)/.effort_high)

$(BUILD)/main$(SMPX).o: main.asm qwen4_consts.inc pf_host.inc $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc $(ROOT)/arch/gfx90a/runtime/model_paths.inc $(KERNEL_BINS) $(BUILD)/k_step_accept7.bin $(BUILD)/k_gemv_q4_0_b8_lx.bin $(BUILD)/k_hc_dn_b8.bin $(BUILD)/k_shexp_gu_swiglu_b8.bin $(BUILD)/k_gdn_norm_gate_b8.bin $(BUILD)/k_gemv_q8_b8_fast.bin $(BUILD)/k_gemv_bf16_b8.bin $(BUILD)/k_hc_up_c8_b8.bin $(BUILD)/k_gemv_q4_0_b8.bin $(BUILD)/k_router_select_dedup_b8.bin $(MOE_B8_BINS) $(ATT_B8_BINS) $(BUILD)/k_ple_conv8.bin $(DF_BINS) $(BUILD)/k_lmhead_q4_0_b4_r128_hs.bin $(BUILD)/k_gemv_q4_0_hs.bin $(SMP_BINS) | $(BUILD)
	$(NASMH) -DMTP_K=$(MTP_K) $(if $(filter 1,$(DF2)),-DDRAFT_DF2) $(BENCHDEF) $(if $(SMPX),-DSAMPLING) -f elf64 $< -o $@

$(BUILD)/k_gqa_gate_fast_long.bin: kernels/k_gqa_gate_fast.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DLONG -f bin $< -o $@

$(ENGINE): $(BUILD)/main$(SMPX).o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd.o
	ld -static -nostdlib -z noexecstack -o $@ $^

# Multi-sequence decode prototype: make build/qwen4_kfd_ns64_b0_g32 N_SEQ=64
# modes: default = BN; NS_DEFS=-DNS_MOE4 NSX=_m4: + B = 4 MoE per group of 4; NS_DEFS=-DNS_NOBN NSX=_p0: P0
# + NS_DEFS=-DNS_MF (N_SEQ = 16, 32, 64): the BN Q4_0 GEMVs and the K = 256 Q8_0 GEMV as int8 MFMA (k_gemv_q4_0_mf / _mfc, k_gemv_q8_0_mf, same bits)
# + -DNS_HEAD (with NS_MF, N_SEQ = 32 or 64): LM head + argmax as k_lmhead_q4_0_ns + k_ns_argmax_fin, + -DNS_BF16: BF16 PLE GEMVs as k_ns_gemv_bf16 (same bits, slow with cold W)
N_SEQ ?= 64
NS_GEN ?= 32
NS_BASE ?= 0
NSTAG := ns$(N_SEQ)_b$(NS_BASE)_g$(NS_GEN)$(NSX)
$(BUILD)/main$(SMPX).o $(BUILD)/main_$(NSTAG).o: force-host-config
$(BUILD)/kfd_ns.o: $(ROOT)/arch/gfx90a/runtime/kfd.asm $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -w-reloc-rel -w-reloc-abs -I$(ROOT)/arch/gfx90a/runtime -DN_SEQ -f elf64 $< -o $@

$(BUILD)/k_gemv_q4_0_bn_lx.bin: kernels/k_gemv_q4_0_b4_lx.asm kernels/reduce_scatter.inc $(ROOT)/toolchain/isa/cdna2_gfx90a.inc | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DBN -f bin $< -o $@

NS_KBINS := $(BUILD)/k_gqa_ns.bin $(BUILD)/k_gemv_q4_0_bn_lx.bin $(BUILD)/k_ns_g4.bin $(BUILD)/k_ns_dedup4.bin $(BUILD)/k_gemv_q4_0_mf.bin $(BUILD)/k_gemv_q4_0_mfc.bin $(BUILD)/k_gemv_q8_0_mf.bin $(BUILD)/k_ns_gmoe_list.bin $(BUILD)/k_ns_gmoe_list_pf.bin $(BUILD)/k_gdn_conv_delta_b4_last.bin $(BUILD)/k_ns_gmoe_red.bin $(BUILD)/k_delta128_vcol.bin $(BUILD)/k_lmhead_q4_0_ns.bin $(BUILD)/k_ns_argmax_fin.bin $(BUILD)/k_ns_gemv_bf16.bin
$(BUILD)/k_gdn_conv_delta_b4_last.bin: kernels/k_gdn_conv_delta_b4.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DPF_LAST -f bin $< -o $@
$(BUILD)/k_gqa_ns.bin: kernels/k_gqa_gate_fast.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DNS -f bin $< -o $@
$(BUILD)/k_delta128_vcol.bin: kernels/k_delta128.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DVCOL -f bin $< -o $@
# -DNS_GMOE (ns_moe.inc): NSG_K="gu_q4k dn_q5k ..." = the grouped expert kernels to use (k_ns_gmoe.asm); other types run M4
NSG_K ?=
NSG_LDS_gu := 57344
NSG_LDS_dn := 14336
NSG_FK := gu_q4k gu_q5k gu_iq4xs dn_q5k dn_q6k
$(NSG_FK:%=$(BUILD)/k_ns_gmoe_%.bin): $(BUILD)/k_ns_gmoe_%.bin: kernels/k_ns_gmoe.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -D$(shell echo $* | tr a-z A-Z) -f bin $< -o $@
	@test $$(stat -c %s $@) -le 8192 || { echo "$@: > 8 KiB (ns_moe.inc slot)"; rm $@; exit 1; }
$(BUILD)/k_ns_dedup4.bin: kernels/k_moe_dedup_b4.asm $(ROOT)/toolchain/isa/cdna2_gfx90a.inc $(wildcard kernels/*.inc) | $(BUILD)
	nasm $(NASM_INC) -Wall -Werror -I kernels/ -DNIB4 -f bin $< -o $@

$(BUILD)/main_$(NSTAG).o: main.asm qwen4_consts.inc pf_host.inc ns_host.inc ns_run.inc ns_moe.inc ns_pf.inc $(ROOT)/arch/gfx90a/runtime/kfd_consts.inc $(ROOT)/arch/gfx90a/runtime/model_paths.inc $(KERNEL_BINS) $(NS_KBINS) $(NSG_K:%=$(BUILD)/k_ns_gmoe_%.bin) $(BUILD)/k_lmhead_q4_0_b4_r128_hs.bin $(BUILD)/k_gemv_q4_0_hs.bin | $(BUILD)
	$(NASMH) -DN_SEQ=$(N_SEQ) -DNS_GEN=$(NS_GEN) -DNS_BASE=$(NS_BASE) $(NS_DEFS)$(foreach k,$(NSG_K), -DNSG_$(k)_LDS=$(or $(NSG_LDS_$(k)),$(NSG_LDS_$(firstword $(subst _, ,$(k)))))) -f elf64 $< -o $@

$(BUILD)/qwen4_kfd_$(NSTAG): $(BUILD)/main_$(NSTAG).o $(BUILD)/gguf_qwen4.o $(BUILD)/tokenizer_qwen4.o $(BUILD)/kfd_ns.o
	ld -static -nostdlib -z noexecstack -o $@ $^

verify: $(KERNEL_BINS) $(ENGINE)
	@for k in $(KERNELS); do \
		report=$$(python3 $(ROOT)/toolchain/verify/rdna.py --arch gfx90a --objdump $(OBJDUMP) --skip-desc 256 $(BUILD)/$$k.bin) || exit 1; \
		printf '%s\n' "$$report" | tail -n 1; \
	done
	! readelf -lW $(ENGINE) | grep -q INTERP
	readelf -lW $(ENGINE) | grep GNU_STACK

clean:
	rm -rf $(BUILD)
