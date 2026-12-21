#!/bin/bash
# arch/gfx1151/tools/build_qwen4.sh - build Plasm's qwen4 /dev/kfd engine (and its unit test) for gfx1151:
# the arch/gfx1201/engines/qwen4 engine sources built with -DQSA_CTX + the host runtime (arch/gfx1151/runtime) + kernels from
# the ISA translator (arch/gfx1151/translate) and the gfx1151 kernels in arch/gfx1151/engines/qwen4ctx (QSA, prefill,
# and the decode small kernels of build_dec.sh, which replace their translated counterparts unless DEC=0).
# Linux x86-64, CPU only (nasm, GNU ld): nothing here opens /dev/kfd.
#
# Layout it creates (nasm resolves "../kfd_consts.inc" and "build/k_*.bin" from the cwd, as Plasm's
# Makefile does):  $B/kfd_consts.inc (shim)   $B/model_paths.inc   $B/qwen4/*.asm   $B/qwen4/build/*
# The model is found at run time as in the gfx1201 build: --model-dir <dir> or PLASM_MODEL_DIR=<dir>, where
# <dir> holds qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf (arch/gfx1201/runtime/model_paths.inc).
set -euo pipefail
PORT="${PORT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
WORK="${WORK:-$PORT/arch/gfx1151/build}"
B="${B:-$WORK/engine}"
NASM="${NASM:-nasm}"
KBIN="${KBIN:-$WORK/isa/bin}"                    # gfx1151 kernel blobs from arch/gfx1151/translate/build_kernels.sh
KBIN_QSA="${KBIN_QSA:-$PORT/arch/gfx1151/engines/qwen4ctx/build}"  # QSA blobs from arch/gfx1151/engines/qwen4ctx/build_qsa.sh
KBIN_GEMV="${KBIN_GEMV:-$PORT/arch/gfx1151/engines/qwen4ctx/gemv/build}"  # gfx1151 GEMVs from .../gemv/build_gemv.sh
GEMV_KERNELS="k_gemv_bf16 k_gemv_q8_b4_k256"     # replace the translated blobs of the same name (k256: -DHC_UP_MIX)
DEC="${DEC:-1}"                                  # 1: native gfx1151 decode kernels (-DGFX1151_DEC; 0 = translated only, A/B)
KBIN_DEC="${KBIN_DEC:-$PORT/arch/gfx1151/engines/qwen4ctx/build/dec}"  # dec blobs from arch/gfx1151/engines/qwen4ctx/build_dec.sh
MAX_SEQ="${MAX_SEQ:-16384}"                      # Q4_MAX_SEQ (context positions; multiple of 1024)
QSA_LEGACY="${QSA_LEGACY:-0}"                    # 1: Plasm's dense attention kernels (contexts <= 2048 only; A/B)
PLACEHOLDER="${PLACEHOLDER:-0}"                  # 1: zero-filled blobs for missing kernels (link check only, never run)
MTP_K="${MTP_K:-3}"
PRINT_IDS="${PRINT_IDS:-0}"                      # 1: print [token id] before each piece (parity build)
SERVE="${SERVE:-0}"                              # 1: serve build (one request on stdin, ids on stdout)
KPROF="${KPROF:-0}"                              # 1: per-kernel GPU time to stderr at exit (runtime/kfd_kprof.inc)
PF="${PF:-0}"                                    # 1: chunked prefill (prefill_qwen4.asm, arch/gfx1151/engines/qwen4ctx)
PF_C="${PF_C:-2048}"                             # prefill rows per chunk (pf_gemm: 128, 256, 512, 1024, 2048, 4096)
PF_MOE_C="${PF_MOE_C:-}"                         # rows per prefill call; the MoE block runs on all of them, the rest
                                                 # in PF_C-row pieces (multiple of PF_C, <= 16384). Default 8192
                                                 # for PF_C 512..4096 with the pf_gemm GEMMs, else PF_C (one piece)
PF_KBIN="${PF_KBIN:-$PORT/arch/gfx1151/engines/qwen4ctx/build-prefill}"  # pf_*.bin from arch/gfx1151/engines/qwen4ctx/build_prefill.sh
PF_GEMM_KBIN="${PF_GEMM_KBIN:-$PORT/arch/gfx1151/engines/qwen4ctx/pf_gemm/build/bin}"  # pf_gemm_*.bin (pf_gemm/build_pf.sh)
PF_H16="${PF_H16:-1}"                            # 1: dense prefill GEMMs as f16 WMMA (pf_gemm_h16_*), 0: iu8 (A/B)
PF_GEMV="${PF_GEMV:-0}"                          # 1: Plasm's one-row GEMV kernels instead of the pf_gemm GEMMs (A/B, PF_C any)
if [ -z "$PF_MOE_C" ]; then
  case "$PF_C" in 512|1024|2048|4096) [ "$PF_GEMV" = 1 ] && PF_MOE_C=$PF_C || PF_MOE_C=8192 ;; *) PF_MOE_C=$PF_C ;; esac
fi
KBIN_Q4GEMV="${KBIN_Q4GEMV:-$PORT/arch/gfx1151/engines/qwen4ctx/build-q4gemv}"  # k_gemv_q4_0_b4_fast.bin (build_q4gemv.sh)
Q4GEMV_LEGACY="${Q4GEMV_LEGACY:-0}"              # 1: the translated gfx1201 k_gemv_q4_0_b4_fast instead of the gfx1151 one (A/B)
LMH="${LMH:-1}"                                  # 1: MTP draft head through a 2-bit screen (-DLMH_SCREEN); 0: A/B
KBIN_LMH="${KBIN_LMH:-$PORT/arch/gfx1151/engines/qwen4ctx/build}"  # k_lmh_*.bin from arch/gfx1151/engines/qwen4ctx/build_lmh.sh
rm -rf "$B/qwen4"; mkdir -p "$B/qwen4/build"
cp "$PORT/arch/gfx1151/runtime/kfd_consts.inc" "$B/kfd_consts.inc"
cp "$PORT/arch/gfx1151/runtime/kfd.asm" "$PORT/arch/gfx1151/runtime/kfd_kprof.inc" "$B/"
cp "$PORT/arch/gfx1201/runtime/model_paths.inc" "$B/model_paths.inc"
cp "$PORT"/arch/gfx1201/engines/qwen4/*.asm "$PORT"/arch/gfx1201/engines/qwen4/*.inc "$PORT"/arch/gfx1201/engines/qwen4/verify_unit.py "$B/qwen4/"
# gfx1151 overlay: the chunked prefill (prefill_qwen4.asm/.inc) replaces the shared copies, which other targets
# (upstream gfx1100) keep building unchanged
cp "$PORT"/arch/gfx1151/engines/qwen4/prefill_qwen4.asm "$PORT"/arch/gfx1151/engines/qwen4/prefill_qwen4.inc "$B/qwen4/"
cd "$B/qwen4"
KERNELS=$(sed -n '/^KERNELS :=/,/^KERNEL_BINS/p' "$PORT/arch/gfx1201/engines/qwen4/Makefile" | grep -o 'k_[a-z0-9_]*')
QSA_KERNELS="k_qsa_qk_rope k_qsa_iprep k_qsa_score k_qsa_topk k_qsa_attn k_qsa_combine"
LMH_KERNELS=""
[ "$LMH" = 1 ] && LMH_KERNELS="k_lmh_screen_b1 k_lmh_pick"
for k in $KERNELS $QSA_KERNELS $LMH_KERNELS; do
  src="$KBIN/$k.bin"; case "$k" in k_qsa_*) src="$KBIN_QSA/$k.bin" ;; k_lmh_*) src="$KBIN_LMH/$k.bin" ;; esac
  case " $GEMV_KERNELS " in *" $k "*) src="$KBIN_GEMV/$k.bin" ;; esac   # main.asm's KSLOT_CHECK checks it fits
  [ "$k" = k_gemv_q4_0_b4_fast ] && [ "$Q4GEMV_LEGACY" != 1 ] && src="$KBIN_Q4GEMV/$k.bin"
  if [ -f "$src" ]; then cp "$src" build/
  elif [ "$PLACEHOLDER" = 1 ]; then head -c 512 /dev/zero > "build/$k.bin"; echo "placeholder $k.bin" >&2
  else echo "missing gfx1151 kernel $src" >&2; exit 1; fi
done
if [ "$DEC" = 1 ]; then
  # Drop-in replacements (same kernarg, launch and results bit for bit; tests/qwen4ctx/run_dec_tests.sh) take the
  # translated blob's name and code slot; k_dec_router_dedup has its own slot and call sites (-DGFX1151_DEC).
  for p in hc_norm:4096 hc_comb_norm:8192 hc_pre_mix:4096 scale_silu:4096 quant_q8_1:1024 swiglu:4096 router_dedup:4096 \
           moe_dn_q5k_b128:4096 moe_dn_q6k_b128:4096 q8hc_k8192:4096; do
    k=${p%%:*}; slot=${p##*:}; src="$KBIN_DEC/k_dec_$k.bin"
    [ -f "$src" ] || { echo "missing gfx1151 decode kernel $src (run build_dec.sh)" >&2; exit 1; }
    [ "$(stat -c %s "$src")" -le "$slot" ] || { echo "$src does not fit its $slot-byte code slot" >&2; exit 1; }
    case "$k" in
      router_dedup) cp "$src" build/ ;;
      q8hc_*) cp "$src" "build/k_gemv_q8_b4_${k#q8hc_}.bin" ;;
      *) cp "$src" "build/k_$k.bin" ;;
    esac
  done
fi
if [ "$PF" = 1 ]; then
  for k in pf_gdn_scan pf_gdn_scan_h pf_conv_c pf_misc_ple_gate pf_misc_ple_conv pf_misc_attn_dense pf_misc_rowdot pf_misc_mtp_pack pf_misc_rowcopy pf_qsa_fattn pf_hc_cn pf_hc_silu pf_moe_topk pf_moe_group; do
    [ -f "$PF_KBIN/$k.bin" ] || { echo "missing prefill kernel $k.bin in $PF_KBIN (run build_prefill.sh)" >&2; exit 1; }
    cp "$PF_KBIN/$k.bin" build/
  done
  if [ "$PF_GEMV" != 1 ]; then
    cp "$PORT/arch/gfx1151/engines/qwen4ctx/pf_gemm/pf_abi.inc" .
    for k in gdn_in qsa_in out hc_dn hc_up shexp_gu shexp_dn bf16_router bf16_ple bf16_indexer moe_group \
             moe_hgu_q4k moe_hgu_q5k moe_hgu_iq4xs moe_hdn_q5k_y16 moe_hdn_q6k_y16 mtp_eh mtp_hc_dn mtp_hc_up mtp_kv hc_upmix \
             ba h16_gdn_in h16o_gdn_in h16_qsa_in h16_out h16_shexp_dn h16_shexp_gu h16a_shexp_dn; do
      f="pf_gemm_${k}_c$PF_C.bin"
      [ -f "$PF_GEMM_KBIN/$f" ] || { echo "missing pf_gemm kernel $f in $PF_GEMM_KBIN (run pf_gemm/build_pf.sh; PF_C 128|256|512|1024|2048|4096)" >&2; exit 1; }
      cp "$PF_GEMM_KBIN/$f" build/
    done
    [ -f "$PF_GEMM_KBIN/pf_gemm_moe_combine_h.bin" ] || { echo "missing pf_gemm kernel pf_gemm_moe_combine_h.bin" >&2; exit 1; }
    cp "$PF_GEMM_KBIN/pf_gemm_moe_combine_h.bin" build/
  fi
fi
W="-Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs -DQSA_CTX -DKFD_START_RC -DPLE_RESIDENT -DPLE_B4 -DHC_UP_MIX -DQ4_MAX_SEQ=$MAX_SEQ"
[ "$DEC" = 1 ] && W="$W -DGFX1151_DEC"
[ "$LMH" = 1 ] && W="$W -DLMH_SCREEN"
if [ "$Q4GEMV_LEGACY" != 1 ] && [ "$PLACEHOLDER" != 1 -o -f "$KBIN_Q4GEMV/k_gemv_q4_0_b4_fast.rows" ]; then
  # the gfx1151 k_gemv_q4_0_b4_fast does 2^n rows per workgroup (K = 2048, K = 4096); the engine sizes its grid
  # from the same n
  read -r q4r2k q4r4k < "$KBIN_Q4GEMV/k_gemv_q4_0_b4_fast.rows"
  log2() { case "$1" in 1) echo 0 ;; 2) echo 1 ;; 4) echo 2 ;; 8) echo 3 ;; 16) echo 4 ;; 32) echo 5 ;; *) echo bad ;; esac; }
  n2k=$(log2 "$q4r2k"); n4k=$(log2 "${q4r4k:-x}")
  if [ "$n2k" = bad ] || [ "$n2k" = 0 ] || [ "$n4k" = bad ]; then
    echo "bad rows per workgroup '$q4r2k $q4r4k' in $KBIN_Q4GEMV/k_gemv_q4_0_b4_fast.rows" >&2; exit 1
  fi
  W="$W -DQ4GEMV_ROWS_LOG2=$n2k -DQ4GEMV_ROWS_LOG2_K4096=$n4k"
fi
RDEFS=()
[ "$KPROF" = 1 ] && RDEFS+=(-DKFD_KPROF)
"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs "${RDEFS[@]}" -I.. -f elf64 ../kfd.asm -o build/kfd.o
"$NASM" $W -I.. -I. -f elf64 gguf_qwen4.asm -o build/gguf_qwen4.o
DEFS=()
[ "$PRINT_IDS" = 1 ] && DEFS+=(-DPRINT_IDS)
[ "${DUMP_PF_LOGITS:-0}" = 1 ] && DEFS+=(-DDUMP_PF_LOGITS)   # first generated token's logits to stderr (A/B checks)
SDEFS=()
[ "$SERVE" = 1 ] && SDEFS+=(-DSERVE_STDIN)
[ "$QSA_LEGACY" = 1 ] && SDEFS+=(-DQSA_LEGACY_DENSE)
"$NASM" $W "${DEFS[@]}" -I.. -I. -f elf64 tokenizer_qwen4.asm -o build/tokenizer_qwen4.o
PDEFS=()
PF_OBJ=()
if [ "$PF" = 1 ]; then
  PDEFS+=(-DPF_CHUNK "-DPF_C=$PF_C")
  [ "$PF_MOE_C" != "$PF_C" ] && PDEFS+=("-DPF_MOE_C=$PF_MOE_C")
  [ "$PF_MOE_C" != "$PF_C" ] && [ "${GDN_PIPE:-1}" = 1 ] && PDEFS+=(-DPF_GDN_PIPE)  # GDN piece pipeline (0: plain piece loop, A/B)
  [ "$PF_GEMV" = 1 ] && PDEFS+=(-DPF_GEMV_FALLBACK)
  [ "${DUMP_QKVZMAX:-0}" = 1 ] && PDEFS+=(-DDUMP_QKVZMAX)   # f16 range check of the QKVZ rows (stderr; off by default)
  [ "$PF_H16" = 1 ] && PDEFS+=(-DPF_H16)           # dense f16 GEMMs (gdn_in/qsa_in/out/shexp_dn; 0 = iu8, A/B)
  PDEFS+=(-DPF_QSA)                               # K/V + indexer keys go through the context store (qwen4_ctx.inc)
  [ "${DUMP_YMAX:-0}" = 1 ] && PDEFS+=(-DDUMP_YMAX)  # per-layer max |Ypair|, max |H| to stderr (f16 range check)
  "$NASM" $W -DMTP_K=$MTP_K "${PDEFS[@]}" -I.. -I. -f elf64 prefill_qwen4.asm -o build/prefill_qwen4.o
  PF_OBJ+=(build/prefill_qwen4.o)
fi
"$NASM" $W -DMTP_K=$MTP_K "${DEFS[@]}" "${SDEFS[@]}" "${PDEFS[@]}" -I.. -I. -f elf64 main.asm -o build/main.o
ld -static -nostdlib -z noexecstack -o build/qwen4_kfd build/main.o build/gguf_qwen4.o build/tokenizer_qwen4.o build/kfd.o "${PF_OBJ[@]}"
# Plasm's own unit test (test_unit.asm + verify_unit.py oracle)
"$NASM" $W -I.. -I. -f elf64 test_unit.asm -o build/test_unit.o
ld -static -nostdlib -z noexecstack -o build/test_unit build/test_unit.o build/kfd.o
if readelf -lW build/qwen4_kfd | grep -q INTERP; then echo "not static" >&2; exit 1; fi
sha256sum build/qwen4_kfd build/test_unit
[ "$PLACEHOLDER" = 1 ] && echo "LINK CHECK ONLY: placeholder blobs, do not run" >&2
echo BUILD OK "$B/qwen4/build" "Q4_MAX_SEQ=$MAX_SEQ"
