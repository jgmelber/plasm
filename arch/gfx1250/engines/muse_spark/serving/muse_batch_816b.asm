; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; arch/gfx1250/engines/muse_spark/serving/muse_batch_816b.asm
; True Continuous Batching 816B-A42B Verify + Batched DFlash2 Draft Engine
; (100% Zero-Libc x86-64 NASM, 8x gfx1250 TP8/EP8, c = 1..64)
;
; Exported ABI:
; i32 muse_cb_init(void) -> eax = 0 or < 0
; i32 muse_cb_forward_816b(rdi = const CbFwdArgs *args) -> eax = 0 or < 0
; i32 muse_cb_dflash2_step(rdi = const CbDfArgs *args) -> eax = 0 or < 0
;
; Architecture:
; - Dedicated 4.0 GiB/GPU Paged KV Pool (8,192 pages = 131,072 tokens = full
; c=64 at 1k/1k!) completely isolated from MuseLayer.kv_cache_k/v so the
; c=1 fast path retains 100% zero-overhead 128/128 bit-exact CLI parity.
; - Dedicated 640 MiB/GPU DFlash2 Per-Request KV Rings (64 reqs x 5 layers x
; 2048 slots x 128 F32 x 2) for zero cross-request bleed in batched DFlash2!
; - Single coherent GTT metadata slab (512 KiB) shared by all 8 GPUs.
; - Zero host syncs across all 62 target layers (and all 5 DFlash2 layers).
; - All GPU kernels loaded with +4096 B executable guard padding.
; ============================================================================
bits 64
default rel

%include "serving_consts.inc"
%include "scheduler_consts.inc"
%include "muse_batch_consts.inc"
%include "../muse_consts.inc"
%include "../dflash2/dflash2_consts.inc"
%include "kfd_consts.inc"
%define PLASM_PROF_EXTERN
%include "plasm_prof.inc"

%define SYS_read                0
%define SYS_open                2
%define SYS_close               3
%define SYS_fstat               5
%define STAT_BUF_SIZE           144
%define STAT_ST_SIZE_OFF        48
%define SYS_clock_gettime       228
%define CLOCK_MONOTONIC         1

%define CB_KA_POOL_SZ           8388608         ; 8 MiB/GPU VRAM kernarg ring
%define KFD_ALLOC_VRAM_EXEC     (KFD_ALLOC_VRAM_PUBLIC | KFD_MEM_EXECUTABLE)
%define MS_INV_RES_TEMP_F32     0x40555555      ; 1.0 / 0.3 = 3.3333333f

%ifdef MS_SPX_TP4
%define CB_KV_FP8_PAGE_B        4096            ; 16 toks * 4 KV heads * 64 * 1B
%define CB_KV_FP8_SC_PAGE_B     256             ; 16 toks * 4 KV heads * 4B
%define CB_KV_BF16_PAGE_B       8192            ; 16 toks * 4 KV heads * 64 * 2B
%define CB_DF_KV_PLANE_SH       26              ; 64 MiB/plane (64 * 1 MiB BF16 rings)
%define CB_DF_KV_LAYER_SH       27              ; 128 MiB/layer (640 MiB/GPU total)
%define CB_SK_ML_OFF            (96 * 1024 * 1024)
%else
%define CB_KV_FP8_PAGE_B        2048            ; 16 toks * 2 KV heads * 64 * 1B
%define CB_KV_FP8_SC_PAGE_B     128             ; 16 toks * 2 KV heads * 4B
%define CB_KV_BF16_PAGE_B       4096            ; 16 toks * 2 KV heads * 64 * 2B
%define CB_DF_KV_PLANE_SH       27              ; 128 MiB/plane (128 * 1 MiB)
%define CB_DF_KV_LAYER_SH       28              ; 256 MiB/layer
%define CB_SK_ML_OFF            (48 * 1024 * 1024)
%endif
; Split FULL/SWA KV layout (all 64-bit):
;   [0 .. 16 * FULL_LAYER_B)                         : 16 contiguous FULL layers (idx_full = il >> 2)
;   [16 * FULL_LAYER_B .. + 46 * SWA_LAYER_B)        : 46 contiguous SWA layers  (idx_swa  = il - ((il + 2) >> 2))
%if (CB_KV_N_FULL_LAYERS + CB_KV_N_SWA_LAYERS) != MS_N_LAYER
    %error "CB_KV_N_FULL_LAYERS + CB_KV_N_SWA_LAYERS must equal MS_N_LAYER (62)"
%endif
%define CB_KV_TOTAL_LAYER_PAGES     (CB_KV_N_FULL_LAYERS * CB_KV_FULL_PAGES + CB_KV_N_SWA_LAYERS * CB_KV_SWA_PAGES)
%if (CB_KV_TOTAL_LAYER_PAGES * 2 * CB_KV_FP8_PAGE_B) > (MS_N_LAYER * 2 * CB_KV_POOL_PAGES * CB_KV_FP8_PAGE_B)
    %error "KV_SWA_SPLIT VRAM budget exceeded: (16*CB_KV_FULL_PAGES + 46*CB_KV_SWA_PAGES) > 62*CB_KV_POOL_PAGES"
%endif
%if CB_KV_FULL_PAGES > 1048575
    %error "CB_KV_FULL_PAGES exceeds 4 GiB FP8 plane limit (1048575 pages)"
%endif
%if CB_KV_SWA_PAGES < 16384
    %error "CB_KV_SWA_PAGES below safe floor (16384 pages)"
%endif
%define CB_KV_FP8_FULL_PLANE_B      (CB_KV_FULL_PAGES * CB_KV_FP8_PAGE_B)
%define CB_KV_FP8_FULL_LAYER_B      (2 * CB_KV_FP8_FULL_PLANE_B)
%define CB_KV_FP8_SWA_PLANE_B       (CB_KV_SWA_PAGES * CB_KV_FP8_PAGE_B)
%define CB_KV_FP8_SWA_LAYER_B       (2 * CB_KV_FP8_SWA_PLANE_B)
%define CB_KV_FP8_SWA_REGION_OFF    (CB_KV_N_FULL_LAYERS * CB_KV_FP8_FULL_LAYER_B)
%define CB_KV_FP8_TOTAL_B           (CB_KV_FP8_SWA_REGION_OFF + CB_KV_N_SWA_LAYERS * CB_KV_FP8_SWA_LAYER_B)

%define CB_KV_FP8_SC_FULL_PLANE_B   (CB_KV_FULL_PAGES * CB_KV_FP8_SC_PAGE_B)
%define CB_KV_FP8_SC_FULL_LAYER_B   (2 * CB_KV_FP8_SC_FULL_PLANE_B)
%define CB_KV_FP8_SC_SWA_PLANE_B    (CB_KV_SWA_PAGES * CB_KV_FP8_SC_PAGE_B)
%define CB_KV_FP8_SC_SWA_LAYER_B    (2 * CB_KV_FP8_SC_SWA_PLANE_B)
%define CB_KV_FP8_SC_SWA_REGION_OFF (CB_KV_N_FULL_LAYERS * CB_KV_FP8_SC_FULL_LAYER_B)
%define CB_KV_FP8_SC_TOTAL_B        (CB_KV_FP8_SC_SWA_REGION_OFF + CB_KV_N_SWA_LAYERS * CB_KV_FP8_SC_SWA_LAYER_B)

%define CB_KV_BF16_FULL_PLANE_B     (CB_KV_FULL_PAGES * CB_KV_BF16_PAGE_B)
%define CB_KV_BF16_FULL_LAYER_B     (2 * CB_KV_BF16_FULL_PLANE_B)
%define CB_KV_BF16_SWA_PLANE_B      (CB_KV_SWA_PAGES * CB_KV_BF16_PAGE_B)
%define CB_KV_BF16_SWA_LAYER_B      (2 * CB_KV_BF16_SWA_PLANE_B)
%define CB_KV_BF16_SWA_REGION_OFF   (CB_KV_N_FULL_LAYERS * CB_KV_BF16_FULL_LAYER_B)
%define CB_KV_BF16_TOTAL_B          (CB_KV_BF16_SWA_REGION_OFF + CB_KV_N_SWA_LAYERS * CB_KV_BF16_SWA_LAYER_B)

; Offsets inside coherent GTT metadata slab (cb_shared_meta)
%ifdef MS_SPX_TP4
%include "cb_desc_vram_fwd.inc"
%else
%define CB_SM_SIZE              1048576         ; 1 MiB (covers 128 reqs * 640 pages * 2 tables + DF)
%define CB_SM_TOK_IDS           0x00000         ; u32[2048]        (  8 KiB)
%define CB_SM_TOK_META          0x02000         ; u64[2048]        ( 16 KiB)
%define CB_SM_ATTN_TILES        0x06000         ; AttnTileDesc[512](  8 KiB)
%define CB_SM_BT_FULL           0x08000         ; u32[128 * 640]   (320 KiB)
%define CB_SM_BT_SWA            0x58000         ; u32[128 * 640]   (320 KiB)
%define CB_SM_DF_CTX_IDX        0xA8000         ; u32[2048]        (  8 KiB)
%define CB_SM_DF_CTX_META       0xAA000         ; u64[2048]        ( 16 KiB)
%define CB_SM_DF_TOK_IDS        0xAE000         ; u32[1024]        (  4 KiB)
%define CB_SM_DF_SLOTS          0xAF000         ; u32[128]         (512 B)
%define CB_SM_DF_BASEPOS        0xAF400         ; u32[128]         (512 B)
%define CB_SM_LM_ROWS           0xAF800         ; u32[2048]        (  8 KiB, selective LM row map)
%endif

; Kernel indices (39 total: 30 from serving/build/, 9 from g_kern_dir/)
%define CK_EMBED                0
%define CK_SPLIT_RTR            1
%define CK_QKVG_ROPE_PKV        2
%define CK_GQA_MIXED            3
%define CK_RS_8GPU              4
%define CK_AG_8GPU              5
%define CK_RES_GATE             6
%define CK_MOE_BUCKET           7
%define CK_MOE_GATHER           8
%define CK_RMSNORM_TILES        9
%define CK_MOE_SCATTER          10
%define CK_MOE_GU_MXFP4         11
%define CK_MOE_DN_MXFP4         12
%define CK_MOE_GU_BF16          13
%define CK_MOE_DN_BF16          14
%define CK_DF_TAPS_PACK         15
%define CK_DF_DYN_CONV          16
%define CK_DF_QKV_ROPE_RING     17
%define CK_DF_GQA_128           18
%define CK_GQA_PAGED            19
%define CK_RS_BF16              20
%define CK_AG_BF16              21
%define CK_SPLIT_RTR_BF16       22
%define CK_MOE_SCAT_BF16        23
%define CK_AG_ATTN_TAIL         24
%define CK_AG_POSTFFN_TAIL      25
%define CK_AG_PREEXP_Q4         26
%define CK_GEMM_BF16_M32        27
%define CK_REDUCE_SPLITK        28
%define CK_MOE_BUCKET_FAST      29
%define CK_LAMP_PUSH_RS         30
%define CK_LAMP_RS_PUSH_AG      31
%define CK_LAMP_PUSH_AG         32
%define CK_LAMP_AG_BF16         33
%define CK_LAMP_AG_ATTN_TAIL    34
%define CK_LAMP_AG_PREEXP_Q4    35
%define CK_LAMP_AG_POSTFFN_TAIL 36
%define CK_MOE_GU_PERSIST       37
%define CK_MOE_DN_PERSIST       38
%define CK_MOE_GATHER_PERSIST   39
%define CK_RMSNORM_TILES_PERSIST 40
%define CK_GEMM_BF16_M64        41
%define CK_GEMM_FP8_M64         42
%define CK_LMHEAD_SCREEN_RESCORE 43
%define CK_LAMP_AG_8K_F32       44
%define CK_DF_GQA_128_B8        45
%define CK_DF_GQA_128_WMMA      46
%define CK_DF_SWIGLU_FP8        47
%define CK_MOE_NORM_SCAT_BF16   48
%define CK_GQA_MIXED_SPLITKV    49
%define CK_GQA_SPLITKV_MERGE    50
%define CK_GEMM_BF16_M64_N64    51
%define CK_GEMM_FP8_M64_N64     52
%define CK_MOE_BUCKET_M32       53
%define CK_MOE_GU_M32_PERSIST   54
%define CK_MOE_DN_M32_PERSIST   55
%define CK_DF_CONV_NORM_FP8     56
%define CK_DF_GQA_WMMA_SPLITKV  57
%define CK_DF_GQA_MERGE_FP8     58
%define CK_SPLIT_RTR_PUSH_AG    59
%define CK_MOE_NORM_SCAT_PUSH_RS 60
%define CK_REDUCE_SK_PUSH_AG    61
%define CK_SPLIT_RTR_ROUTER_AG  62
%define CK_QKVG_ROPE_PKV_FP8    63
%define CK_GQA_MIXED_SPLITKV_FP8 64
%define CK_DF_TOP1_FP8          65
%define CK_DF_TOP1_REDUCE       66
%define CK_GEMM_BF16_M64_AB     67
%define CK_GEMM_FP8_M64_AB      68
%define CK_GEMM_BF16_M64_AB_RS  69
%define CK_LAMP_BCAST8K         70
%define CK_LAMP_AR1HOP_ATTN_TAIL 71
%define CK_LAMP_AR1HOP_8K_F32   72
%define CK_GEMM_BF16_M16_AB     73
%define CK_GEMM_FP8_M16_AB      74
%define CK_REDUCE_SK_BCAST8K    75
%define CK_GEMM_BF16_M16_AB_SK  76
%define CK_GEMM_FP8_M16_AB_SK   77
%define CK_LAMP_AR1HOP_ATTN_4WG_TP4 78
%define CK_LAMP_AG_POSTFFN_4WG_TP4  79
%define CK_MOE_NORM_SCAT_AR1HOP_4K  80
%define CK_LAMP_AR1HOP_8K_F32_FUSED 81
%define CK_SPLIT_AG_PREEXP_Q4       82
%define CK_ROUTER_BUCKET_FUSED      83
%define CK_SERVING_COUNT        84
; Shared kernels from g_kern_dir (build/)
%define CK_RMSNORM              84
%define CK_RMSNORM_BF16         85
%define CK_GEMM_BF16_N128       86
%define CK_MOE_ROUTER           87
%define CK_QUANT_MXFP4          88
%define CK_F32_TO_BF16          89
%define CK_XGMI_BARRIER         90
%define CK_SWIGLU               91
%define CK_LMHEAD_ARGMAX        92
%define CK_GEMM_BF16_N128_SA    93
%assign CK_COUNT 94
%ifdef CB_S3
%assign CK_S3 CK_COUNT
%assign CK_COUNT CK_COUNT+1
; TP4 uses zero-copy block tables. Reserve two 12 KiB slices of that unused
; space. Each list is at most 576 * 16 bytes. Keep the SWA list intact.
%define CB_SM_S3_EDGE           0x22000
%define CB_SM_S3_BODY           0x25000
extern cb_s3_mode
%endif
%ifdef CB_S4
%assign CK_S4 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_S4_OPT CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_S4_LATE CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_S4_B1_UNCOND CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_S4_B1_SKIP CK_COUNT
%assign CK_COUNT CK_COUNT+1
extern cb_s4_mode
%endif
%ifdef CB_D3
%assign CK_D3_PRE CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_D3_QKV CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_D3_O CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_D3_POST CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_D3_POST_KG8 CK_COUNT
%assign CK_COUNT CK_COUNT+1
extern cb_d3_mode
%endif
%ifdef CB_DECODE_KNOBS
%assign CK_MOE_DN_PERSIST_1280 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_DN_PERSIST_1536 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_DN_PERSIST_2560 CK_COUNT
%assign CK_COUNT CK_COUNT+1
extern cb_dn_wgs
%endif
%ifdef MS_SPX_TP4
extern cb_df_splits, cb_swa_splits
%assign CK_GQA_MIXED_SPLITKV_FP8_SWADIRECT CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_LAMP_AR1HOP_ATTN_4WG_TP4_BURST CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_GU_PERSIST_TK512 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_DN_PERSIST_TK512 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GQA_MIXED_SPLITKV_FP8_SWA9_TR CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GQA_MIXED_SPLITKV_FP8_SWA9_CORE CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GQA_MIXED_SPLITKV_FP8_SWA9_ZERO CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_LAMP_AR1HOP_ATTN_4WG_TP4_BURST_MIN CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_LAMP_AG_POSTFFN_4WG_TP4_MIN CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_NORM_SCAT_AR1HOP_4K_MIN CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_SPLIT_AG_PREEXP_Q4_MIN CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_DF_GQA_WMMA_SPLITKV_DF9_KEEP CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_DF_CONV_NORM_FP8_DYN9_LEAN CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_GU_V11_CUT1 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_GU_V11_CUT2 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_GU_V11_CUT12 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_DN_V11_CUT3A CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_DN_V11_CUT3B CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_DN_V11_CUT4 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_MOE_DN_V11_CUT34 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GEMM_FP8_M16_AB_SK_GEM9_PK CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GEMM_FP8_M16_AB_SK_GEM9_FASTPK CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GEMM_FP8_M16_AB_SK_GEM9_MASK CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GEMM_FP8_M16_AB_SK_GEM9_FAST CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GEMM_FP8_M16_AB_SK_EPI_FAST CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_D3_O_PUSH_N64 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_CK78_RECV_1WG CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_CK79_1WG_NO_SSQ CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_D3_POST_PUSH_N64 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_CK79_RECV_1WG CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_GU_DEDUP_SC CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_GU_TDM3 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_GU_DSWAIT CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_GU_ALL CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_DN_BANK CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_DN_VGPR_SC CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_DN_TDM3_DS CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_DN_ALL CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_E1_DN_ALL_VGPR CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_D4_GU_BF16 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V14_D4_DN_BF16 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V15_D1_CK77_BATCHED CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V15_D1_ROPE_BATCHED CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V15_QKV_WIDE CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V15_STATIC_GATE_INIT CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V15_CK78_4WG_SG CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V15_CK78_4WG_SG_PK CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V15_CK79_4WG_SG CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V15_CK79_4WG_SG_PK CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V16_CK80_COMBO CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V16_QKVG_ROPE_PKV_FP8_ATOM CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V16_PLASM16_TO_ATOM256_REPACK CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V16_CHECK_16L_GTT CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V16_PLASM16_TO_ATOM256_SWA_REPACK CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V17_D3_QKVG_WIDE_KVWRITE_ATOM CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V17_CK79_4WG_SG_PK_TAP CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V18_QKV_V2_QWRAP CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V18_QKV_V2_QGATE CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V18_E1_DN_TDM3_DS_1152 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_V19_ROUTER_BUCKET_RING1_M8 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GEMM_BF16_BIG_AB CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GEMM_BF16_BIG_AB_RS CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GQA_DECODE_SHKV_FP8 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GQA_SPLITKV_MERGE_PAR CK_COUNT
%assign CK_COUNT CK_COUNT+1
%assign CK_GQA_EXTEND_FP8 CK_COUNT
%assign CK_COUNT CK_COUNT+1
%endif

; v17 Pair #3 fused D3 QKVG wide + ATOM/Legacy KV writer constants
%define CB_V17_HEAD_DONE_SZ     4096    ; dedicated per-rank 4 KiB (0x1000) VRAM counter buffer (head_done[320] = 1280 B)
%define CB_V17_QKV_FUSE_GRID_X  73728   ; 288 WGs x 256 threads
%define CB_V17_QKV_FUSE_BLOCK_X 256
%define CB_V17_QKV_FUSE_LDS     108544

; v16 ATOM Q8 per-GPU working slab offsets (9,396,224 B = 8.96 MiB/GPU, KFD_ALLOC_VRAM_PUBLIC)
%define CB_V16_WS_Q_FP8         0x000000    ; 256 KiB: fp8[M, 32, 64]
%define CB_V16_WS_GATE_BF16     0x040000    ; 256 KiB: bf16[M, 32, 64]
%define CB_V16_WS_SPLIT_O       0x080000    ; 8 MiB:   fp16[2048, 32, 64]
%define CB_V16_WS_SPLIT_LSE     0x880000    ; 256 KiB: fp32[2048, 32]
%define CB_V16_WS_META          0x8C0000    ; 64 KiB:  persistent metadata
%define CB_V16_WS_CTX_LENS      0x8D0000    ; 4 KiB:   i32[8]
%define CB_V16_WS_KV_IDX        0x8D1000    ; 132 KiB: i32[8 * 4160]
%define CB_V16_WS_COUNTERS      0x8F2000    ; 8 KiB:   16 full layers x 8 reqs x 64 B
%define CB_V16_WS_STATUS        0x8F4000    ; 4 KiB:   16 full layers x 16 B
%define CB_V16_WS_REPACK_KA     0x8F5000    ; 4 KiB:   dedicated 64 B repack kernarg slot
%define CB_V16_ATOM_WS_SZ       0x8F6000    ; 9,396,224 B (~8.96 MiB/GPU)
%define CB_V16_ATOM_BT_BYTES    (64 * 4160 * 4) ; 1,064,960 B coherent GTT
%define CB_V16_ATOM_CO_MAX_SZ   262144      ; 256 KiB staging buffer for .co ELF64
%define CB_V16_ATOM_LDS_BYTES   208896      ; exact dynamic LDS for ATOM Q8
%define CB_V16_ATOM_GRID_X      65536       ; 256 WGs x 256 threads (Wave32)
%define CB_V16_ATOM_BLOCK_X     256         ; 8 Wave32 waves/WG

; v16c ATOM SWA 2tg no-preload per-GPU working slab (1,601,536 B = 1.527 MiB/GPU, KFD_ALLOC_VRAM_PUBLIC)
; Completely decoupled from full-attn WS; 0 B allocated when PLASM_V16_ATOM_SWA=0!
; v22: SWA workspace sized for ATOM_V16_SWA_MAX_BATCH = 64 (M = 512 rows). The v16c layout
; (Q 256 KiB, gate 256 KiB) only held M <= 128 / M <= 64 rows: gate rows 65+ would overwrite
; CTX_LENS / KV_INDPTR / REPACK_KA / KV_INDICES. Q and gate are written by A3 only when
; cb_v16_atom_swa_act == 1, so v16c (cap 8) was safe; the new cap needs the new layout.
%define CB_V16_SWA_MAX_ROWS      512        ; 64 requests x q_len 8
%define CB_V16_SWA_WS_Q_FP8      0x000000   ; 1 MiB:   fp8[512, 32, 64]  (2048 B/row)
%define CB_V16_SWA_WS_GATE_BF16  0x100000   ; 2 MiB:   bf16[512, 32, 64] (4096 B/row)
%define CB_V16_SWA_WS_CTX_LENS   0x300000   ; 4 KiB:   i32[64]
%define CB_V16_SWA_WS_KV_INDPTR  0x301000   ; 4 KiB:   i32[64]
%define CB_V16_SWA_WS_REPACK_KA  0x302000   ; 4 KiB:   dedicated 64 B SWA repack kernarg slot
%define CB_V16_SWA_WS_KV_INDICES 0x303000   ; 1,064,960 B (0x104000): static u32[64, 4160] = 16*slot+(j&15)
%define CB_V16_SWA_WS_SZ         0x407000   ; 4,222,976 B (~4.03 MiB/GPU)
%if (CB_V16_SWA_WS_GATE_BF16 - CB_V16_SWA_WS_Q_FP8) < (CB_V16_SWA_MAX_ROWS * 2048)
%error "v22 SWA WS: Q_FP8 region too small for CB_V16_SWA_MAX_ROWS"
%endif
%if (CB_V16_SWA_WS_CTX_LENS - CB_V16_SWA_WS_GATE_BF16) < (CB_V16_SWA_MAX_ROWS * 4096)
%error "v22 SWA WS: GATE_BF16 region too small for CB_V16_SWA_MAX_ROWS"
%endif
%if (CB_V16_SWA_WS_KV_INDICES + 64 * 4160 * 4) > CB_V16_SWA_WS_SZ
%error "v22 SWA WS: KV_INDICES overflows CB_V16_SWA_WS_SZ"
%endif
%define CB_V16_SWA_KV_BYTES      (46 * 1024 * 131072) ; 6,174,015,488 B = 5.75 GiB/GPU (64 slots x 16 pages x 46L)
%define CB_V16_SWA_LDS_BYTES     196608     ; exact dynamic LDS for ATOM SWA 2tg (3 slots/wave)
%define CB_V16_SWA_BLOCK_X       256        ; 8 Wave32 waves/WG

%define CB_DFP8_ACT_SC_OFF      0x02800000  ; +40 MiB inside 80 MiB TP4 df_ctx_taps (covers n_ctx <= 4096)

; Per-GPU CB workspace pointers (320 bytes)
struc CbGpuWs
    .x_hidden:          resq 1          ; +0x000 f32[1024, 8192]     (32 MiB)
    .x_norm:            resq 1          ; +0x008 f32[1024, 8192]     (32 MiB)
    .x_bf16:            resq 1          ; +0x010 bf16[1024, 8192]    (16 MiB)
    .qkvg_out:          resq 1          ; +0x018 f32[1024, 2304]     ( 9 MiB)
    .q_rot:             resq 1          ; +0x020 f32[1024, 1024]     ( 4 MiB)
    .attn_gate:         resq 1          ; +0x028 f32[1024, 1024]     ( 4 MiB)
    .attn_out_bf16:     resq 1          ; +0x030 bf16[1024, 1024]    ( 2 MiB)
    .rtr_preexp_out:    resq 1          ; +0x038 f32[1024, 768]      ( 3 MiB)
    .router_logits:     resq 1          ; +0x040 f32[1024, 256]      ( 1 MiB)
    .topk_ids:          resq 1          ; +0x048 i32[1024, 8]        (32 KiB)
    .topk_weights:      resq 1          ; +0x050 f32[1024, 8]        (32 KiB)
    .moe_pre:           resq 1          ; +0x058 f32[1024, 4096]     (16 MiB)
    .moe_pre_q4:        resq 1          ; +0x060 u8[1024, 2048]      ( 2 MiB)
    .moe_pre_sc:        resq 1          ; +0x068 u8[1024, 128]       (128 KiB)
    .moe_pre_bf16:      resq 1          ; +0x070 bf16[1024, 4096]    ( 8 MiB)
    .tile_local_e:      resq 1          ; +0x078 i32[CB_MAX_TILES]
    .tile_tok_ids:      resq 1          ; +0x080 i32[CB_MAX_TILES * 16]
    .tok_tile_slot:     resq 1          ; +0x088 i32[CB_MAX_M * 8]
    .meta:              resq 1          ; +0x090 u32[16]             (64 B)
    .tile_a_q4:         resq 1          ; +0x098 u8[CB_MAX_TILES*16, 2048]
    .tile_a_sc:         resq 1          ; +0x0A0 u8[CB_MAX_TILES*16, 128]
    .tile_mid_q4:       resq 1          ; +0x0A8 u8[CB_MAX_TILES*16, 2048]
    .tile_mid_sc:       resq 1          ; +0x0B0 u8[CB_MAX_TILES*16, 128]
    .tile_a_bf16:       resq 1          ; +0x0B8 bf16[CB_MAX_TILES*16, 4096]
    .tile_mid_bf16:     resq 1          ; +0x0C0 bf16[CB_MAX_TILES*16, 4096]
    .tile_dn_f32:       resq 1          ; +0x0C8 f32[CB_MAX_TILES*16, 4096]
    .taps_bf16:         resq 1          ; +0x0D0 bf16[1024, 40960]   (80 MiB)
    .logits:            resq 1          ; +0x0D8 f32[1024, 25256]    (104 MiB)
    ; DFlash2 batched scratch (all disjoint from taps_bf16!, sized for M_df=1024)
    .df_ctx_taps:       resq 1          ; +0x0E0 bf16[2048, 5120]    (20 MiB)
    .df_conv_dyn:       resq 1          ; +0x0E8 f32[1024, 2048]     ( 8 MiB)
    .df_qkv_out:        resq 1          ; +0x0F0 f32[1024, 1280]     ( 5 MiB)
    .df_q:              resq 1          ; +0x0F8 f32[1024, 1024]     ( 4 MiB)
    .df_k_blk:          resq 1          ; +0x100 f32[1024, 128]      (512 KiB)
    .df_v_blk:          resq 1          ; +0x108 f32[1024, 128]      (512 KiB)
    .df_gate:           resq 1          ; +0x110 f32[1024, 3584]     (14 MiB)
    .df_up:             resq 1          ; +0x118 f32[1024, 3584]     (14 MiB)
    .df_swiglu_bf16:    resq 1          ; +0x120 bf16[1024, 3584]    ( 7 MiB)
    .kernargs:          resq 1          ; +0x128 8 MiB VRAM kernarg ring
    .ka_cursor:         resq 1          ; +0x130 current offset
    .sk_partials:       resq 1          ; +0x138 32 MiB Split-K GEMM partials scratch
    .sk_tile_done:      resq 1          ; +0x140 64 KiB self-resetting atomic Split-K tile counters
    .ssq_scratch:       resq 1          ; +0x148 8 KiB 3-slot 4-WG L2 Lamport sum_sq scratch (init 0x80000000)
endstruc

; --- Externs from muse_main / safetensors_muse / dflash2 / kfd_mgpu ---
extern g_n_gpus
extern g_dflash2_dir
extern g_kern_dir
extern g_vocab_per_gpu
extern g_embed_tokens_vram
extern g_final_norm
extern g_lm_head
extern g_ep_remap_host
extern st_get_layer
extern muse_print_str
extern muse_print_dec

extern g_df_fc
extern g_df_hidden_norm
extern g_df_final_norm
extern g_df_lm_head
extern g_df_embed_tokens
extern df_st_get_layer
extern df_get_lm_fp8
extern df_get_lm_sc
extern df_get_fp8_quant_kern
extern df_get_fc_fp8
extern df_get_fc_sc
extern df_get_l_fp8
extern df_get_l_sc

extern kfd_mgpu_alloc_vram
extern kfd_mgpu_alloc_vram_p2p
extern kfd_mgpu_alloc_shared
extern kfd_mgpu_enqueue
extern kfd_mgpu_enqueue_sys
extern kfd_mgpu_enqueue_nobar
extern kfd_mgpu_enqueue_norel
extern kfd_mgpu_kick_all
extern kfd_mgpu_sync_all

; Freestanding C11 bridge for v16 ATOM Q8 (atom_v16_bridge.c, zero-libc)
extern atom_v16_co_parse
extern atom_v16_co_map
extern atom_v16_pool_init
extern atom_v16_pool_reset
extern atom_v16_release_slot
extern atom_v16_reap_slots
extern atom_v16_sync_slot
extern atom_v16_any_slot_active_in_tiles
extern atom_v16_plan_step
extern atom_v16_fill_ka
extern atom_v16_check_status_16l
extern atom_v16_check_clean_16l
extern atom_v16_check_gtt_16l
extern atom_v16_swa_co_parse
extern atom_v16_swa_co_parse_rsrc3
extern atom_v16_swa_init_bt
extern atom_v16_swa_reset
extern atom_v16_swa_release_slot
extern atom_v16_swa_reap_slots
extern atom_v16_swa_sync_slot
extern atom_v16_swa_any_slot_active_in_tiles
extern atom_v16_swa_plan_step
extern atom_v16_swa_fill_ka
extern radix_swa_trunc_matches
extern radix_swa_lost_pages
extern sched_swa_trim_keep

section .rodata
%defstr CB_REQS_TEXT CB_MAX_REQS
%defstr CB_FULL_PAGES_TEXT CB_KV_FULL_PAGES
%defstr CB_SWA_PAGES_TEXT CB_KV_SWA_PAGES
%defstr CB_COUNT_TEXT CK_COUNT
m_cb_init_ok:       db 'PLASM-CB-816B: continuous batching engine READY (c=1..', CB_REQS_TEXT, ', ', CB_FULL_PAGES_TEXT, ' full / ', CB_SWA_PAGES_TEXT, ' swa KV pages, ', CB_COUNT_TEXT, ' kernels)',10,0
m_cb_init_err:      db 'PLASM-CB-816B FATAL: init failed err=',0
m_cb_kern_err:      db 'PLASM-CB-816B FATAL: missing kernel: ',0
m_cb_nl:            db 10,0
%ifdef CB_PROFILE
m_prof_hdr:         db 'CB_PROF_L2 M=',0
m_prof_sp:          db ' ',0
m_prof_tags:
    db 'A_attn=',0, 'AR8k=',0, 'B_rtr=',0, 'AG4k=',0, 'C_moe=',0
    db 'AR4k=',0, 'D_pexp=',0, 'AG8k=',0, 'D4_norm=',0
m_prof_fwd:         db 'CB_PROF_FWD M=',0
m_prof_lm:          db ' LM_us=',0
m_prof_tot:         db ' TOT_us=',0
m_prof_df:          db 'CB_PROF_DF M_df=',0
m_prof_dfa:         db ' A_us=',0
m_prof_df5:         db ' L5_us=',0
m_prof_dflm:        db ' LM_us=',0
m_prof_sub_hdr:     db 'CB_PROF_SUB M=',0
m_prof_sub_tags:
    db ' qkvg=',0, ' rope=',0, ' gqa=',0, ' oproj=',0
    db ' gath=',0, ' gu=',0, ' dn=',0, ' nscat=',0
%endif

s_cb_dir1:          db 'serving/build/',0
s_cb_dir2:          db 'build/',0

; Serving CB + Prefill kernels (0..18)
kn_cb_0:            db 'k_cb_embed_lookup.bin',0
kn_cb_1:            db 'k_cb_split_router_preexp.bin',0
kn_cb_2:            db 'k_cb_qkvg_rope_paged_kv.bin',0
kn_cb_3:            db 'k_gqa_mixed_batch_wmma_bf16.bin',0
kn_cb_4:            db 'k_prefill_rs_8gpu.bin',0
kn_cb_5:            db 'k_prefill_ag_8gpu.bin',0
kn_cb_6:            db 'k_prefill_res_gate.bin',0
kn_cb_7:            db 'k_prefill_moe_bucket.bin',0
kn_cb_8:            db 'k_prefill_moe_gather.bin',0
kn_cb_9:            db 'k_prefill_rmsnorm_tiles.bin',0
kn_cb_10:           db 'k_prefill_moe_scatter.bin',0
kn_cb_11:           db 'k_prefill_moe_gu_mxfp4.bin',0
kn_cb_12:           db 'k_prefill_moe_dn_mxfp4.bin',0
kn_cb_13:           db 'k_prefill_moe_gu_bf16.bin',0
kn_cb_14:           db 'k_prefill_moe_dn_bf16.bin',0
kn_cb_15:           db 'k_cb_df_taps_pack.bin',0
kn_cb_16:           db 'k_cb_df_dyn_conv.bin',0
kn_cb_17:           db 'k_cb_df_qkv_rope_ring.bin',0
kn_cb_18:           db 'k_cb_df_gqa_128.bin',0
kn_cb_19:           db 'k_gqa_paged_wmma_bf16.bin',0
kn_cb_20:           db 'k_cb_rs_bf16_8gpu.bin',0
kn_cb_21:           db 'k_cb_ag_bf16_8gpu.bin',0
kn_cb_22:           db 'k_cb_split_rtr_preexp_bf16.bin',0
kn_cb_23:           db 'k_cb_moe_scatter_bf16.bin',0
kn_cb_24:           db 'k_cb_ag_attn_tail_bf16.bin',0
kn_cb_25:           db 'k_cb_ag_postffn_tail_bf16.bin',0
kn_cb_26:           db 'k_cb_ag_preexp_norm_q4.bin',0
kn_cb_27:           db 'k_cb_gemm_bf16_m32_n128_tdm.bin',0
kn_cb_28:           db 'k_cb_reduce_splitk.bin',0
kn_cb_29:           db 'k_cb_moe_bucket_fast.bin',0
kn_cb_30l:          db 'k_cb_lamp_push_rs_bf16.bin',0
kn_cb_31l:          db 'k_cb_lamp_rs_push_ag_bf16.bin',0
kn_cb_32l:          db 'k_cb_lamp_push_ag_bf16.bin',0
kn_cb_33l:          db 'k_cb_lamp_ag_bf16_8gpu.bin',0
kn_cb_34l:          db 'k_cb_lamp_ag_attn_tail_bf16.bin',0
kn_cb_35l:          db 'k_cb_lamp_ag_preexp_norm_q4.bin',0
kn_cb_36l:          db 'k_cb_lamp_ag_postffn_tail_bf16.bin',0
kn_cb_37l:          db 'k_cb_moe_gu_mxfp4_persist.bin',0
kn_cb_38l:          db 'k_cb_moe_dn_mxfp4_persist.bin',0
kn_cb_39l:          db 'k_cb_moe_gather_persist.bin',0
kn_cb_40l:          db 'k_cb_rmsnorm_tiles_persist.bin',0
kn_cb_41l:          db 'k_cb_gemm_bf16_m64_n128_tdm.bin',0
kn_cb_42l:          db 'k_cb_gemm_fp8_m64_n128_tdm.bin',0
kn_cb_43l:          db 'k_cb_lmhead_screen_rescore_argmax.bin',0
kn_cb_44l:          db 'k_cb_lamp_ag_8k_f32.bin',0
kn_cb_45l:          db 'k_cb_df_gqa_128_b8.bin',0
kn_cb_46l:          db 'k_cb_df_gqa_128_wmma.bin',0
kn_cb_47l:          db 'k_cb_df_swiglu_fp8.bin',0
kn_cb_48l:          db 'k_cb_moe_norm_scatter_bf16.bin',0
kn_cb_49l:          db 'k_cb_gqa_mixed_splitkv_bf16.bin',0
kn_cb_50l:          db 'k_cb_gqa_splitkv_merge_bf16.bin',0
kn_cb_51l:          db 'k_cb_gemm_bf16_m64_n64_tdm.bin',0
kn_cb_52l:          db 'k_cb_gemm_fp8_m64_n64_tdm.bin',0
kn_cb_53l:          db 'k_cb_moe_bucket_m32.bin',0
kn_cb_54l:          db 'k_cb_moe_gu_mxfp4_m32_persist.bin',0
kn_cb_55l:          db 'k_cb_moe_dn_mxfp4_m32_persist.bin',0
kn_cb_56l:          db 'k_cb_df_dyn_conv_res_rmsnorm_fp8.bin',0
kn_cb_57l:          db 'k_cb_df_gqa_128_wmma_splitkv.bin',0
kn_cb_58l:          db 'k_cb_df_gqa_splitkv_merge_fp8.bin',0
kn_cb_59l:          db 'k_cb_split_rtr_preexp_push_ag_bf16.bin',0
kn_cb_60l:          db 'k_cb_moe_norm_scatter_push_rs_bf16.bin',0
kn_cb_61l:          db 'k_cb_reduce_splitk_push_ag_bf16.bin',0
kn_cb_62l:          db 'k_cb_split_rtr_router_push_ag_bf16.bin',0
kn_cb_63l:          db 'k_cb_qkvg_rope_paged_kv_fp8.bin',0
kn_cb_64l:          db 'k_cb_gqa_mixed_splitkv_fp8.bin',0
kn_df_top1_fp8:     db 'k_cb_df_top1_fp8.bin',0
kn_df_top1_reduce:  db 'k_cb_df_top1_reduce.bin',0
kn_cb_67l:          db 'k_cb_gemm_bf16_m64_n64_ab.bin',0
kn_cb_fp8_ab:       db 'k_cb_gemm_fp8_m64_n64_ab.bin',0
kn_cb_ab_rs:        db 'k_cb_gemm_bf16_m64_n64_ab_rs.bin',0
kn_cb_70l:          db 'k_cb_lamp_bcast8k_bf16.bin',0
kn_cb_71l:          db 'k_cb_lamp_ar1hop_attn_tail_bf16.bin',0
kn_cb_72l:          db 'k_cb_lamp_ar1hop_8k_f32.bin',0
kn_cb_73l:          db 'k_cb_gemm_bf16_m16_n64_ab.bin',0
kn_cb_74l:          db 'k_cb_gemm_fp8_m16_n64_ab.bin',0
kn_cb_75l:          db 'k_cb_reduce_splitk_bcast8k_bf16.bin',0
kn_cb_76l:          db 'k_cb_gemm_bf16_m16_n64_ab_sk.bin',0
kn_cb_77l:          db 'k_cb_gemm_fp8_m16_n64_ab_sk.bin',0
kn_cb_78l:          db 'k_cb_lamp_ar1hop_attn_tail_4wg_tp4.bin',0
kn_cb_79l:          db 'k_cb_lamp_ag_postffn_tail_4wg_tp4.bin',0
kn_cb_80l:          db 'k_cb_moe_norm_scatter_ar1hop_4k_bf16.bin',0
kn_cb_81l:          db 'k_cb_lamp_ar1hop_8k_f32_fused_tp4.bin',0
kn_cb_82l:          db 'k_cb_split_ag_preexp_norm_q4_tp4.bin',0
kn_cb_83l:          db 'k_cb_router_bucket_fused_tp4.bin',0
s_proc_environ:     db '/proc/self/environ',0
s_env_fp8_kv:       db 'PLASM_CB_FP8_KV=',0
s_env_4wg:          db 'PLASM_CB_4WG=',0
s_env_swadirect:    db 'PLASM_SWADIRECT=',0
s_env_ck78_burst:   db 'PLASM_CK78_BURST=',0
s_env_moe_tk512:    db 'PLASM_MOE_TK512=',0
s_env_d3_post_kg8:  db 'PLASM_D3_POST_KG8=',0
s_env_s4_opt:       db 'PLASM_S4_OPT=',0
s_env_fast_radix:   db 'PLASM_FAST_RADIX=',0
s_env_ck79_min:     db 'PLASM_CK79_MIN=',0
s_env_ck80_min:     db 'PLASM_CK80_MIN=',0
s_env_ck82_min:     db 'PLASM_CK82_MIN=',0
s_env_ck57_df9:     db 'PLASM_CK57_DF9=',0
s_env_ck56_dyn9:    db 'PLASM_CK56_DYN9=',0
s_env_moe_gu_v11:   db 'PLASM_MOE_GU_V11=',0
s_env_moe_dn_v11:   db 'PLASM_MOE_DN_V11=',0
s_env_ck77_gem9:    db 'PLASM_CK77_GEM9=',0
s_env_v14_a1:       db 'PLASM_V14_A1=',0
s_env_v14_a2:       db 'PLASM_V14_A2=',0
s_env_v14_e1_gu:    db 'PLASM_V14_E1_GU=',0
s_env_v14_e1_dn:    db 'PLASM_V14_E1_DN=',0
s_env_v14_d4:       db 'PLASM_V14_D4=',0
s_env_v15_d1:       db 'PLASM_V15_D1=',0
s_env_v15_qkv_wide: db 'PLASM_V15_QKV_WIDE=',0
s_env_v15_sg:       db 'PLASM_V15_SG=',0
s_env_v16_ck80:     db 'PLASM_V16_CK80_COMBO=',0
s_env_v16_atom:     db 'PLASM_V16_ATOM_FULL=',0
s_env_v16_min_kv:   db 'PLASM_V16_ATOM_FULL_MIN_KV=',0
s_env_v16_max_b:    db 'PLASM_V16_ATOM_FULL_MAX_BATCH=',0
s_env_v16_kv_pgs:   db 'PLASM_V16_ATOM_KV_PAGES=',0
s_env_v16_chk_mode: db 'PLASM_V16_CHECK_MODE=',0
s_env_v16_timing:   db 'PLASM_V16_TIMING=',0
s_env_v16_atom_swa: db 'PLASM_V16_ATOM_SWA=',0
s_env_v16_swa_maxb: db 'PLASM_V16_ATOM_SWA_MAX_BATCH=',0
s_env_v17_qkv_fuse: db 'PLASM_V17_QKV_FUSE=',0
s_env_v17_ck79_tap: db 'PLASM_V17_CK79_TAP=',0
s_env_v18_qkv_v2:   db 'PLASM_V18_QKV_V2=',0
s_env_v18_dn_grid:  db 'PLASM_V18_DN_GRID=',0
s_env_v19_ep_ring:  db 'PLASM_V19_EP_RING=',0
s_env_swa_rcf:      db 'PLASM_SWA_RADIX_COMMIT_FIRST=',0
s_env_desc_vram:    db 'PLASM_CB_DESC_VRAM=',0
s_env_p7s_swa:      db 'PLASM_CB_P7S_SWA=',0
s_env_df_top1_raw:  db 'PLASM_CB_DF_TOP1_RAW=',0   ; main 16fce6a
s_env_v21_highm:    db 'PLASM_V21_MAIN_HIGHM=',0
s_env_v21_p7s:      db 'PLASM_V21_P7S_BAL=',0
s_env_v21_p7m:      db 'PLASM_V21_P7M_MERGE=',0
s_env_v21_k64:      db 'PLASM_V21_K64_EXTEND=',0
s_env_v21_thr768:   db 'PLASM_V21_SWA_THRESH768=',0
m_v9_cfg_hdr:       db '[V9_CFG] contig=',0
m_v9_swad:          db ' swadirect=',0
m_v9_ck78:          db ' ck78_burst=',0
m_v9_moe:           db ' moe_tk512=',0
m_v9_d3kg8:         db ' d3_post_kg8=',0
m_v9_s4opt:         db ' s4_opt=',0
m_v9_rx:            db ' fast_radix=',0
m_v9_trc:           db ' step_trace=',0
m_v10_cfg_hdr:      db '[V10_CFG] s4_opt=',0
m_v10_ck79:         db ' ck79_min=',0
m_v10_ck80:         db ' ck80_min=',0
m_v10_ck82:         db ' ck82_min=',0
m_v11_cfg_hdr:      db '[V11_CFG] ck57_df9=',0
m_v11_ck56:         db ' ck56_dyn9=',0
m_v11_gu:           db ' moe_gu_v11=',0
m_v11_dn:           db ' moe_dn_v11=',0
m_v11_gem9:         db ' ck77_gem9=',0
m_v11_dnwgs:        db ' dn_wgs=',0
m_v12_cfg_hdr:      db '[V12_CFG] s4_opt=',0
m_v14_cfg_hdr:      db '[V14_CFG] a1=',0
m_v14_a2:           db ' a2=',0
m_v14_e1gu:         db ' e1_gu=',0
m_v14_e1dn:         db ' e1_dn=',0
m_v14_d4:           db ' d4=',0
m_v15_cfg_hdr:      db '[V15_CFG] d1=',0
m_v15_qkv_wide:     db ' qkv_wide=',0
m_v15_sg:           db ' sg=',0
m_v16_cfg_hdr:      db '[V16_CFG] ck80_combo=',0
m_v16_atom_full:    db ' atom_full=',0
m_v16_min_kv:       db ' min_kv=',0
m_v16_max_b:        db ' max_batch=',0
m_v16_kv_pgs:       db ' kv_pages=',0
m_v16_atom_rdy:     db ' atom_ready=',0
m_v16_chk_mode:     db ' check_mode=',0
m_v16_timing:       db ' timing=',0
m_v16_atom_swa:     db ' atom_swa=',0
m_v16_swa_max_b:    db ' swa_max_batch=',0
m_v16_swa_rdy:      db ' swa_ready=',0
m_v16_st_hdr:       db '[V16_STATS] atom_full_dispatches=',0
m_v16_st_rp:        db ' atom_repacks=',0
m_v16_st_fb:        db ' atom_fallbacks=',0
m_v16_st_so:        db ' atom_sticky_off=',0
m_v16_st_ck80:      db ' ck80_combo_dispatches=',0
m_v16_st_swa_d:     db ' atom_swa_dispatches=',0
m_v16_st_swa_s:     db ' atom_swa_seeds=',0
m_v16_st_swa_fb:    db ' atom_swa_fallbacks=',0
m_v17_cfg_hdr:      db '[V17_CFG] qkv_fuse=',0
m_v17_ck79_tap:     db ' ck79_tap=',0
m_v17_hd_rdy:       db ' head_done_ready=',0
m_v17_st_hdr:       db '[V17_STATS] v17_qkv_fuse_swa_dispatches=',0
m_v17_st_qkv_full:  db ' v17_qkv_fuse_full_dispatches=',0
m_v17_st_ck79_tap:  db ' v17_ck79_tap_dispatches=',0
m_v18_cfg_hdr:      db '[V18_CFG] qkv_v2=',0
m_v18_dn_grid:      db ' dn_grid=',0
m_v18_st_hdr:       db '[V18_STATS] v18_qkv_qwrap_dispatches=',0
m_v18_st_qgate:     db ' v18_qkv_qgate_dispatches=',0
m_v18_st_dn1152:    db ' v18_dn1152_dispatches=',0
m_v19_cfg_hdr:      db '[V19_CFG] ep_ring=',0
m_v19_ring_rdy:     db ' ring_ready=',0
m_v19_ring_layers:  db ' ring_layers=',0
m_v19_st_hdr:       db '[V19_STATS] v19_ring_router_dispatches=',0
m_v19_st_fb:        db ' v19_ring_fallbacks=',0
m_sched_fix_cfg_hdr: db '[SCHED_FIX_CFG] swa_radix_commit_first=',0
m_radix_swa_cfg_hdr: db '[RADIX_SWA_CFG] swa_trim_keep=',0
m_radix_swa_hdr:     db '[RADIX_SWA] trunc_matches=',0
m_radix_swa_lost:    db ' lost_pages=',0
m_v21_cfg_hdr:      db '[V21_CFG] main_highm=',0
m_v21_p7s:          db ' p7s_bal=',0
m_v21_p7m:          db ' p7m_merge=',0
m_v21_k64:          db ' k64_extend=',0
m_v21_thr768:       db ' swa_thresh768=',0
m_v21_desc_vram:    db ' desc_vram=',0
m_v16_tm_hdr:       db '[V16_TIMING] steps=',0
m_v16_tm_plan:      db ' plan_ns=',0
m_v16_tm_copy:      db ' copy_ns=',0
m_v16_tm_fill:      db ' fill_ns=',0
m_v16_tm_chk:       db ' chk_ns=',0
m_v16_tm_mplan:     db ' mean_plan_ns=',0
m_v16_tm_mcopy:     db ' mean_copy_ns=',0
m_v16_tm_mfill:     db ' mean_fill_ns=',0
m_v16_tm_mchk:      db ' mean_chk_ns=',0
m_v16_warn_st:      db '[V16_Q8_VAL_FAIL] nonzero ATOM Q8 status after clean KFD sync (rejecting sample before commit; sticky fallback latched)',10,0
m_v16_warn_cnt:     db '[V16_Q8_VAL_FAIL] nonzero ATOM Q8 counter after clean KFD sync (rejecting sample before commit; sticky fallback latched)',10,0
m_v16_warn_pub:     db '[V16_Q8_VAL_FAIL] missing/stale ATOM Q8 GTT verifier publication after clean KFD sync (rejecting sample before commit; sticky fallback latched)',10,0
m_v16_sync_rp_flt:  db '[V16_KFD_FAULT] ATOM repack KFD sync failed (HOLD; preserving in-flight buffers)',10,0
m_v16_sync_swa_flt: db '[V16_KFD_FAULT] ATOM SWA repack KFD sync failed (HOLD; preserving in-flight buffers)',10,0
m_fp8_kv_on:        db '[cb] Per-(Token,Head) OCP FP8 E4M3 KV + HW FP8 WMMA Split-KV ENABLED (', CB_FULL_PAGES_TEXT, ' full / ', CB_SWA_PAGES_TEXT, ' swa pages)',10
m_fp8_kv_on_end:
; Shared kernels from g_kern_dir (69..77)
kn_cb_30:           db 'k_rmsnorm_muse.bin',0
kn_cb_31:           db 'k_rmsnorm_bf16_fused.bin',0
kn_cb_32:           db 'k_gemm_bf16_wmma_n128_tdm.bin',0
kn_cb_33:           db 'k_moe_router_muse.bin',0
kn_cb_33_remap:     db 'k_moe_router_muse_remap.bin',0
kn_cb_34:           db 'k_quant_mxfp4.bin',0
kn_cb_35:           db 'k_f32_to_bf16.bin',0
kn_cb_36:           db 'k_xgmi_barrier_8gpu.bin',0
kn_cb_37:           db 'k_swiglu_muse.bin',0
kn_cb_38:           db 'k_lmhead_softcap_argmax.bin',0
kn_cb_n128_sa:      db 'k_cb_gemm_bf16_n128_sa_tdm.bin',0

%ifdef CB_S3
kn_cb_s3: db 'k_cb_gqa_prefill64_fp8.bin',0
%endif
%ifdef CB_S4
kn_cb_s4: db 'k_cb_gqa_s4_fp8.bin',0
kn_cb_s4_opt: db 'k_cb_gqa_s4_fp8_opt.bin',0
kn_cb_s4_late: db 'k_cb_gqa_s4_fp8_late.bin',0
kn_cb_s4_b1_uncond: db 'k_cb_gqa_s4_fp8_b1_uncond.bin',0
kn_cb_s4_b1_skip: db 'k_cb_gqa_s4_fp8_b1_skip.bin',0
%endif
%ifdef CB_D3
kn_d3_pre: db 'k_cb_d3_pre.bin',0
kn_d3_qkv: db 'k_cb_d3_qkv.bin',0
kn_d3_o: db 'k_cb_d3_o.bin',0
kn_d3_post: db 'k_cb_d3_post.bin',0
kn_d3_post_kg8: db 'k_cb_d3_post_kg8.bin',0
%endif
%ifdef CB_DECODE_KNOBS
kn_dn_1280: db 'k_cb_moe_dn_mxfp4_persist_1280.bin',0
kn_dn_1536: db 'k_cb_moe_dn_mxfp4_persist_1536.bin',0
kn_dn_2560: db 'k_cb_moe_dn_mxfp4_persist_2560.bin',0
%endif
%ifdef MS_SPX_TP4
kn_swadirect:       db 'k_cb_gqa_mixed_splitkv_fp8_swadirect.bin',0
kn_ck78_burst:      db 'k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst.bin',0
kn_gu_tk512:        db 'k_cb_moe_gu_mxfp4_persist_tk512.bin',0
kn_dn_tk512:        db 'k_cb_moe_dn_mxfp4_persist_tk512.bin',0
kn_swa9_tr:         db 'k_cb_gqa_mixed_splitkv_fp8_swa9_tr.bin',0
kn_swa9_core:       db 'k_cb_gqa_mixed_splitkv_fp8_swa9_core.bin',0
kn_swa9_zero:       db 'k_cb_gqa_mixed_splitkv_fp8_swa9_zero.bin',0
kn_ck78_min:        db 'k_cb_lamp_ar1hop_attn_tail_4wg_tp4_burst_min.bin',0
kn_ck79_min:        db 'k_cb_lamp_ag_postffn_tail_4wg_tp4_min.bin',0
kn_ck80_min:        db 'k_cb_moe_norm_scatter_ar1hop_4k_bf16_min.bin',0
kn_ck82_min:        db 'k_cb_split_ag_preexp_norm_q4_tp4_min.bin',0
kn_df9_keep:        db 'k_cb_df_gqa_128_wmma_splitkv_df9_keep.bin',0
kn_dyn9_lean:       db 'k_cb_df_dyn_conv_res_rmsnorm_fp8_dyn9_lean.bin',0
kn_gu_v11_cut1:     db 'k_cb_moe_gu_v11_cut1_epi.bin',0
kn_gu_v11_cut2:     db 'k_cb_moe_gu_v11_cut2_hoist.bin',0
kn_gu_v11_cut12:    db 'k_cb_moe_gu_v11_cut12_both.bin',0
kn_dn_v11_cut3a:    db 'k_cb_moe_dn_v11_cut3a_wspad.bin',0
kn_dn_v11_cut3b:    db 'k_cb_moe_dn_v11_cut3b_vgpr_sc.bin',0
kn_dn_v11_cut4:     db 'k_cb_moe_dn_v11_cut4_only_1280.bin',0
kn_dn_v11_cut34:    db 'k_cb_moe_dn_v11_cut34_both_1280.bin',0
kn_gem9_pk:         db 'k_cb_gemm_fp8_m16_n64_ab_sk_gem9_pk.bin',0
kn_gem9_fastpk:     db 'k_cb_gemm_fp8_m16_n64_ab_sk_gem9_fastpk.bin',0
kn_gem9_mask:       db 'k_cb_gemm_fp8_m16_n64_ab_sk_gem9_mask.bin',0
kn_gem9_fast:       db 'k_cb_gemm_fp8_m16_n64_ab_sk_gem9_fast.bin',0
kn_gem9_epi_fast:   db 'k_cb_gemm_fp8_m16_n64_ab_sk_epi_fast.bin',0
kn_v14_d3o_push:    db 'k_v14_d3_o_push_n64.bin',0
kn_v14_ck78_recv:   db 'k_v14_ck78_recv_1wg.bin',0
kn_v14_ck79_nossq:  db 'k_v14_ck79_1wg_no_ssq.bin',0
kn_v14_d3p_push:    db 'k_v14_d3_post_push_n64.bin',0
kn_v14_ck79_recv:   db 'k_v14_ck79_recv_1wg.bin',0
kn_v14_e1_gu_dedup: db 'k_v14_e1_gu_dedup_sc.bin',0
kn_v14_e1_gu_tdm3:  db 'k_v14_e1_gu_tdm3.bin',0
kn_v14_e1_gu_dsw:   db 'k_v14_e1_gu_dswait.bin',0
kn_v14_e1_gu_all:   db 'k_v14_e1_gu_all.bin',0
kn_v14_e1_dn_bank:  db 'k_v14_e1_dn_bank.bin',0
kn_v14_e1_dn_vgpr:  db 'k_v14_e1_dn_vgpr_sc.bin',0
kn_v14_e1_dn_tdm3:  db 'k_v14_e1_dn_tdm3_ds.bin',0
kn_v14_e1_dn_all:   db 'k_v14_e1_dn_all.bin',0
kn_v14_e1_dn_allv:  db 'k_v14_e1_dn_all_vgpr.bin',0
kn_v14_d4_gu_bf16:  db 'k_v14_d4_moe_gu_bf16_persist.bin',0
kn_v14_d4_dn_bf16:  db 'k_v14_d4_moe_dn_bf16_persist.bin',0
kn_v15_d1_ck77:     db 'k_v15_d1_ck77_batched.bin',0
kn_v15_d1_rope:     db 'k_v15_d1_df_rope_ring_batched.bin',0
kn_v15_qkv_wide:    db 'k_v15_qkv_wide.bin',0
kn_v15_sg_init:     db 'k_v15_static_gate_init.bin',0
kn_v15_ck78_sg:     db 'k_v15_ck78_4wg_sg.bin',0
kn_v15_ck78_sgpk:   db 'k_v15_ck78_4wg_sg_pk.bin',0
kn_v15_ck79_sg:     db 'k_v15_ck79_4wg_sg.bin',0
kn_v15_ck79_sgpk:   db 'k_v15_ck79_4wg_sg_pk.bin',0
kn_v16_ck80_combo:  db 'k_v16_ck80_combo.bin',0
kn_v16_qkvg_atom:   db 'k_v16_qkvg_rope_paged_kv_fp8_atom.bin',0
kn_v16_repack:      db 'k_v16_plasm16_to_atom256_repack.bin',0
kn_v16_check_gtt:   db 'k_v16_check_16l_gtt.bin',0
kn_v16_swa_repack:  db 'k_v16_plasm16_to_atom256_swa_repack.bin',0
kn_v16_atom_q8_co:  db 'pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_ps.co',0
kn_v16_atom_swa_co: db 'pa_fp8_pertensorFp8_gqa8_blk256_hm_2tg_8w_qlen8_msk1_swa.co',0
kn_v22_atom_swa_1tg_co: db 'pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_swa.co',0
s_env_v22_swa_1tg: db 'PLASM_V22_SWA_1TG_MIN_B=',0
m_v22_st_1tg: db '[V22_STATS] swa_1tg_dispatches=',0
m_v22_st_minb: db ' swa_1tg_min_b=',0
s_env_v22_ck80_maxm: db 'PLASM_V22_CK80_MAXM=',0
m_v22_st_ck80: db '[V22_STATS] ck80_hi_dispatches=',0
m_v22_st_ck80m: db ' ck80_maxm=',0
m_v22_swa_1tg_fail: db '[V22_CFG] SWA 1tg .co load FAILED -> 2tg only (PLASM_V22_SWA_1TG_MIN_B ignored)',10,0
kn_v17_qkvg_fused:  db 'k_v16_d3_qkvg_wide_kvwrite_atom.bin',0
kn_v17_ck79_tap:    db 'k_cb_lamp_ag_postffn_tail_4wg_sg_pk_tap_tp4.bin',0
kn_v18_qkv_qwrap:   db 'k_v18_qkvg_wide_kvwrite_qwrap.bin',0
kn_v18_qkv_qgate:   db 'k_v18_qkvg_wide_kvwrite_qgate.bin',0
kn_v18_e1_dn_1152:  db 'k_v18_e1_dn_tdm3_ds_1152.bin',0
kn_v19_rtr_ring1:   db 'k_cb_router_bucket_ring1_m8_tp4.bin',0
kn_gemm_bf16_big_ab:    db 'k_cb_gemm_bf16_big_ab.bin',0
kn_gemm_bf16_big_ab_rs: db 'k_cb_gemm_bf16_big_ab_rs.bin',0
kn_gqa_decode_shkv_fp8: db 'k_cb_gqa_decode_shkv_fp8.bin',0
kn_gqa_merge_par_bf16:  db 'k_cb_gqa_splitkv_merge_par_bf16.bin',0
kn_gqa_extend_fp8:      db 'k_cb_gqa_extend_fp8.bin',0
%endif

cb_kname_tbl:
    dq kn_cb_0,  kn_cb_1,  kn_cb_2,  kn_cb_3
    dq kn_cb_4,  kn_cb_5,  kn_cb_6,  kn_cb_7
    dq kn_cb_8,  kn_cb_9,  kn_cb_10, kn_cb_11
    dq kn_cb_12, kn_cb_13, kn_cb_14, kn_cb_15
    dq kn_cb_16, kn_cb_17, kn_cb_18, kn_cb_19
    dq kn_cb_20, kn_cb_21, kn_cb_22, kn_cb_23
    dq kn_cb_24, kn_cb_25, kn_cb_26, kn_cb_27
    dq kn_cb_28, kn_cb_29
    dq kn_cb_30l, kn_cb_31l, kn_cb_32l, kn_cb_33l
    dq kn_cb_34l, kn_cb_35l, kn_cb_36l, kn_cb_37l, kn_cb_38l
    dq kn_cb_39l, kn_cb_40l
    dq kn_cb_41l, kn_cb_42l, kn_cb_43l, kn_cb_44l, kn_cb_45l, kn_cb_46l
    dq kn_cb_47l, kn_cb_48l, kn_cb_49l, kn_cb_50l, kn_cb_51l, kn_cb_52l
    dq kn_cb_53l, kn_cb_54l, kn_cb_55l, kn_cb_56l, kn_cb_57l, kn_cb_58l
    dq kn_cb_59l, kn_cb_60l, kn_cb_61l, kn_cb_62l
    dq kn_cb_63l, kn_cb_64l
    dq kn_df_top1_fp8, kn_df_top1_reduce, kn_cb_67l
    dq kn_cb_fp8_ab, kn_cb_ab_rs
    dq kn_cb_70l, kn_cb_71l, kn_cb_72l
    dq kn_cb_73l, kn_cb_74l, kn_cb_75l
    dq kn_cb_76l, kn_cb_77l
    dq kn_cb_78l, kn_cb_79l, kn_cb_80l, kn_cb_81l, kn_cb_82l, kn_cb_83l
    dq kn_cb_30, kn_cb_31
    dq kn_cb_32, kn_cb_33, kn_cb_34, kn_cb_35
    dq kn_cb_36, kn_cb_37, kn_cb_38
    dq kn_cb_n128_sa
%ifdef CB_S3
    dq kn_cb_s3
%endif
%ifdef CB_S4
    dq kn_cb_s4, kn_cb_s4_opt, kn_cb_s4_late, kn_cb_s4_b1_uncond, kn_cb_s4_b1_skip
%endif
%ifdef CB_D3
    dq kn_d3_pre, kn_d3_qkv, kn_d3_o, kn_d3_post, kn_d3_post_kg8
%endif
%ifdef CB_DECODE_KNOBS
    dq kn_dn_1280, kn_dn_1536, kn_dn_2560
%endif
%ifdef MS_SPX_TP4
    dq kn_swadirect, kn_ck78_burst, kn_gu_tk512, kn_dn_tk512
    dq kn_swa9_tr, kn_swa9_core, kn_swa9_zero
    dq kn_ck78_min, kn_ck79_min, kn_ck80_min, kn_ck82_min
    dq kn_df9_keep, kn_dyn9_lean
    dq kn_gu_v11_cut1, kn_gu_v11_cut2, kn_gu_v11_cut12
    dq kn_dn_v11_cut3a, kn_dn_v11_cut3b, kn_dn_v11_cut4, kn_dn_v11_cut34
    dq kn_gem9_pk, kn_gem9_fastpk, kn_gem9_mask, kn_gem9_fast, kn_gem9_epi_fast
    dq kn_v14_d3o_push, kn_v14_ck78_recv
    dq kn_v14_ck79_nossq, kn_v14_d3p_push, kn_v14_ck79_recv
    dq kn_v14_e1_gu_dedup, kn_v14_e1_gu_tdm3, kn_v14_e1_gu_dsw, kn_v14_e1_gu_all
    dq kn_v14_e1_dn_bank, kn_v14_e1_dn_vgpr, kn_v14_e1_dn_tdm3, kn_v14_e1_dn_all, kn_v14_e1_dn_allv
    dq kn_v14_d4_gu_bf16, kn_v14_d4_dn_bf16
    dq kn_v15_d1_ck77, kn_v15_d1_rope, kn_v15_qkv_wide
    dq kn_v15_sg_init, kn_v15_ck78_sg, kn_v15_ck78_sgpk, kn_v15_ck79_sg, kn_v15_ck79_sgpk
    dq kn_v16_ck80_combo, kn_v16_qkvg_atom, kn_v16_repack, kn_v16_check_gtt, kn_v16_swa_repack
    dq kn_v17_qkvg_fused, kn_v17_ck79_tap
    dq kn_v18_qkv_qwrap, kn_v18_qkv_qgate, kn_v18_e1_dn_1152
    dq kn_v19_rtr_ring1
    dq kn_gemm_bf16_big_ab, kn_gemm_bf16_big_ab_rs
    dq kn_gqa_decode_shkv_fp8, kn_gqa_merge_par_bf16, kn_gqa_extend_fp8
%endif
%if ($ - cb_kname_tbl) != (CK_COUNT * 8)
    %error "cb_kname_tbl length mismatch vs CK_COUNT"
%endif

section .bss
alignb 64
%ifdef CB_S3
cb_s3_plan:         resq 1
cb_s3_part:         resd 1
alignb 64
%endif
cb_inited:          resd 1
cb_barrier_step:    resd 1
cb_barrier_flags:   resq 1          ; 4 KiB coherent GTT
cb_shared_meta:     resq 1          ; 512 KiB coherent GTT
cb_argmax_vals:     resq 1          ; 32 KiB coherent GTT (8 * 1024 * 4)
cb_argmax_ids:      resq 1          ; 32 KiB coherent GTT (8 * 1024 * 4)
cb_ep_remap_gpu:    resq 1          ; 16 KiB coherent GTT (62 * 256)

alignb 64
cb_kern_va:         resq (CB_MAX_GPUS * CK_COUNT)
cb_p2p_a:           resq CB_MAX_GPUS ; 32 MiB/GPU P2P slab A
cb_p2p_b:           resq CB_MAX_GPUS ; 32 MiB/GPU P2P slab B
cb_lamp_rs:         resq CB_MAX_GPUS ; 48 MiB/GPU P2P 3-slot Lamport RS inbox
cb_lamp_ag:         resq CB_MAX_GPUS ; 48 MiB/GPU P2P 3-slot Lamport AG inbox
cb_lamp_rs_slot:    resd 1
cb_lamp_ag_slot:    resd 1
cb_kv_base:         resq CB_MAX_GPUS ; Paged KV pool (3968 MiB FP8 / 7936 MiB BF16 for 16384 pages)
cb_kv_scale_base:   resq CB_MAX_GPUS ; 248 MiB/GPU FP8 KV scale pool (62L x 2 x 2 MiB)
cb_fp8_kv_enabled:  resd 1           ; 1 = OCP FP8 E4M3 KV + HW FP8 WMMA Split-KV
cb_ssq_slot:        resd 1           ; 3-slot ring (0..2) for 4-WG L2 Lamport sum_sq exchange
cb_4wg_enabled:     resd 1           ; 1 (default on TP4) = fused 1-hop AR/AG collectives (PLASM_CB_4WG=0 to disable)
%ifdef MS_SPX_TP4
alignb 8
cb_v14_health:      resq 1           ; 4 KiB rank-0 P2P VRAM sticky 64B SCOPE_SYS abort/health block (init 0 once, never reset!)
cb_v14_pure_dec:    resd 1           ; per-fwd: 1 iff TP4 & 1<=M<=8 & n_decode_reqs>0 & n_decode_reqs==n_tiles & <=M
cb_v14_a1_act:      resd 1           ; per-fwd unified A1 decision (producer + receiver)
cb_v14_a2_act:      resd 1           ; per-fwd unified A2 mode 0|1|2 (producer + receiver)
cb_v14_e1_gu_act:   resd 1           ; per-fwd E1 MXFP4 GU mode 0..4
cb_v14_e1_dn_act:   resd 1           ; per-fwd E1 MXFP4 DN mode 0..5
cb_v14_d4_act:      resd 1           ; per-fwd D4 BF16 MoE mode 0|1|2 (routers + gather + GU + DN)
cb_v15_d1_act:      resd 1           ; per-draft-step: 1 iff D1 batched 5L ctx KV active
cb_v15_qkv_wide_act: resd 1          ; per-fwd: 1 iff TP4 pure decode M<=8 & PLASM_V15_QKV_WIDE=1
cb_v15_sg_act:       resd 1          ; per-fwd: 0=off, 1=sg, 2=sg_pk, 3=best(ck78_sg+ck79_sg_pk)
cb_v15_sg_ready:     resd 1          ; 1 once 62L x 2 x 65536B static gate tables precomputed on all 4 GPUs
alignb 8
cb_v15_sg_tbl:       resq CB_MAX_GPUS ; 64KiB-aligned per-GPU VRAM base (62 * 2 * 65536 B = 8,126,464 B/GPU)
; v16 ATOM Q8 + CK80 combo runtime state (0 B VRAM allocated when PLASM_V16_ATOM_FULL=0!)
cb_v16_atom_ready:   resd 1           ; 1 once .co mapped + KV pool & WS allocated on 4 GPUs
cb_v16_atom_full_act: resd 1          ; per-fwd: 1 iff ATOM Q8 active for the 16 full layers
cb_v16_atom_sticky_off: resd 1        ; latched 1 on any nonzero ATOM status word
cb_v16_atom_plan_meta_dw: resd 1      ; meta dwords for active step
cb_v16_atom_any_slot_act: resd 1      ; per-fwd: 1 iff >=1 tile in batch has active ATOM slot
cb_v16_atom_chk_tag:      resd 1      ; monotonic nonzero verifier publication tag
cb_v16_atom_chk_enq:      resd 1      ; 1 iff CK_V16_CHECK_16L_GTT enqueued on current step
alignb 8
cb_v16_atom_q8_desc_va: resq CB_MAX_GPUS ; per-GPU VRAM VA of .rodata KD (base + 0x540)
cb_v16_atom_kv_base:    resq CB_MAX_GPUS ; per-GPU 16L x atom_kv_pages x 128 KiB VRAM
cb_v16_atom_ws:         resq CB_MAX_GPUS ; per-GPU 8.96 MiB KFD_ALLOC_VRAM_PUBLIC working slab
cb_v16_atom_bt_host:    resq 1           ; 1,064,960 B coherent GTT u32[64, 4160]
cb_v16_atom_chk_gtt:    resq 1           ; 256 B coherent GTT verifier slab (4 GPUs x 64 B)
cb_v16_stat_atom_disps:     resq 1       ; per-layer rank-0 ATOM Q8 dispatches (16 per active step)
cb_v16_stat_atom_repacks:   resq 1       ; Radix hit 16->256 GPU repack dispatches
cb_v16_stat_atom_fallbacks: resq 1       ; decode steps with ATOM_FULL=1 that fell back to v15
cb_v16_stat_ck80_disps:     resq 1       ; per-layer rank-0 CK80 combo dispatches (62 per step)
cb_v16_t_steps:             resq 1       ; timing-enabled active Q8 step count
cb_v16_t_plan_ns:           resq 1       ; cumulative ns in atom_v16_plan_step
cb_v16_t_copy_ns:           resq 1       ; cumulative ns in 4-GPU WC copy
cb_v16_t_fill_ns:           resq 1       ; cumulative ns in 16L x 4G atom_v16_fill_ka
cb_v16_t_chk_ns:            resq 1       ; cumulative ns in cb_v16_check_atom_status
cb_v16_ts_tmp:              resq 2       ; struct timespec scratch for CLOCK_MONOTONIC
alignb 64
cb_v16_meta_stage:      resd 16384       ; 64 KiB host staging for atom_v16_plan_step meta
cb_v16_ctx_stage:       resd 8           ; host staging for context_lens[8]
cb_v16_kvidx_stage:     resd (8 * 4160)  ; 133,120 B host staging for packed kv_indices
cb_v16_co_buf:          resb CB_V16_ATOM_CO_MAX_SZ ; 256 KiB ELF64 staging buffer
cb_v16_co_info:         resb 512         ; AtomV16CoInfo scratch
cb_v16_plan_out:        resb 256         ; AtomV16PlanOut scratch
; v16c ATOM SWA 2tg runtime state (0 B VRAM allocated when PLASM_V16_ATOM_SWA=0!)
cb_v16_atom_swa_ready:        resd 1     ; 1 once 2tg .co mapped + 5.75 GiB ring & WS allocated on 4 GPUs
cb_v16_atom_swa_act:          resd 1     ; per-fwd: 1 iff ATOM SWA 2tg active for the 46 SWA layers
cb_v16_atom_swa_any_slot_act: resd 1     ; per-fwd: 1 iff >=1 tile in batch has active SWA slot
cb_v16_atom_swa_sticky_off:   resd 1     ; latched 1 on SWA repack KFD sync fault (decoupled from FULL!)
alignb 8
cb_v16_atom_swa_desc_va:      resq CB_MAX_GPUS ; per-GPU VRAM VA of 2tg .rodata KD (base + 0x580)
cb_v22_swa_1tg_desc_va:       resq CB_MAX_GPUS ; v22: per-GPU VRAM VA of 1tg .rodata KD (0 = not loaded)
cb_v22_swa_1tg_min_b:         resd 1           ; v22: use 1tg when SWA batch >= this (0 = off; aiter: >= 41 on 256 CUs)
cb_v22_stat_swa_1tg_disps:    resq 1           ; v22: rank-0 1tg dispatch count
cb_v22_ck80_maxm:             resd 1           ; v22: CK80 fused AR1hop max M override (0 = v21 rule 64/256; else 65..512)
cb_v22_stat_ck80_hi:          resq 1           ; v22: rank-0 CK80 dispatches with M above the v21 rule
cb_v16_atom_swa_kv_base:      resq CB_MAX_GPUS ; per-GPU 46L x 1024 pages x 128 KiB VRAM (5.75 GiB)
cb_v16_atom_swa_ws:           resq CB_MAX_GPUS ; per-GPU 1.53 MiB KFD_ALLOC_VRAM_PUBLIC working slab
cb_v16_stat_swa_disps:        resq 1     ; per-layer rank-0 ATOM SWA 2tg dispatches (46 per active step)
cb_v16_stat_swa_seeds:        resq 1     ; Radix hit 46L SWA GPU repack dispatches
cb_v16_stat_swa_fallbacks:    resq 1     ; decode steps with ATOM_SWA=1 that fell back to Plasm SWA9/TR
alignb 16
cb_v16_swa_ctx_stage:         resd 64    ; v22: host staging for SWA context_lens[64]
cb_v16_swa_indptr_stage:      resd 64    ; v22: host staging for SWA kv_indptr[64]
cb_v16_swa_plan_out:          resb 0x240 ; v22: AtomV16SwaPlanOut scratch (0x208 B; ctx_lens at +0x108)
; v17 Pair #3 (D3 QKVG wide + KV writer) & Pair #1 (CK79 SG_PK + tap) state
cb_v17_head_done_ready:       resd 1     ; 1 once 4 KiB per-rank head_done buffer alloc & zeroed on 4 GPUs
cb_v17_qkv_fuse_act:          resd 1     ; per-fwd: 0=off, 1=SWA 46L only, 2=ALL 62L
cb_v17_ck79_tap_act:          resd 1     ; per-fwd: 1 iff CK79 SG_PK + tap fusion active on tap layers
cb_v17_ck79_tap_used:         resd 1     ; per-layer: 1 iff D3 fused CK79+tap ran (Stage D4 skips taps_pack)
alignb 8
cb_v17_head_done:             resq CB_MAX_GPUS ; per-GPU 4 KiB zeroed VRAM counter buffer (0 B when QKV_FUSE=0!)
cb_v17_stat_qkv_swa_disps:    resq 1     ; rank-0 SWA fused QKV+KVwrite dispatches
cb_v17_stat_qkv_full_disps:   resq 1     ; rank-0 Full fused QKV+KVwrite dispatches
cb_v17_stat_ck79_tap_disps:   resq 1     ; rank-0 fused CK79+tap dispatches
; v18 QKV v2 (qwrap/qgate) & E1 DN3 grid=1152 state (clean space for PLASM_V18_EP_RING below)
cb_v18_qkv_v2_act:            resd 1     ; per-fwd: 0=v17 q1, 1=qwrap, 2=qgate (only when qkv_fuse_act!=0)
cb_v18_dn_grid_act:           resd 1     ; per-fwd: 0=default 1024, 1152=dn3_1152 (only when e1_dn_act==3)
alignb 8
cb_v18_stat_qkv_qwrap_disps:  resq 1     ; rank-0 v18 qwrap fused QKV+KVwrite dispatches
cb_v18_stat_qkv_qgate_disps:  resq 1     ; rank-0 v18 qgate fused QKV+KVwrite dispatches
cb_v18_stat_dn1152_disps:     resq 1     ; rank-0 v18 E1 DN3 1152-WG dispatches
; v19 EP Ring-1 Stealing state (PLASM_V19_EP_RING=0|1|2; 2 = same-layout 128-expert control w/ baseline CK83)
cb_v19_ep_ring_ready:           resd 1   ; 1 iff loader loaded 128-expert ring replicas across all 60 L1..60 layers
cb_v19_ep_ring_layers:          resd 1   ; count of complete ring-replicated interior layers (0..60)
cb_v19_ep_ring_act:             resd 1   ; per-fwd: 1 iff TP4 & pure_dec & 1<=M<=8 & 4wg & contig & mode==1 & ready==1
cb_v19_ep_ring_pad:             resd 1
alignb 8
cb_v19_ep_ring_layer_mask:      resq 1   ; 62-bit mask of complete ring layers (bits 1..60)
cb_v19_stat_ring_router_disps:  resq 1   ; rank-0 k_cb_router_bucket_ring1_m8_tp4 dispatches
cb_v19_stat_ring_fallbacks:     resq 1   ; rank-0 fallback count on L1..60 when ep_ring==1
%endif
cb_df_kv_base:      resq CB_MAX_GPUS ; 640 MiB/GPU DFlash2 rings (5L x 2 x 64 MiB)
cb_cur_bt_full:     resq 1           ; zero-copy GPU-coherent bt_full pointer (MS_SPX_TP4)
cb_cur_bt_swa:      resq 1           ; zero-copy GPU-coherent bt_swa pointer (MS_SPX_TP4)
cb_all_same_req:    resd 1           ; 1 if all AttnTileDesc in current step belong to one request (K64 extend)
cb_gqa_kid:         resd 1           ; chosen FP8 GQA kernel ID for current layer/GPU
cb_qkvg_sk:         resd 1           ; split_k returned by A2 qkvg (fused into legacy A3 qkvg_rope_fp8)
cb_rtr_sk:          resd 1           ; split_k returned by B4 rtr_preexp (fused into B5 split_rtr_router_ag)
cb_df_desc_vram_act: resd 1          ; 1 iff PLASM_CB_DESC_VRAM=1 (and META_VRAM=0) active in current DFlash2 step
alignb 8
cb_desc_vram:       resq CB_MAX_GPUS ; 1 MiB/GPU KFD_ALLOC_VRAM_PUBLIC descriptor + block-table slab (opt-in)
cb_cur_desc_ptr:    resq CB_MAX_GPUS ; active per-GPU descriptor base (VRAM or GTT fallback)
cb_cur_bt_full_gpu: resq CB_MAX_GPUS ; active per-GPU bt_full base (VRAM or GTT fallback)
cb_cur_bt_swa_gpu:  resq CB_MAX_GPUS ; active per-GPU bt_swa base (VRAM or GTT fallback)
%ifdef CB_S4
cb_s4_plan:         resd 1
cb_s4_active:       resd 1
%endif
cb_max_seq_pos:     resd 1           ; max seq_pos across active attn_tiles (MS_SPX_TP4)
%ifdef CB_S7
extern cb_s7_mode
; The TP4 full block table lives outside the metadata arena. Its old slice
; has room for a private prefill list without changing the SWA descriptors.
%define CB_SM_S7_TILES 0x28000
%if CB_SM_S7_TILES + CB_MAX_ATTN_TILES * 16 > CB_SM_BT_SWA
    %error "S7 descriptor list overlaps SWA metadata"
%endif
cb_s7_pass:         resd 1           ; 0 ordinary, 1 decode, 2 prefill
cb_s7_dec_end:      resd 1
cb_s7_pf_end:       resd 1
cb_s7_dec:          resd 2           ; (M, n_tiles) pairs mirror [rsp + 8..15]
cb_s7_pf:           resd 2
cb_s7_whole:        resd 2
%endif
cb_ws:              resb (CB_MAX_GPUS * CbGpuWs_size)

alignb 64
cb_path_buf:        resb 512
cb_stat_buf:        resb STAT_BUF_SIZE
cb_env_buf:         resb 65536
cb_trace_ts:        resq 2
%ifdef CB_PROFILE
cb_prof_t0:         resq 1
cb_prof_ts:         resq 2
cb_prof_seen:       resd 1          ; bitmask: bit0=32, bit1=128, bit2=256, bit3=512
cb_prof_active:     resd 1
cb_prof_M:          resd 1
cb_prof_us:         resq 20
cb_prof_step_t0:    resq 1
cb_prof_lm_t0:      resq 1
cb_prof_fwd_seen:   resd 1
cb_prof_df_seen:    resd 1
cb_prof_sub_t0:     resq 1
cb_prof_sub_us:     resq 8
cb_prof_df_t1:      resq 1
cb_prof_df_t2:      resq 1
%endif

section .text
global muse_cb_init
global muse_cb_forward_816b
global muse_cb_dflash2_step
global cb_set_trace_buf
global cb_vram_contig_cfg
global cb_swadirect_en
global cb_ck78_burst_en
global cb_moe_tk512_mode
global cb_d3_post_kg8_en
global cb_s4_opt_en
global cb_fast_radix_cfg
global cb_ck79_min_en
global cb_ck80_min_en
global cb_ck82_min_en
global cb_ck57_df9_en
global cb_ck56_dyn9_en
global cb_moe_gu_v11_mode
global cb_moe_dn_v11_mode
global cb_ck77_gem9_mode
global cb_v14_a1_mode
global cb_v14_a2_mode
global cb_v14_e1_gu_mode
global cb_v14_e1_dn_mode
global cb_v14_d4_mode
global cb_v15_d1_mode
global cb_v15_qkv_wide_mode
global cb_v15_sg_mode
global cb_v16_ck80_combo_en
global cb_v16_atom_full_en
global cb_v16_atom_min_kv
global cb_v16_atom_max_batch
global cb_v16_atom_kv_pages
global cb_v16_check_mode
global cb_v16_timing_en
global cb_v16_atom_swa_en
global cb_v16_atom_swa_max_batch
global cb_v17_qkv_fuse_mode
global cb_v17_ck79_tap_en
global cb_v18_qkv_v2_mode
global cb_v18_dn_grid_mode
global cb_v19_ep_ring_mode
global cb_swa_radix_commit_first_cfg
global cb_desc_vram_on
global cb_p7s_swa_on
global cb_v21_main_highm_en
global cb_v21_p7s_bal_en
global cb_v21_p7m_merge_en
global cb_v21_k64_extend_en
global cb_v21_swa_thresh768_en
global cb_all_same_req
global cb_gqa_kid
global cb_qkvg_sk
global cb_rtr_sk
global cb_df_desc_vram_act
global cb_desc_vram
global cb_cur_desc_ptr
global cb_cur_bt_full_gpu
global cb_cur_bt_swa_gpu
global cb_disp_gemm_bf16_opt
%ifdef MS_SPX_TP4
global cb_desc_vram_upload_fwd
%endif
global muse_cb_print_v16_stats
global muse_cb_print_v17_stats
global muse_cb_print_v18_stats
global muse_cb_print_v19_stats
global muse_cb_set_ep_ring_state
global cb_4wg_enabled
global cb_lamp_rs_slot
global cb_lamp_ag_slot
global cb_ssq_slot
global cb_inited
global cb_kname_tbl
global cb_parse_fp8_kv_env
global cb_print_v9_cfg
global cb_pick_moe_dn_wgs_lds
global cb_v11_dn_wgs
global cb_v11_dn_lds
global cb_v11_dn_gridx
%ifdef MS_SPX_TP4
global cb_v14_health
global cb_v14_pure_dec
global cb_v14_a1_act
global cb_v14_a2_act
global cb_v14_e1_gu_act
global cb_v14_e1_dn_act
global cb_v14_d4_act
global cb_v15_d1_act
global cb_v15_qkv_wide_act
global cb_v15_sg_act
global cb_v15_sg_ready
global cb_v15_sg_tbl
global cb_pick_ck57_kid
global cb_pick_ck56_kid
global cb_pick_ck77_kid
global cb_pick_moe_gu_kid
global cb_pick_moe_dn_kid
global cb_pick_v14_e1_gu_kid
global cb_pick_v14_e1_dn_kid
global cb_pick_v14_e1_dn_wgs_lds
global cb_v16_atom_ready
global cb_v16_atom_full_act
global cb_v16_atom_any_slot_act
global cb_v16_atom_sticky_off
global cb_v16_atom_q8_desc_va
global cb_v16_atom_kv_base
global cb_v16_atom_ws
global cb_v16_atom_bt_host
global cb_v16_atom_chk_gtt
global cb_v16_atom_chk_tag
global cb_v16_atom_chk_enq
global cb_v16_stat_atom_disps
global cb_v16_stat_atom_repacks
global cb_v16_stat_atom_fallbacks
global cb_v16_stat_ck80_disps
global cb_v16_t_steps
global cb_v16_t_plan_ns
global cb_v16_t_copy_ns
global cb_v16_t_fill_ns
global cb_v16_t_chk_ns
global cb_v16_plan_atom_step
global cb_v16_enqueue_gtt_check
global cb_v16_check_atom_status
global muse_cb_atom_reap_slots
global muse_cb_atom_sync_and_repack
global muse_cb_atom_release_slot
global muse_cb_atom_reset_pool
global cb_v16_atom_swa_ready
global cb_v16_atom_swa_act
global cb_v16_atom_swa_any_slot_act
global cb_v16_atom_swa_sticky_off
global cb_v16_atom_swa_desc_va
global cb_v16_atom_swa_kv_base
global cb_v16_atom_swa_ws
global cb_v16_stat_swa_disps
global cb_v16_stat_swa_seeds
global cb_v16_stat_swa_fallbacks
global cb_v16_plan_swa_step
global muse_cb_atom_swa_sync_and_repack
global cb_v17_head_done_ready
global cb_v17_qkv_fuse_act
global cb_v17_ck79_tap_act
global cb_v17_ck79_tap_used
global cb_v17_head_done
global cb_v17_stat_qkv_swa_disps
global cb_v17_stat_qkv_full_disps
global cb_v17_stat_ck79_tap_disps
global cb_v18_qkv_v2_act
global cb_v18_dn_grid_act
global cb_v18_stat_qkv_qwrap_disps
global cb_v18_stat_qkv_qgate_disps
global cb_v18_stat_dn1152_disps
global cb_v19_ep_ring_ready
global cb_v19_ep_ring_layers
global cb_v19_ep_ring_layer_mask
global cb_v19_ep_ring_act
global cb_v19_stat_ring_router_disps
global cb_v19_stat_ring_fallbacks
%endif

%include "cb_kv_layout.inc"

; ============================================================================
; Internal Helpers
; ============================================================================

; cb_get_ws(edi = g) -> rax = CbGpuWs*
cb_get_ws:
    mov     eax, edi
    imul    rax, rax, CbGpuWs_size
    lea     rdx, [cb_ws]
    add     rax, rdx
    ret

%ifdef MS_SPX_TP4
DEFINE_CB_DESC_VRAM_UPLOAD_FWD
%endif

%ifdef CB_META_VRAM
%ifndef MS_SPX_TP4
    %error "CB_META_VRAM requires MS_SPX_TP4"
%endif
; TP4-only per-GPU VRAM mirror of step metadata and block tables.
; Reserve 0x28000..0x2A400 for future S7 descriptors; place EP remap at 0x2C000.
%define META_S7_RESV 0x28000
%define META_EP      0x2C000
%define META_FULL    0x30000
%define META_PLANE   (4 * CB_MAX_REQS * CB_MAX_PAGES_REQ)
%define META_SWA     (META_FULL + META_PLANE)
%define META_BYTES   (META_SWA + META_PLANE)
%if CB_SM_LM_ROWS + 4 * CB_MAX_M > META_S7_RESV || META_S7_RESV + 16 * CB_MAX_ATTN_TILES > META_EP || META_EP + MS_N_LAYER * 256 > META_FULL
    %error "metadata layout overlap"
%endif
%ifdef CB_S3
%if CB_SM_LM_ROWS + 4 * CB_MAX_M > CB_SM_S3_EDGE || CB_SM_S3_EDGE + 16 * CB_MAX_ATTN_TILES > CB_SM_S3_BODY || CB_SM_S3_BODY + 128 * (CB_MAX_M / 64) > META_S7_RESV
    %error "metadata S3 layout overlap"
%endif
%endif
%ifdef CB_S7
%if CB_SM_S7_TILES != META_S7_RESV
    %error "metadata S7 offset mismatch"
%endif
%endif
section .bss
alignb 64
cb_meta_mem:       resq 4
cb_meta_sm:        resq 4
cb_meta_full:      resq 4
cb_meta_swa:       resq 4
cb_meta_ep:        resq 4
cb_meta_lo:        resd CB_MAX_REQS
cb_meta_hi:        resd CB_MAX_REQS
cb_meta_valid:     resq 1
cb_meta_stride:    resd 1
cb_meta_nomem:     resd 1
cb_meta_ep_synced: resq 1
cb_df_meta_full_act: resd 1
alignb 64
cb_meta_shadow:    resb 2 * META_PLANE
alignb 64
cb_df_tok_ids_buf: resd CB_MAX_REQS * 8
alignb 64
cb_df_lm_rows_buf: resd CB_MAX_REQS * 7
section .data
align 4
global cb_meta_vram
cb_meta_vram: dd 0
global cb_df_meta_vram
cb_df_meta_vram: dd 0
global cb_df_meta_full
cb_df_meta_full: dd 0
df_meta_key: db 'PLASM_DF_META_VRAM='
df_meta_len equ $-df_meta_key
meta_key: db 'PLASM_META_VRAM='
meta_len equ $-meta_key
df_meta_full_key: db 'PLASM_DF_META_FULL='
df_meta_full_len equ $-df_meta_full_key
section .text
global cb_meta_env
cb_meta_env:
    mov r8, rdi
    xor r9d, r9d
.next:
    mov rdi, [r8]
    add r8, 8
    test rdi, rdi
    jz .ok
    lea rsi, [meta_key]
    mov ecx, meta_len
    repe cmpsb
    jne .df_check
    bts r9d, 0
    jc .bad
    lea r10, [cb_meta_vram]
    jmp .parse
.df_check:
    mov rdi, [r8-8]
    lea rsi, [df_meta_key]
    mov ecx, df_meta_len
    repe cmpsb
    jne .df_full_check
    bts r9d, 1
    jc .bad
    lea r10, [cb_df_meta_vram]
    jmp .parse
.df_full_check:
    mov rdi, [r8-8]
    lea rsi, [df_meta_full_key]
    mov ecx, df_meta_full_len
    repe cmpsb
    jne .next
    bts r9d, 2
    jc .bad
    lea r10, [cb_df_meta_full]
.parse:
    movzx eax, byte [rdi]
    sub eax, '0'
    cmp eax, 1
    ja .bad
    cmp byte [rdi+1], 0
    jne .bad
    mov [r10], eax
    jmp .next
.ok:
    ret
.bad:
    mov edi, 64
    mov eax, 60
    syscall

; eax = slot, edx = first position, r8d = last inclusive position.
; Merge every query span per slot. Keep SWA conservative for the first query.
%macro META_BOUNDS 0
    shr r8d, 4
    cmp r8d, [r12+CbFwdArgs.max_pages_req]
    jae .bad
    inc r8d
    cmp r8d, [cb_meta_hi+rax*4]
    cmovb r8d, [cb_meta_hi+rax*4]
    mov [cb_meta_hi+rax*4], r8d
    shr edx, 4
    xor r9d, r9d
    sub edx, 128
    cmovb edx, r9d
    cmp edx, [cb_meta_lo+rax*4]
    cmova edx, [cb_meta_lo+rax*4]
    mov [cb_meta_lo+rax*4], edx
%endmacro

; rdi = CbFwdArgs. No packets may consume the previous snapshot at this point.
; Return 0 if ready or a negative error before the first enqueue.
global cb_meta_publish
cb_meta_publish:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 8
    mov r12, rdi
    mov r13, [cb_shared_meta]
    cmp dword [g_n_gpus], 4
    jne .bad
    cmp dword [cb_meta_vram], 0
    jne .mirror
    xor ebx, ebx
.gtt:
    mov [cb_meta_sm + rbx*8], r13
    mov rax, [r12+CbFwdArgs.bt_full]
    mov [cb_meta_full + rbx*8], rax
    mov rax, [r12+CbFwdArgs.bt_swa]
    mov [cb_meta_swa + rbx*8], rax
    mov rax, [cb_ep_remap_gpu]
    mov [cb_meta_ep + rbx*8], rax
    inc ebx
    cmp ebx, 4
    jb .gtt
    jmp .ok
.mirror:
    cmp dword [cb_meta_vram], 1
    jne .bad
    cmp dword [cb_meta_nomem], 0
    jne .nomem
    mov ecx, [r12+CbFwdArgs.max_reqs]
    dec ecx
    cmp ecx, CB_MAX_REQS
    jae .bad
    mov ecx, [r12+CbFwdArgs.max_pages_req]
    dec ecx
    cmp ecx, CB_MAX_PAGES_REQ
    jae .bad
    cmp qword [r12+CbFwdArgs.bt_full], 0
    je .bad
    cmp qword [r12+CbFwdArgs.bt_swa], 0
    je .bad
    mov ecx, [r12+CbFwdArgs.M]
    dec ecx
    cmp ecx, CB_MAX_M
    jae .bad
    mov ecx, [r12+CbFwdArgs.n_tiles]
    dec ecx
    cmp ecx, CB_MAX_ATTN_TILES
    jae .bad
    cmp qword [r12+CbFwdArgs.lm_row_idx], 0
    je .lm_ok
    mov ecx, [r12+CbFwdArgs.n_lm]
    cmp ecx, CB_MAX_M
    ja .bad
.lm_ok:
    lea rdi, [cb_meta_lo]
    mov eax, -1
    mov ecx, CB_MAX_REQS
    rep stosd
    lea rdi, [cb_meta_hi]
    xor eax, eax
    mov ecx, CB_MAX_REQS
    rep stosd
    xor r14d, r14d
    lea rsi, [r13+CB_SM_TOK_META]
    mov ecx, [r12+CbFwdArgs.M]
.tokens:
    mov eax, [rsi+4]
    cmp eax, [r12+CbFwdArgs.max_reqs]
    jae .bad
    bts r14, rax
    mov edx, [rsi]
    mov r8d, edx
    META_BOUNDS
    add rsi, 8
    dec ecx
    jnz .tokens
    lea rsi, [r13+CB_SM_ATTN_TILES]
    mov ecx, [r12+CbFwdArgs.n_tiles]
.tiles:
    mov eax, [rsi+8]
    cmp eax, [r12+CbFwdArgs.max_reqs]
    jae .bad
    bts r14, rax
    mov edx, [rsi+4]
    mov r8d, [rsi+12]
    dec r8d
    cmp r8d, 7
    ja .bad
    add r8d, edx
    jc .bad
    META_BOUNDS
    add rsi, 16
    dec ecx
    jnz .tiles

    xor ebx, ebx
.rank:
    mov rbp, [cb_meta_mem+rbx*8]
    test rbp, rbp
    jnz .allocated
    mov edi, ebx
    mov esi, META_BYTES
    mov edx, KFD_ALLOC_VRAM_PUBLIC
    call kfd_mgpu_alloc_vram
    test rax, rax
    jz .nomem
    mov rbp, rax
    mov [cb_meta_mem+rbx*8], rbp
.allocated:
    mov [cb_meta_sm+rbx*8], rbp
    lea rax, [rbp+META_FULL]
    mov [cb_meta_full+rbx*8], rax
    lea rax, [rbp+META_SWA]
    mov [cb_meta_swa+rbx*8], rax
    mov rsi, [cb_ep_remap_gpu]
    xor eax, eax
    test rsi, rsi
    jz .no_map
    lea rax, [rbp+META_EP]
    cmp rsi, [cb_meta_ep_synced]
    je .no_map
    mov rdi, rax
    mov ecx, MS_N_LAYER * 256 / 8
    rep movsq
.no_map:
    mov [cb_meta_ep+rbx*8], rax

    lea rdi, [rbp+CB_SM_TOK_IDS]
    lea rsi, [r13+CB_SM_TOK_IDS]
    mov ecx, [r12+CbFwdArgs.M]
    rep movsd
    lea rdi, [rbp+CB_SM_TOK_META]
    lea rsi, [r13+CB_SM_TOK_META]
    mov ecx, [r12+CbFwdArgs.M]
    rep movsq
    lea rdi, [rbp+CB_SM_ATTN_TILES]
    lea rsi, [r13+CB_SM_ATTN_TILES]
    mov ecx, [r12+CbFwdArgs.n_tiles]
    shl ecx, 1
    rep movsq
    cmp qword [r12+CbFwdArgs.lm_row_idx], 0
    je .no_lm
    mov ecx, [r12+CbFwdArgs.n_lm]
    test ecx, ecx
    jz .no_lm
    lea rdi, [rbp+CB_SM_LM_ROWS]
    lea rsi, [r13+CB_SM_LM_ROWS]
    rep movsd
.no_lm:
%ifdef CB_S3
    mov ecx, [cb_s3_plan+4]
    test ecx, ecx
    jz .no_s3
    lea rdi, [rbp+CB_SM_S3_BODY]
    lea rsi, [r13+CB_SM_S3_BODY]
    shl ecx, 4
    rep movsq
    mov ecx, [cb_s3_plan]
    test ecx, ecx
    jz .no_s3
    lea rdi, [rbp+CB_SM_S3_EDGE]
    lea rsi, [r13+CB_SM_S3_EDGE]
    shl ecx, 1
    rep movsq
.no_s3:
%endif
%ifdef CB_S7
    cmp dword [cb_s7_dec], 0
    je .no_s7
    mov ecx, [cb_s7_pf+4]
    test ecx, ecx
    jz .no_s7
    lea rdi, [rbp+CB_SM_S7_TILES]
    lea rsi, [r13+CB_SM_S7_TILES]
    shl ecx, 1
    rep movsq
.no_s7:
%endif
    inc ebx
    cmp ebx, 4
    jb .rank
    mov rax, [cb_ep_remap_gpu]
    mov [cb_meta_ep_synced], rax
    mov r15d, [r12+CbFwdArgs.max_pages_req]
    cmp r15d, [cb_meta_stride]
    je .slot
    mov [cb_meta_stride], r15d
    mov qword [cb_meta_valid], 0
.slot:
    bsf rbx, r14
    btr r14, rbx
    mov ebp, r15d
    imul ebp, ebx
    shl ebp, 2
    mov rsi, [r12+CbFwdArgs.bt_full]
    lea rdx, [cb_meta_full]
    lea rdi, [cb_meta_shadow]
    xor ecx, ecx
    call .row
    mov rsi, [r12+CbFwdArgs.bt_swa]
    lea rdx, [cb_meta_swa]
    lea rdi, [cb_meta_shadow+META_PLANE]
    mov ecx, [cb_meta_lo+rbx*4]
    call .row
    bts [cb_meta_valid], rbx
    test r14, r14
    jnz .slot
.ok:
    xor eax, eax
    jmp .ret
.nomem:
    mov dword [cb_meta_nomem], 1
    mov eax, -12
    jmp .ret
.bad:
    mov eax, -22
.ret:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

.row:
    add rsi, rbp
    add rdi, rbp
    bt [cb_meta_valid], rbx
    jc .warm
    mov r8, rsi
    mov ecx, r15d
    rep movsd
    xor r9d, r9d
.first:
    mov rdi, [rdx+r9*8]
    add rdi, rbp
    mov rsi, r8
    mov ecx, r15d
    rep movsd
    inc r9d
    cmp r9d, 4
    jb .first
    ret
.warm:
    mov r8, [rdx]
    mov r9, [rdx+8]
    mov r10, [rdx+16]
    mov r11, [rdx+24]
    add r8, rbp
    add r9, rbp
    add r10, rbp
    add r11, rbp
    mov edx, [cb_meta_hi+rbx*4]
    cmp dword [cb_fp8_kv_enabled], 1
    je .block
    mov edx, r15d
    xor ecx, ecx
.block:
    mov eax, edx
    sub eax, ecx
    cmp eax, 4
    jb .tail
    movdqu xmm0, [rsi+rcx*4]
    movdqu xmm1, [rdi+rcx*4]
    pcmpeqd xmm0, xmm1
    pmovmskb eax, xmm0
    cmp eax, 65535
    jne .word
    add ecx, 4
    jmp .block
.tail:
    test eax, eax
    jz .done
.word:
    mov eax, [rsi+rcx*4]
    cmp eax, [rdi+rcx*4]
    je .next
    mov [rdi+rcx*4], eax
    mov [r8+rcx*4], eax
    mov [r9+rcx*4], eax
    mov [r10+rcx*4], eax
    mov [r11+rcx*4], eax
.next:
    inc ecx
    jmp .block
.done:
    ret
%endif

; cb_get_kern(edi = g, esi = kid) -> rax = kern_va
%ifdef CB_S3
; rdi = source descriptors, rsi = CK64 list, rdx = S3 list,
; ecx = number of descriptors, r8d = M, r9 = number of decode requests.
; Return group count in high dword, CK64 tile count in low. Zero uses stock.
; Lists are invisible to dispatch until the complete partition is valid.
cb_partition_s3:
    xor     eax, eax
    cmp     r8d, 256
    jb      .out
    cmp     r8d, 4096
    ja      .out
    cmp     ecx, 576
    ja      .out
    mov     ecx, ecx
    cmp     r9, rcx
    ja      .out
    push    r12
    push    r13
    push    r14
    push    r15
    xor     r10d, r10d             ; tiles consumed
    xor     r11d, r11d             ; rows consumed
    xor     r12d, r12d             ; number of CK64 tiles
    xor     r13d, r13d             ; number of S3 groups
.next:
    cmp     r10d, ecx
    jae     .finish
    cmp     [rdi], r11d
    jne     .fallback
    cmp     r10d, r9d
    jb      .one
    lea     eax, [r10 + 8]
    cmp     eax, ecx
    ja      .one
    mov     r14d, [rdi + 4]        ; first sequence position
    cmp     r14d, 16384
    jb      .one
    test    r14d, 63
    jnz     .one
    cmp     r14d, (1064960 - 64)
    ja      .fallback
    mov     r15d, [rdi + 8]
    cmp     r15d, 64
    jae     .fallback
    xor     eax, eax
.verify:
    cmp     dword [rdi + rax + 12], 8
    jne     .one
    cmp     [rdi + rax + 8], r15d
    jne     .one
    push    rdx
    mov     edx, eax
    shr     edx, 1                 ; descriptor byte offset / 2 = token delta
    add     edx, r11d
    cmp     [rdi + rax], edx
    jne     .bad_offset
    sub     edx, r11d
    add     edx, r14d
    cmp     [rdi + rax + 4], edx
    pop     rdx
    jne     .one
    add     eax, 16
    cmp     eax, 128
    jb      .verify
    ; Copy all eight original descriptors, without renumbering token offsets.
    %assign _i 0
    %rep 8
        movdqu xmm0, [rdi + _i*16]
        movdqu [rdx + _i*16], xmm0
        %assign _i _i+1
    %endrep
    add     rdi, 128
    add     rdx, 128
    add     r10d, 8
    add     r11d, 64
    inc     r13d
    jmp     .next
.one:
    mov     eax, [rdi + 12]
    test    eax, eax
    jz      .fallback
    cmp     eax, 8
    ja      .fallback
    movdqu  xmm0, [rdi]
    movdqu  [rsi], xmm0
    add     rdi, 16
    add     rsi, 16
    inc     r10d
    add     r11d, eax
    inc     r12d
    jmp     .next
.finish:
    cmp     r11d, r8d
    jne     .fallback
    cmp     r13d, 4
    jb      .fallback
    mov     eax, r13d
    shl     rax, 32
    or      rax, r12
    jmp     .restore
.bad_offset:
    pop     rdx
.fallback:
    xor     eax, eax
.restore:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
.out:
    ret
%endif

%ifdef CB_S4
; Validate the complete row range once per forward before choosing a kernel.
; rdi original descriptors, edx count, ecx range rows, r8 request count.
cb_plan_s4:
    mov     dword [cb_s4_plan], 0
    cmp     dword [cb_s4_mode], 0
    je      .done
    cmp     dword [g_n_gpus], 4
    jne     .done
    cmp     dword [cb_fp8_kv_enabled], 1
    jne     .done
    cmp     r8, rdx
    jne     .done
    lea     eax, [rdx - 1]
    cmp     eax, CB_MAX_REQS - 1
    ja      .done
    test    rdi, rdi
    jz      .done
    xor     r9d, r9d
    xor     r10d, r10d
.tile:
    cmp     [rdi], r9d
    jne     .done
    cmp     dword [rdi + 12], 8
    jne     .done
    cmp     dword [rdi + 8], CB_MAX_REQS
    jae     .done
    cmp     dword [rdi + 4], CB_MAX_PAGES_REQ * 16 - 8
    ja      .done
    add     r9d, 8
    mov     eax, [rdi + 4]
    cmp     eax, r10d
    cmova   r10d, eax
    add     rdi, 16
    dec     edx
    jnz     .tile
    cmp     r9d, ecx
    jne     .done
    cmp     r10d, 8192
    jb      .done
    mov     dword [cb_s4_plan], 1
.done:
    ret

; r13d is the final split count after the split policy.
; Return the ID in esi. Mode 2 keeps CK64 with exactly the same splits.
; Neither S4 nor this control changes the one-split direct BF16 path.
cb_select_s4:
%ifdef MS_SPX_TP4
    call    cb_pick_swa_kid
%else
    mov     esi, CK_GQA_MIXED_SPLITKV_FP8
%endif
    cmp     dword [cb_s4_plan], 1
    jne     .done
    lea     eax, [r13 - 2]
    cmp     eax, 62
    ja      .done
    lea     eax, [r13 - 1]
    test    eax, r13d
    jnz     .done
    cmp     dword [cb_s4_mode], 1
    jne     .done
    mov     dword [cb_s4_active], 1
    mov     esi, CK_S4
    mov     eax, [cb_s4_opt_en]
    cmp     eax, 1
    jb      .done
    je      .s4_v9
    cmp     eax, 2
    je      .s4_v10
    cmp     eax, 3
    je      .s4_b1_uncond
    cmp     eax, 4
    je      .s4_b1_skip
    ret
.s4_v9:
    mov     esi, CK_S4_OPT
    ret
.s4_v10:
    mov     esi, CK_S4_LATE
    ret
.s4_b1_uncond:
    mov     esi, CK_S4_B1_UNCOND
    ret
.s4_b1_skip:
    mov     esi, CK_S4_B1_SKIP
.done:
    ret
%endif

%ifdef MS_SPX_TP4
; Select SWA/CK64 kernel ID in esi from cb_swadirect_en (0..4); clobbers only esi & flags.
; 0=v8 base, 1=v9 both, 2=v10 swa9/tr (default), 3=swa9/core, 4=swa9/zero.
cb_pick_swa_kid:
    mov     esi, CK_GQA_MIXED_SPLITKV_FP8
    cmp     dword [cb_swadirect_en], 1
    jb      .done
    je      .v1
    cmp     dword [cb_swadirect_en], 2
    je      .v2
    cmp     dword [cb_swadirect_en], 3
    je      .v3
    cmp     dword [cb_swadirect_en], 4
    je      .v4
    ret
.v1:
    mov     esi, CK_GQA_MIXED_SPLITKV_FP8_SWADIRECT
    ret
.v2:
    mov     esi, CK_GQA_MIXED_SPLITKV_FP8_SWA9_TR
    ret
.v3:
    mov     esi, CK_GQA_MIXED_SPLITKV_FP8_SWA9_CORE
    ret
.v4:
    mov     esi, CK_GQA_MIXED_SPLITKV_FP8_SWA9_ZERO
.done:
    ret

; Select CK57 (DFlash2 GQA Split-KV) kernel ID in esi & eax from cb_ck57_df9_en (0..1).
cb_pick_ck57_kid:
    mov     esi, CK_DF_GQA_WMMA_SPLITKV
    cmp     dword [cb_ck57_df9_en], 0
    je      .done
    mov     esi, CK_DF_GQA_WMMA_SPLITKV_DF9_KEEP
.done:
    mov     eax, esi
    ret

; Select CK56 (DFlash2 dyn_conv + res + rmsnorm -> FP8) kernel ID in esi & eax from cb_ck56_dyn9_en (0..1).
cb_pick_ck56_kid:
    mov     esi, CK_DF_CONV_NORM_FP8
    cmp     dword [cb_ck56_dyn9_en], 0
    je      .done
    mov     esi, CK_DF_CONV_NORM_FP8_DYN9_LEAN
.done:
    mov     eax, esi
    ret

; Select CK77 (FP8 M16 N64 Split-K GEMM) kernel ID in esi & eax from cb_ck77_gem9_mode (0..5).
cb_pick_ck77_kid:
    mov     esi, CK_GEMM_FP8_M16_AB_SK
    mov     eax, [cb_ck77_gem9_mode]
    cmp     eax, 1
    jb      .done
    je      .v1
    cmp     eax, 2
    je      .v2
    cmp     eax, 3
    je      .v3
    cmp     eax, 4
    je      .v4
    cmp     eax, 5
    je      .v5
    jmp     .done
.v1:
    mov     esi, CK_GEMM_FP8_M16_AB_SK_GEM9_PK
    jmp     .done
.v2:
    mov     esi, CK_GEMM_FP8_M16_AB_SK_GEM9_FASTPK
    jmp     .done
.v3:
    mov     esi, CK_GEMM_FP8_M16_AB_SK_GEM9_MASK
    jmp     .done
.v4:
    mov     esi, CK_GEMM_FP8_M16_AB_SK_GEM9_FAST
    jmp     .done
.v5:
    mov     esi, CK_GEMM_FP8_M16_AB_SK_EPI_FAST
.done:
    mov     eax, esi
    ret

; Select TP4 M16 MoE GU kernel ID in esi & eax from cb_moe_tk512_mode and cb_moe_gu_v11_mode (0..3).
cb_pick_moe_gu_kid:
    mov     esi, CK_MOE_GU_PERSIST
    cmp     dword [cb_moe_tk512_mode], 1
    jne     .done
    mov     esi, CK_MOE_GU_PERSIST_TK512
    mov     eax, [cb_moe_gu_v11_mode]
    cmp     eax, 1
    jb      .done
    je      .v1
    cmp     eax, 2
    je      .v2
    cmp     eax, 3
    je      .v3
    jmp     .done
.v1:
    mov     esi, CK_MOE_GU_V11_CUT1
    jmp     .done
.v2:
    mov     esi, CK_MOE_GU_V11_CUT2
    jmp     .done
.v3:
    mov     esi, CK_MOE_GU_V11_CUT12
.done:
    mov     eax, esi
    ret

; Select TP4 M16 MoE DN kernel ID in esi & eax from cb_dn_wgs (PLASM_DN_EX4), cb_moe_tk512_mode, cb_moe_dn_v11_mode (0..4).
cb_pick_moe_dn_kid:
    mov     esi, CK_MOE_DN_PERSIST
%ifdef CB_DECODE_KNOBS
    mov     eax, [cb_dn_wgs]
    test    eax, eax
    jz      .chk_tk512
    mov     esi, CK_MOE_DN_PERSIST_1280
    cmp     eax, 1280
    je      .done
    mov     esi, CK_MOE_DN_PERSIST_1536
    cmp     eax, 1536
    je      .done
    mov     esi, CK_MOE_DN_PERSIST_2560
    jmp     .done
%endif
.chk_tk512:
    cmp     dword [cb_moe_tk512_mode], 0
    je      .done
    mov     esi, CK_MOE_DN_PERSIST_TK512
    mov     eax, [cb_moe_dn_v11_mode]
    cmp     eax, 1
    jb      .done
    je      .v1
    cmp     eax, 2
    je      .v2
    cmp     eax, 3
    je      .v3
    cmp     eax, 4
    je      .v4
    jmp     .done
.v1:
    mov     esi, CK_MOE_DN_V11_CUT3A
    jmp     .done
.v2:
    mov     esi, CK_MOE_DN_V11_CUT3B
    jmp     .done
.v3:
    mov     esi, CK_MOE_DN_V11_CUT4
    jmp     .done
.v4:
    mov     esi, CK_MOE_DN_V11_CUT34
.done:
    mov     eax, esi
    ret

; Select v14 E1 MXFP4 GU kernel ID in esi & eax (falls back to v13 cb_pick_moe_gu_kid when cb_v14_e1_gu_act==0).
cb_pick_v14_e1_gu_kid:
    mov     eax, [cb_v14_e1_gu_act]
    test    eax, eax
    jz      cb_pick_moe_gu_kid
    cmp     eax, 1
    je      .g1
    cmp     eax, 2
    je      .g2
    cmp     eax, 3
    je      .g3
    cmp     eax, 4
    je      .g4
    jmp     cb_pick_moe_gu_kid
.g1:
    mov     esi, CK_V14_E1_GU_DEDUP_SC
    jmp     .gdone
.g2:
    mov     esi, CK_V14_E1_GU_TDM3
    jmp     .gdone
.g3:
    mov     esi, CK_V14_E1_GU_DSWAIT
    jmp     .gdone
.g4:
    mov     esi, CK_V14_E1_GU_ALL
.gdone:
    mov     eax, esi
    ret

; Select v14 E1 MXFP4 DN kernel ID in esi & eax (falls back to v13 cb_pick_moe_dn_kid when cb_v14_e1_dn_act==0).
cb_pick_v14_e1_dn_kid:
    mov     eax, [cb_v14_e1_dn_act]
    test    eax, eax
    jz      cb_pick_moe_dn_kid
    cmp     eax, 1
    je      .d1
    cmp     eax, 2
    je      .d2
    cmp     eax, 3
    je      .d3
    cmp     eax, 4
    je      .d4
    cmp     eax, 5
    je      .d5
    jmp     cb_pick_moe_dn_kid
.d1:
    mov     esi, CK_V14_E1_DN_BANK
    jmp     .ddone
.d2:
    mov     esi, CK_V14_E1_DN_VGPR_SC
    jmp     .ddone
.d3:
    mov     esi, CK_V14_E1_DN_TDM3_DS
    cmp     dword [cb_v18_dn_grid_act], 1152
    jne     .ddone
    mov     esi, CK_V18_E1_DN_TDM3_DS_1152
    jmp     .ddone
.d4:
    mov     esi, CK_V14_E1_DN_ALL
    jmp     .ddone
.d5:
    mov     esi, CK_V14_E1_DN_ALL_VGPR
.ddone:
    mov     eax, esi
    ret

; Compute v14 E1 MXFP4 DN launch geometry (PRESERVES rax, rbx, r15, rdi, rsi!):
;   When cb_v14_e1_dn_act == 0: falls through to v13 cb_pick_moe_dn_wgs_lds.
;   When cb_v14_e1_dn_act in 1..5: edx=1024, ecx=65536 (1024*64), r8d=64, r9d=arm LDS.
cb_pick_v14_e1_dn_wgs_lds:
    mov     ecx, [cb_v14_e1_dn_act]
    test    ecx, ecx
    jz      cb_pick_moe_dn_wgs_lds
    mov     edx, 1024
    mov     r9d, 44032              ; arm 1 (dn_bank) & arm 4 (dn_all)
    cmp     ecx, 1
    je      .e1_dn_done
    cmp     ecx, 4
    je      .e1_dn_done
    mov     r9d, 34816              ; arm 2 (dn_vgpr_sc) & arm 5 (dn_all_vgpr)
    cmp     ecx, 2
    je      .e1_dn_done
    cmp     ecx, 5
    je      .e1_dn_done
    mov     r9d, 43008              ; arm 3 (dn_tdm3_ds)
    cmp     ecx, 3
    jne     cb_pick_moe_dn_wgs_lds
    cmp     dword [cb_v18_dn_grid_act], 1152
    jne     .e1_dn_done
    mov     edx, 1152               ; coupled v18 dn3_1152: grid_x = 1152*64 = 73728
    jmp     .e1_dn_done
.e1_dn_done:
    mov     ecx, edx
    shl     ecx, 6
    mov     r8d, 64
    ret
%endif

; Compute TP4 M16 MoE DN launch geometry (PRESERVES rax, rbx, r15, rdi, rsi!):
;   edx = dn_wgs (1024 for modes 0/1/2; 1280 ONLY for modes 3/4; or PLASM_DN_EX4 if set)
;   ecx = grid_x = dn_wgs << 6
;   r8d = block_x = 64
;   r9d = lds_bytes (43008/44032/34816/43008/34816 for v11 modes 0..4; 45056 for legacy)
cb_pick_moe_dn_wgs_lds:
    mov     edx, 1024
    mov     r9d, 45056
%ifdef CB_DECODE_KNOBS
    mov     ecx, [cb_dn_wgs]
    test    ecx, ecx
    jz      .chk_tk
    mov     edx, ecx
    jmp     .done
%endif
.chk_tk:
%ifdef MS_SPX_TP4
    cmp     dword [cb_moe_tk512_mode], 0
    je      .done
    mov     r9d, 43008
    mov     ecx, [cb_moe_dn_v11_mode]
    cmp     ecx, 1
    jb      .done
    je      .v1
    cmp     ecx, 2
    je      .v2
    cmp     ecx, 3
    je      .v3
    cmp     ecx, 4
    je      .v4
    jmp     .done
.v1:
    mov     r9d, 44032
    jmp     .done
.v2:
    mov     r9d, 34816
    jmp     .done
.v3:
    mov     edx, 1280
    mov     r9d, 43008
    jmp     .done
.v4:
    mov     edx, 1280
    mov     r9d, 34816
%endif
.done:
    mov     ecx, edx
    shl     ecx, 6
    mov     r8d, 64
    ret

cb_v11_dn_wgs:
    call    cb_pick_moe_dn_wgs_lds
    mov     eax, edx
    ret

cb_v11_dn_lds:
    call    cb_pick_moe_dn_wgs_lds
    mov     eax, r9d
    ret

cb_v11_dn_gridx:
    call    cb_pick_moe_dn_wgs_lds
    mov     eax, ecx
    ret

%ifdef CB_S7
; The scheduler emits one tile per decoding request, then prefill tiles.
; rdi = tiles, rsi = private suffix list, edx = n_tiles, ecx = rows,
; r8 = n_decode_reqs. Both lists must describe complete, contiguous ranges.
cb_plan_s7:
    mov     dword [cb_s7_pass], 0
    mov     dword [cb_s7_dec], 0
    cmp     dword [cb_s7_mode], 0
    je      .done
    cmp     dword [cb_fp8_kv_enabled], 1
    jne     .done
    cmp     dword [g_n_gpus], 4
    jne     .done
    test    r8, r8
    jz      .done
    cmp     r8, CB_MAX_REQS
    ja      .done
    cmp     r8, rdx
    jae     .done
    mov     [cb_s7_dec + 4], r8d
    mov     [cb_s7_pf + 4], edx
    sub     [cb_s7_pf + 4], r8d
    xor     r9d, r9d                ; cumulative rows
    xor     r10d, r10d              ; maximum decode start
    xor     r11d, r11d              ; maximum decode end
.decode:
    cmp     [rdi], r9d
    jne     .done
    cmp     dword [rdi + 8], CB_MAX_REQS
    jae     .done
    mov     eax, [rdi + 12]
    dec     eax
    cmp     eax, 7
    ja      .done
    inc     eax
    add     r9d, eax
    cmp     r10d, [rdi + 4]
    cmovb   r10d, [rdi + 4]
    add     eax, [rdi + 4]
    jc      .done
    cmp     eax, CB_MAX_PAGES_REQ * 16
    ja      .done
    cmp     eax, r11d
    cmova   r11d, eax
    add     rdi, 16
    dec     r8d
    jnz     .decode
    mov     [cb_s7_dec_end], r11d
    mov     edx, [cb_s7_pf + 4]
    xor     r11d, r11d              ; maximum prefill end
.prefill:
    lea     eax, [r9 + r8]
    cmp     eax, [rdi]
    jne     .done
    cmp     dword [rdi + 8], CB_MAX_REQS
    jae     .done
    mov     [rsi], r8d
    mov     eax, [rdi + 4]
    mov     [rsi + 4], eax
    mov     rax, [rdi + 8]
    mov     [rsi + 8], rax
    shr     rax, 32
    dec     eax
    cmp     eax, 7
    ja      .done
    inc     eax
    add     r8d, eax
    add     eax, [rdi + 4]
    jc      .done
    cmp     eax, CB_MAX_PAGES_REQ * 16
    ja      .done
    cmp     eax, r11d
    cmova   r11d, eax
    add     rdi, 16
    add     rsi, 16
    dec     edx
    jnz     .prefill
    lea     eax, [r9 + r8]
    cmp     eax, ecx
    jne     .done
    lea     eax, [r11 + r11]
    cmp     r10d, eax
    jb      .done
    mov     [cb_s7_pf_end], r11d
    mov     [cb_s7_pf], r8d
    mov     [cb_s7_dec], r9d        ; nonzero publishes the complete plan
.done:
    ret

; Shift only the row-major input and final output buffers. Partial buffers
; are local to a pass and can be reused after its ordered merge.
%macro CB_S7_OFFSET 1
    cmp     dword [cb_s7_pass], 2
    jne     %%done
    mov     r11d, [cb_s7_dec]
    shl     r11, %1
    add     rdx, r11
%%done:
%endmacro
%endif

cb_get_kern:
    imul    eax, edi, CK_COUNT
    add     eax, esi
    lea     rdx, [cb_kern_va]
    mov     rax, [rdx + rax*8]
    ret

; cb_alloc_ka(edi = g, esi = bytes) -> rax = VRAM kernarg ptr (64B aligned)
cb_alloc_ka:
    mov     eax, edi
    imul    rax, rax, CbGpuWs_size
    lea     r8, [cb_ws + rax]
    mov     rcx, [r8 + CbGpuWs.ka_cursor]
    mov     edx, esi
    add     edx, 63
    and     edx, ~63
    lea     r9, [rcx + rdx]
    cmp     r9, CB_KA_POOL_SZ
    jbe     .ok
    xor     ecx, ecx
    mov     r9d, edx
.ok:
    mov     [r8 + CbGpuWs.ka_cursor], r9
    mov     rax, [r8 + CbGpuWs.kernargs]
    add     rax, rcx
    ret

; cb_reset_ka
cb_reset_ka:
    xor     ecx, ecx
.lp:
    cmp     ecx, [g_n_gpus]
    jge     .done
    imul    rax, rcx, CbGpuWs_size
    mov     qword [cb_ws + rax + CbGpuWs.ka_cursor], 0
    inc     ecx
    jmp     .lp
.done:
    ret

%ifdef CB_PROFILE
cb_prof_now_ns:
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [cb_prof_ts]
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [cb_prof_ts]
    imul    rax, rax, 1000000000
    add     rax, [cb_prof_ts + 8]
    ret

; edi = M
cb_prof_check_start:
    mov     dword [cb_prof_active], 0
    xor     ecx, ecx
    cmp     edi, 6
    jb      .already
    cmp     edi, 16
    jbe     .bk4
    cmp     edi, 24
    jb      .already
    cmp     edi, 40
    jbe     .bk0
    cmp     edi, 96
    jb      .already
    cmp     edi, 136
    jbe     .bk1
    cmp     edi, 200
    jb      .already
    cmp     edi, 264
    jbe     .bk2
    cmp     edi, 400
    jb      .already
    cmp     edi, 520
    jbe     .bk3
    ret
.bk4: mov ecx, 16
    jmp .chk
.bk0: mov ecx, 1
    jmp .chk
.bk1: mov ecx, 2
    jmp .chk
.bk2: mov ecx, 4
    jmp .chk
.bk3: mov ecx, 8
.chk:
    test    [cb_prof_seen], ecx
    jnz     .already
    or      [cb_prof_seen], ecx
    mov     dword [cb_prof_active], 1
    mov     [cb_prof_M], edi
    call    kfd_mgpu_sync_all
    call    cb_prof_now_ns
    mov     [cb_prof_t0], rax
.already:
    ret

; edi = slot (0..8)
cb_prof_mark:
    cmp     dword [cb_prof_active], 0
    je      .skip
    push    rbx
    mov     ebx, edi
    call    kfd_mgpu_sync_all
    call    cb_prof_now_ns
    mov     rcx, rax
    sub     rcx, [cb_prof_t0]
    mov     [cb_prof_t0], rax
    mov     rax, rcx
    xor     edx, edx
    mov     r8d, 1000
    div     r8
    lea     r9, [cb_prof_us]
    mov     [r9 + rbx*8], rax
    pop     rbx
.skip:
    ret

cb_prof_dump:
    cmp     dword [cb_prof_active], 0
    je      .skip
    push    rbx
    push    r12
    lea     rdi, [m_prof_hdr]
    call    muse_print_str
    mov     edi, [cb_prof_M]
    call    muse_print_dec
    lea     r12, [m_prof_tags]
    xor     ebx, ebx
.lp:
    cmp     ebx, 9
    jge     .end
    lea     rdi, [m_prof_sp]
    call    muse_print_str
    mov     rdi, r12
    call    muse_print_str
.adv:
    cmp     byte [r12], 0
    je      .adv_ok
    inc     r12
    jmp     .adv
.adv_ok:
    inc     r12
    lea     rax, [cb_prof_us]
    mov     rdi, [rax + rbx*8]
    call    muse_print_dec
    inc     ebx
    jmp     .lp
.end:
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    mov     dword [cb_prof_active], 0
    pop     r12
    pop     rbx
.skip:
    ret
%endif

%macro CB_PROF_MARK 1
%ifdef CB_PROFILE
    cmp     r14d, 2
    jne     %%sk
    mov     edi, (%1)
    call    cb_prof_mark
%%sk:
%endif
%endmacro

%ifdef CB_PROFILE
cb_prof_sub_start:
    cmp     dword [cb_prof_active], 0
    je      .sk
    call    kfd_mgpu_sync_all
    call    cb_prof_now_ns
    mov     [cb_prof_sub_t0], rax
.sk:
    ret

; edi = sub_slot (0..7)
cb_prof_sub_mark:
    cmp     dword [cb_prof_active], 0
    je      .sk
    push    rbx
    mov     ebx, edi
    call    kfd_mgpu_sync_all
    call    cb_prof_now_ns
    mov     rcx, rax
    sub     rcx, [cb_prof_sub_t0]
    mov     [cb_prof_sub_t0], rax
    mov     rax, rcx
    xor     edx, edx
    mov     r8d, 1000
    div     r8
    lea     r9, [cb_prof_sub_us]
    mov     [r9 + rbx*8], rax
    pop     rbx
.sk:
    ret

cb_prof_sub_dump:
    cmp     dword [cb_prof_active], 0
    je      .sk
    push    rbx
    push    r12
    lea     rdi, [m_prof_sub_hdr]
    call    muse_print_str
    mov     edi, [cb_prof_M]
    call    muse_print_dec
    lea     r12, [m_prof_sub_tags]
    xor     ebx, ebx
.lp:
    cmp     ebx, 8
    jge     .end
    mov     rdi, r12
    call    muse_print_str
.adv:
    cmp     byte [r12], 0
    je      .adv_ok
    inc     r12
    jmp     .adv
.adv_ok:
    inc     r12
    lea     rax, [cb_prof_sub_us]
    mov     rdi, [rax + rbx*8]
    call    muse_print_dec
    inc     ebx
    jmp     .lp
.end:
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    pop     r12
    pop     rbx
.sk:
    ret
%endif

%macro CB_PROF_SUB_START 0
%ifdef CB_PROFILE
    cmp     r14d, 2
    jne     %%sk
    test    ebx, ebx
    jnz     %%sk
    call    cb_prof_sub_start
%%sk:
%endif
%endmacro

%macro CB_PROF_SUB 1
%ifdef CB_PROFILE
    cmp     r14d, 2
    jne     %%sk
    test    ebx, ebx
    jnz     %%sk
    mov     edi, (%1)
    call    cb_prof_sub_mark
%%sk:
%endif
%endmacro

; cb_strcat(rdi = dst, rsi = src) -> rax = end
cb_strcat:
    mov     rax, rdi
.lp:
    mov     dl, [rsi]
    test    dl, dl
    jz      .done
    mov     [rax], dl
    inc     rax
    inc     rsi
    jmp     .lp
.done:
    mov     byte [rax], 0
    ret

; cb_load_kern_one(edi = kid) -> eax = 0 or -1
cb_load_kern_one:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 ; [rsp+0]=kid, [rsp+8]=file_sz, [rsp+16]=fd

    mov     [rsp + 0], edi
    lea     r8, [cb_kname_tbl]
    mov     r12, [r8 + rdi*8]
    cmp     edi, CK_MOE_ROUTER
    jne     .name_ok
    cmp     qword [g_ep_remap_host], 0
    je      .name_ok
    lea     r12, [kn_cb_33_remap]
.name_ok:
    cmp     edi, 93
    jae     .extra_serving
    cmp     edi, CK_SERVING_COUNT
    jge     .try_kern_dir

.extra_serving:
    ; Serving kernel: try serving/build/<name>, fallback build/<name>
    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir1]
    call    cb_strcat
    mov     rdi, rax
    mov     rsi, r12
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .opened

    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir2]
    call    cb_strcat
    mov     rdi, rax
    mov     rsi, r12
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .opened
    jmp     .err_open

.try_kern_dir:
    mov     rsi, [g_kern_dir]
    test    rsi, rsi
    jz      .try_build_fb
    lea     rdi, [cb_path_buf]
    call    cb_strcat
    cmp     rax, cb_path_buf
    je      .kd_noslash
    cmp     byte [rax - 1], '/'
    je      .kd_noslash
    mov     byte [rax], '/'
    inc     rax
    mov     byte [rax], 0
.kd_noslash:
    mov     rdi, rax
    mov     rsi, r12
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .opened

.try_build_fb:
    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir2]
    call    cb_strcat
    mov     rdi, rax
    mov     rsi, r12
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .opened

.err_open:
    lea     rdi, [m_cb_kern_err]
    call    muse_print_str
    mov     rdi, r12
    call    muse_print_str
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    mov     eax, -1
    jmp     .ret

.opened:
    mov     [rsp + 16], rax         ; fd
    mov     rdi, rax
    lea     rsi, [cb_stat_buf]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .err_close
    mov     r13, [cb_stat_buf + STAT_ST_SIZE_OFF]
    cmp     r13, 256
    jb      .err_close
    mov     [rsp + 8], r13

    ; Allocate +4096 B executable guard padding on GPU 0 and read file
    lea     r14, [r13 + 4096]
    add     r14, 4095
    and     r14, ~4095
    xor     edi, edi
    mov     rsi, r14
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err_close
    mov     r15, rax

    ; Zero guard tail
    mov     rdi, r15
    add     rdi, r13
    mov     rcx, r14
    sub     rcx, r13
    xor     eax, eax
    rep     stosb

    ; Read file into GPU 0 VRAM
    mov     rbx, r15
    mov     rbp, r13
.rd_lp:
    test    rbp, rbp
    jz      .rd_done
    mov     rdi, [rsp + 16]
    mov     rsi, rbx
    mov     rdx, rbp
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .err_close
    add     rbx, rax
    sub     rbp, rax
    jmp     .rd_lp
.rd_done:
    mov     rdi, [rsp + 16]
    mov     eax, SYS_close
    syscall
    sfence

    mov     eax, [rsp + 0]
    lea     rdx, [cb_kern_va]
    mov     [rdx + rax*8], r15
    mov     rdi, r15
    mov     rsi, r12
    call    prof_register_kernel    ; profiler name table (no-op when off)

    ; Replicate to GPUs 1..n_gpus-1
    mov     ebx, 1
.rep_lp:
    cmp     ebx, [g_n_gpus]
    jge     .ok
    mov     edi, ebx
    mov     rsi, r14
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err_oom
    mov     rdi, rax
    mov     rsi, r15
    mov     rcx, r14
    shr     rcx, 3
    rep     movsq
    sfence
    imul    ecx, ebx, CK_COUNT
    add     ecx, [rsp + 0]
    lea     rdx, [cb_kern_va]
    mov     [rdx + rcx*8], rax
    mov     rdi, rax
    mov     rsi, r12
    call    prof_register_kernel
    inc     ebx
    jmp     .rep_lp

.ok:
    xor     eax, eax
    jmp     .ret
.err_close:
    mov     rdi, [rsp + 16]
    mov     eax, SYS_close
    syscall
.err_oom:
    mov     eax, -1
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_env_match(rsi = env_entry, rdx = prefix_cstr) -> rax = ptr to value or 0 (clobbers r8)
cb_env_match:
    xor     r8d, r8d
.lp:
    mov     al, [rdx + r8]
    test    al, al
    jz      .hit
    cmp     al, [rsi + r8]
    jne     .miss
    inc     r8d
    jmp     .lp
.hit:
    lea     rax, [rsi + r8]
    ret
.miss:
    xor     eax, eax
    ret

; cb_set_trace_buf(rdi = u64 *trace_buf_4qwords or 0)
cb_set_trace_buf:
    mov     [cb_trace_ptr], rdi
    ret

; cb_trace_stamp_off(edi = byte offset 0/8/16/24) - preserves all GPRs
cb_trace_stamp_off:
    push    rax
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r11
    mov     rax, [cb_trace_ptr]
    test    rax, rax
    jz      .done
    push    rdi
    push    rax
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [cb_trace_ts]
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [cb_trace_ts]
    imul    rax, rax, 1000000000
    add     rax, [cb_trace_ts + 8]
    pop     rdx
    pop     rcx
    mov     [rdx + rcx], rax
.done:
    pop     r11
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    pop     rax
    ret

cb_print_v9_cfg:
    lea     rdi, [m_v9_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_vram_contig_cfg]
    call    muse_print_dec
    lea     rdi, [m_v9_swad]
    call    muse_print_str
    mov     edi, [cb_swadirect_en]
    call    muse_print_dec
    lea     rdi, [m_v9_ck78]
    call    muse_print_str
    mov     edi, [cb_ck78_burst_en]
    call    muse_print_dec
    lea     rdi, [m_v9_moe]
    call    muse_print_str
    mov     edi, [cb_moe_tk512_mode]
    call    muse_print_dec
    lea     rdi, [m_v9_d3kg8]
    call    muse_print_str
    mov     edi, [cb_d3_post_kg8_en]
    call    muse_print_dec
    lea     rdi, [m_v9_s4opt]
    call    muse_print_str
    mov     edi, [cb_s4_opt_en]
    call    muse_print_dec
    lea     rdi, [m_v9_rx]
    call    muse_print_str
    mov     edi, [cb_fast_radix_cfg]
    call    muse_print_dec
    lea     rdi, [m_v9_trc]
    call    muse_print_str
    xor     edi, edi
    cmp     qword [cb_trace_ptr], 0
    setne   dil
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v10_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_s4_opt_en]
    call    muse_print_dec
    lea     rdi, [m_v9_swad]
    call    muse_print_str
    mov     edi, [cb_swadirect_en]
    call    muse_print_dec
    lea     rdi, [m_v9_ck78]
    call    muse_print_str
    mov     edi, [cb_ck78_burst_en]
    call    muse_print_dec
    lea     rdi, [m_v10_ck79]
    call    muse_print_str
    mov     edi, [cb_ck79_min_en]
    call    muse_print_dec
    lea     rdi, [m_v10_ck80]
    call    muse_print_str
    mov     edi, [cb_ck80_min_en]
    call    muse_print_dec
    lea     rdi, [m_v10_ck82]
    call    muse_print_str
    mov     edi, [cb_ck82_min_en]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v11_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_ck57_df9_en]
    call    muse_print_dec
    lea     rdi, [m_v11_ck56]
    call    muse_print_str
    mov     edi, [cb_ck56_dyn9_en]
    call    muse_print_dec
    lea     rdi, [m_v11_gu]
    call    muse_print_str
    mov     edi, [cb_moe_gu_v11_mode]
    call    muse_print_dec
    lea     rdi, [m_v11_dn]
    call    muse_print_str
    mov     edi, [cb_moe_dn_v11_mode]
    call    muse_print_dec
    lea     rdi, [m_v11_gem9]
    call    muse_print_str
    mov     edi, [cb_ck77_gem9_mode]
    call    muse_print_dec
    lea     rdi, [m_v11_dnwgs]
    call    muse_print_str
    call    cb_pick_moe_dn_wgs_lds
    mov     edi, edx
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v12_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_s4_opt_en]
    call    muse_print_dec
    lea     rdi, [m_v11_dnwgs]
    call    muse_print_str
    call    cb_pick_moe_dn_wgs_lds
    mov     edi, edx
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v14_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_v14_a1_mode]
    call    muse_print_dec
    lea     rdi, [m_v14_a2]
    call    muse_print_str
    mov     edi, [cb_v14_a2_mode]
    call    muse_print_dec
    lea     rdi, [m_v14_e1gu]
    call    muse_print_str
    mov     edi, [cb_v14_e1_gu_mode]
    call    muse_print_dec
    lea     rdi, [m_v14_e1dn]
    call    muse_print_str
    mov     edi, [cb_v14_e1_dn_mode]
    call    muse_print_dec
    lea     rdi, [m_v14_d4]
    call    muse_print_str
    mov     edi, [cb_v14_d4_mode]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v15_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_v15_d1_mode]
    call    muse_print_dec
    lea     rdi, [m_v15_qkv_wide]
    call    muse_print_str
    mov     edi, [cb_v15_qkv_wide_mode]
    call    muse_print_dec
    lea     rdi, [m_v15_sg]
    call    muse_print_str
    mov     edi, [cb_v15_sg_mode]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v16_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_v16_ck80_combo_en]
    call    muse_print_dec
    lea     rdi, [m_v16_atom_full]
    call    muse_print_str
    mov     edi, [cb_v16_atom_full_en]
    call    muse_print_dec
    lea     rdi, [m_v16_min_kv]
    call    muse_print_str
    mov     edi, [cb_v16_atom_min_kv]
    call    muse_print_dec
    lea     rdi, [m_v16_max_b]
    call    muse_print_str
    mov     edi, [cb_v16_atom_max_batch]
    call    muse_print_dec
    lea     rdi, [m_v16_kv_pgs]
    call    muse_print_str
    mov     edi, [cb_v16_atom_kv_pages]
    call    muse_print_dec
%ifdef MS_SPX_TP4
    lea     rdi, [m_v16_atom_rdy]
    call    muse_print_str
    mov     edi, [cb_v16_atom_ready]
    call    muse_print_dec
%endif
    lea     rdi, [m_v16_chk_mode]
    call    muse_print_str
    mov     edi, [cb_v16_check_mode]
    call    muse_print_dec
    lea     rdi, [m_v16_timing]
    call    muse_print_str
    mov     edi, [cb_v16_timing_en]
    call    muse_print_dec
    lea     rdi, [m_v16_atom_swa]
    call    muse_print_str
    mov     edi, [cb_v16_atom_swa_en]
    call    muse_print_dec
    lea     rdi, [m_v16_swa_max_b]
    call    muse_print_str
    mov     edi, [cb_v16_atom_swa_max_batch]
    call    muse_print_dec
%ifdef MS_SPX_TP4
    lea     rdi, [m_v16_swa_rdy]
    call    muse_print_str
    mov     edi, [cb_v16_atom_swa_ready]
    call    muse_print_dec
%endif
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v17_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_v17_qkv_fuse_mode]
    call    muse_print_dec
    lea     rdi, [m_v17_ck79_tap]
    call    muse_print_str
    mov     edi, [cb_v17_ck79_tap_en]
    call    muse_print_dec
    lea     rdi, [m_v17_hd_rdy]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     edi, [cb_v17_head_done_ready]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v18_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_v18_qkv_v2_mode]
    call    muse_print_dec
    lea     rdi, [m_v18_dn_grid]
    call    muse_print_str
    mov     edi, [cb_v18_dn_grid_mode]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v19_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_v19_ep_ring_mode]
    call    muse_print_dec
    lea     rdi, [m_v19_ring_rdy]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     edi, [cb_v19_ep_ring_ready]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v19_ring_layers]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     edi, [cb_v19_ep_ring_layers]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_sched_fix_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_swa_radix_commit_first_cfg]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_radix_swa_cfg_hdr]
    call    muse_print_str
    mov     edi, [sched_swa_trim_keep]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    lea     rdi, [m_v21_cfg_hdr]
    call    muse_print_str
    mov     edi, [cb_v21_main_highm_en]
    call    muse_print_dec
    lea     rdi, [m_v21_p7s]
    call    muse_print_str
    mov     edi, [cb_v21_p7s_bal_en]
    call    muse_print_dec
    lea     rdi, [m_v21_p7m]
    call    muse_print_str
    mov     edi, [cb_v21_p7m_merge_en]
    call    muse_print_dec
    lea     rdi, [m_v21_k64]
    call    muse_print_str
    mov     edi, [cb_v21_k64_extend_en]
    call    muse_print_dec
    lea     rdi, [m_v21_thr768]
    call    muse_print_str
    mov     edi, [cb_v21_swa_thresh768_en]
    call    muse_print_dec
    lea     rdi, [m_v21_desc_vram]
    call    muse_print_str
    mov     edi, [cb_desc_vram_on]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    ret

; Print v16 dispatch coverage & fallback counters (called on clean shutdown)
muse_cb_print_v16_stats:
    lea     rdi, [m_v16_st_hdr]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v16_stat_atom_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v16_st_rp]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v16_stat_atom_repacks]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v16_st_fb]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v16_stat_atom_fallbacks]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v16_st_so]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     edi, [cb_v16_atom_sticky_off]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v16_st_ck80]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v16_stat_ck80_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v16_st_swa_d]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v16_stat_swa_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v16_st_swa_s]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v16_stat_swa_seeds]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v16_st_swa_fb]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v16_stat_swa_fallbacks]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
%ifdef MS_SPX_TP4
    ; v22: separate line (keeps the [V16_STATS] line format that runners parse with a $ anchor)
    cmp     dword [cb_v22_swa_1tg_min_b], 0
    je      .v22_st_done
    lea     rdi, [m_v22_st_1tg]
    call    muse_print_str
    mov     rdi, [cb_v22_stat_swa_1tg_disps]
    call    muse_print_dec
    lea     rdi, [m_v22_st_minb]
    call    muse_print_str
    mov     edi, [cb_v22_swa_1tg_min_b]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
.v22_st_done:
    cmp     dword [cb_v22_ck80_maxm], 0
    je      .v22_st_ck80_done
    lea     rdi, [m_v22_st_ck80]
    call    muse_print_str
    mov     rdi, [cb_v22_stat_ck80_hi]
    call    muse_print_dec
    lea     rdi, [m_v22_st_ck80m]
    call    muse_print_str
    mov     edi, [cb_v22_ck80_maxm]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
.v22_st_ck80_done:
%endif
    ; Dedicated line: [RADIX_SWA] trunc_matches=N lost_pages=M
    lea     rdi, [m_radix_swa_hdr]
    call    muse_print_str
    mov     rdi, [radix_swa_trunc_matches]
    call    muse_print_dec
    lea     rdi, [m_radix_swa_lost]
    call    muse_print_str
    mov     rdi, [radix_swa_lost_pages]
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
%ifdef MS_SPX_TP4
    cmp     dword [cb_v16_timing_en], 0
    je      .v16_tm_done
    push    rbx
    mov     rbx, [cb_v16_t_steps]
    lea     rdi, [m_v16_tm_hdr]
    call    muse_print_str
    mov     rdi, rbx
    call    muse_print_dec
    lea     rdi, [m_v16_tm_plan]
    call    muse_print_str
    mov     rdi, [cb_v16_t_plan_ns]
    call    muse_print_dec
    lea     rdi, [m_v16_tm_copy]
    call    muse_print_str
    mov     rdi, [cb_v16_t_copy_ns]
    call    muse_print_dec
    lea     rdi, [m_v16_tm_fill]
    call    muse_print_str
    mov     rdi, [cb_v16_t_fill_ns]
    call    muse_print_dec
    lea     rdi, [m_v16_tm_chk]
    call    muse_print_str
    mov     rdi, [cb_v16_t_chk_ns]
    call    muse_print_dec

    ; Compute integer mean ns (0 if steps == 0)
    lea     rdi, [m_v16_tm_mplan]
    call    muse_print_str
    xor     edi, edi
    test    rbx, rbx
    jz      .v16_mp_p
    mov     rax, [cb_v16_t_plan_ns]
    xor     edx, edx
    div     rbx
    mov     rdi, rax
.v16_mp_p:
    call    muse_print_dec

    lea     rdi, [m_v16_tm_mcopy]
    call    muse_print_str
    xor     edi, edi
    test    rbx, rbx
    jz      .v16_mc_p
    mov     rax, [cb_v16_t_copy_ns]
    xor     edx, edx
    div     rbx
    mov     rdi, rax
.v16_mc_p:
    call    muse_print_dec

    lea     rdi, [m_v16_tm_mfill]
    call    muse_print_str
    xor     edi, edi
    test    rbx, rbx
    jz      .v16_mf_p
    mov     rax, [cb_v16_t_fill_ns]
    xor     edx, edx
    div     rbx
    mov     rdi, rax
.v16_mf_p:
    call    muse_print_dec

    lea     rdi, [m_v16_tm_mchk]
    call    muse_print_str
    xor     edi, edi
    test    rbx, rbx
    jz      .v16_mk_p
    mov     rax, [cb_v16_t_chk_ns]
    xor     edx, edx
    div     rbx
    mov     rdi, rax
.v16_mk_p:
    call    muse_print_dec

    lea     rdi, [m_cb_nl]
    call    muse_print_str
    pop     rbx
.v16_tm_done:
%endif
    call    muse_cb_print_v17_stats
    ret

; Print v17 fused kernel dispatch counters (called on clean shutdown)
muse_cb_print_v17_stats:
    lea     rdi, [m_v17_st_hdr]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v17_stat_qkv_swa_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v17_st_qkv_full]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v17_stat_qkv_full_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v17_st_ck79_tap]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v17_stat_ck79_tap_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    call    muse_cb_print_v18_stats
    ret

; Print v18 dispatch counters (called on clean shutdown)
muse_cb_print_v18_stats:
    lea     rdi, [m_v18_st_hdr]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v18_stat_qkv_qwrap_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v18_st_qgate]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v18_stat_qkv_qgate_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v18_st_dn1152]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v18_stat_dn1152_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    call    muse_cb_print_v19_stats
    ret

; Set v19 EP Ring-1 loader state (called by muse_main after st_load_model_dir, before muse_cb_init)
; edi = ready (0|1), esi = ring_layers (0..60), rdx = ring_layer_mask (u64)
muse_cb_set_ep_ring_state:
%ifdef MS_SPX_TP4
    xor     eax, eax
    cmp     edi, 1
    sete    al
    mov     [cb_v19_ep_ring_ready], eax
    mov     [cb_v19_ep_ring_layers], esi
    mov     [cb_v19_ep_ring_layer_mask], rdx
%endif
    ret

; Print v19 EP Ring-1 dispatch & fallback counters (called on clean shutdown)
muse_cb_print_v19_stats:
    lea     rdi, [m_v19_st_hdr]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v19_stat_ring_router_disps]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_v19_st_fb]
    call    muse_print_str
%ifdef MS_SPX_TP4
    mov     rdi, [cb_v19_stat_ring_fallbacks]
%else
    xor     edi, edi
%endif
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    ret

; Strict unsigned decimal parser: rdi = NUL-terminated ASCII string
; Returns eax = value, edx = 1 if valid non-empty digits (<= 0x7FFFFFFF), else edx = 0.
cb_parse_u32:
    xor     eax, eax
    xor     edx, edx
    movzx   ecx, byte [rdi]
    test    ecx, ecx
    jz      .bad
.lp:
    movzx   ecx, byte [rdi]
    test    ecx, ecx
    jz      .ok
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .bad
    cmp     eax, 214748364
    ja      .bad
    imul    eax, eax, 10
    add     eax, ecx
    inc     rdi
    jmp     .lp
.ok:
    mov     edx, 1
    ret
.bad:
    xor     eax, eax
    xor     edx, edx
    ret

; Check /proc/self/environ for PLASM_CB_FP8_KV, PLASM_CB_4WG, and v9/v10 switches (zero-libc)
cb_parse_fp8_kv_env:
    push    rbx
    push    r12
    mov     dword [cb_fp8_kv_enabled], 0        ; default OFF until verified; flip after A/B
    mov     dword [cb_4wg_enabled], 1           ; default ON on TP4 (PLASM_CB_4WG=0 to disable)
    mov     dword [cb_df_top1_raw], 1           ; main 16fce6a default ON (PLASM_CB_DF_TOP1_RAW=0 restores softcap compare)
    mov     dword [cb_swadirect_en], 2          ; v10 default ON (0=v8, 1=v9 both, 2=swa9/tr, 3=swa9/core, 4=swa9/zero)
    mov     dword [cb_ck78_burst_en], 2         ; v10 default ON (0=v8, 1=v9 burst, 2=ck9/78/min)
    mov     dword [cb_moe_tk512_mode], 1        ; v9 default ON (1=GU+DN, 2=DN-only, 0=off)
    mov     dword [cb_d3_post_kg8_en], 1        ; v9 default ON
    mov     dword [cb_s4_opt_en], 2             ; v10/v11 default ON (0=v8, 1=v9 mp, 2=v10 late, 3=v12 b1_uncond, 4=v12 b1_skip)
    mov     dword [cb_fast_radix_cfg], 1        ; v9 default ON
    mov     dword [cb_ck79_min_en], 1           ; v10 default ON (0=v9 base, 1=ck9/79/min)
    mov     dword [cb_ck80_min_en], 1           ; v10 default ON (0=v9 base, 1=ck9/80/min)
    mov     dword [cb_ck82_min_en], 1           ; v10 default ON (0=v9 base, 1=ck9/82/min)
    mov     dword [cb_ck57_df9_en], 1           ; v11 default ON (0=v10 base, 1=df9/keep)
    mov     dword [cb_ck56_dyn9_en], 1          ; v11 default ON (0=v10 base, 1=dyn9/lean)
    mov     dword [cb_moe_gu_v11_mode], 1       ; v11 default 1 (0=v10, 1=cut1_epi, 2=cut2_hoist, 3=cut12_both)
    mov     dword [cb_moe_dn_v11_mode], 3       ; v11 default 3 (0=v10/1024, 1=cut3a/1024, 2=cut3b/1024, 3=cut4/1280, 4=cut34/1280)
    mov     dword [cb_ck77_gem9_mode], 0        ; v11/v13 default OFF (0=v10 base, 1=pk, 2=fastpk, 3=mask, 4=fast, 5=epi_fast)
    mov     dword [cb_v14_a1_mode], 0           ; v14 default OFF (0=v13, 1=d3_o_push_n64+ck78_recv_1wg)
    mov     dword [cb_v14_a2_mode], 0           ; v14 default OFF (0=v13, 1=ck79_1wg_no_ssq, 2=d3_post_push_n64+ck79_recv_1wg)
    mov     dword [cb_v14_e1_gu_mode], 0        ; v14 default OFF (0=v13, 1..4=E1 MXFP4 GU arms)
    mov     dword [cb_v14_e1_dn_mode], 0        ; v14 default OFF (0=v13, 1..5=E1 MXFP4 DN arms)
    mov     dword [cb_v14_d4_mode], 0           ; v14 default OFF (0=v13, 1=d4_fused, 2=d4_dropin)
    mov     dword [cb_v15_d1_mode], 0           ; v15 default OFF (0=v14, 1=D1 batched 5L draft ctx KV)
    mov     dword [cb_v15_qkv_wide_mode], 0     ; v15 default OFF (0=v14, 1=QKV wide.bin LDS=108544)
    mov     dword [cb_v15_sg_mode], 0           ; v15 default OFF (0=v14, 1=sg, 2=sg_pk, 3=best ck78_sg+ck79_sg_pk)
    mov     dword [cb_v16_ck80_combo_en], 0     ; v16 default OFF (0=v15 ck80_min, 1=ck80_combo.bin)
    mov     dword [cb_v16_atom_full_en], 0      ; v16 default OFF (0=v15 B1/CK64, 1=ATOM Q8 full attn)
    mov     dword [cb_v16_atom_min_kv], 0       ; v16 default 0 (forced-short GSM8K coverage when ATOM_FULL=1)
    mov     dword [cb_v16_atom_max_batch], 1    ; v16 default 1 (1..8)
    mov     dword [cb_v16_atom_kv_pages], 8192  ; v16 default 8192 = 16.00 GiB/GPU (only alloc when ATOM_FULL=1!)
    mov     dword [cb_v16_check_mode], 1        ; v16b default 1 = 1-Wave32 GPU->GTT check (0 = legacy BAR2 scan)
    mov     dword [cb_v16_timing_en], 0         ; v16b default 0 (1 = [V16_TIMING] CLOCK_MONOTONIC brackets)
    mov     dword [cb_v16_atom_swa_en], 0       ; v16c default OFF (0=v15 SWA9/TR, 1=ATOM SWA 2tg no-preload)
    mov     dword [cb_v16_atom_swa_max_batch], 1 ; v16c default 1 (v22: 1..64; set 8 for c=7, 16/64 for c=16/64)
    mov     dword [cb_v17_qkv_fuse_mode], 0     ; v17 default OFF (0=off, 1=SWA 46L only, 2=ALL 62L)
    mov     dword [cb_v17_ck79_tap_en], 0       ; v17 default OFF (0=off, 1=CK79 SG_PK+tap on 5 tap layers)
    mov     dword [cb_v18_qkv_v2_mode], 0       ; v18 default OFF (0=v17 q1, 1=qwrap, 2=qgate)
    mov     dword [cb_v18_dn_grid_mode], 0      ; v18 default OFF (0=dn3_1024/65536, 1152=dn3_1152/73728)
    mov     dword [cb_v19_ep_ring_mode], 0      ; v19 default OFF (0=off, 1=ring1 active, 2=128-exp same-layout control)
    mov     dword [cb_swa_radix_commit_first_cfg], 0 ; v20 opt-in default OFF (0=legacy, 1=commit-before-evict)
    mov     dword [cb_desc_vram_on], 0               ; v21 default OFF (v20 META_VRAM=1 remains sole owner; opt-in 1 w/ PR #97 cap)
    mov     dword [cb_p7s_swa_on], 0                 ; 28af64e opt-in on TP4 (default 0; PLASM_CB_P7S_SWA=1 to enable; L2-resident SWA prefers zero-barrier)
    mov     dword [cb_v21_main_highm_en], 0          ; v21 default OFF (0=exact v20, 1=469dc1d high-M GEMM/RS/AR4K/fused-SK/DF-sp16)
    mov     dword [cb_v21_p7s_bal_en], 0             ; v21 default OFF (0=keep S4/CK64, 1=P7S-BAL after S4 priority)
    mov     dword [cb_v21_p7m_merge_en], 0           ; v21 default OFF (0=base merge, 1=P7M parallel merge at n_splits>=16)
    mov     dword [cb_v21_k64_extend_en], 0          ; v21 default OFF (0=keep S3/CK64, 1=K64 LS2 extend full-attn prefill)
    mov     dword [cb_v21_swa_thresh768_en], 0       ; v21 default OFF (0=1536, 1=768 c=1 split-KV threshold without broadening SWA33)
    mov     dword [cb_ssq_slot], 0
    lea     rdi, [s_proc_environ]
    xor     esi, esi                            ; O_RDONLY
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    eax, eax
    js      .env_done
    mov     ebx, eax
    xor     r12d, r12d
.env_rd_lp:
    cmp     r12, 65534
    jae     .env_rd_done
    mov     edi, ebx
    lea     rsi, [cb_env_buf + r12]
    mov     edx, 65534
    sub     edx, r12d
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .env_rd_done
    add     r12, rax
    jmp     .env_rd_lp
.env_rd_done:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    test    r12, r12
    jle     .env_done
    lea     rdi, [cb_env_buf]
    mov     byte [rdi + r12], 0
    mov     byte [rdi + r12 + 1], 0
    xor     ecx, ecx
.env_scan:
    cmp     rcx, r12
    jge     .env_print
    lea     rsi, [rdi + rcx]
    lea     rdx, [s_env_fp8_kv]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_4wg
    mov     al, [rax]
    cmp     al, '1'
    jne     .env_chk0
    mov     dword [cb_fp8_kv_enabled], 1
    jmp     .env_next
.env_chk0:
    cmp     al, '0'
    jne     .env_next
    mov     dword [cb_fp8_kv_enabled], 0
    jmp     .env_next
.env_chk_4wg:
    lea     rdx, [s_env_4wg]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_swad
    mov     edx, 1
    cmp     byte [rax], '0'
    jne     .env_4wg_set
    xor     edx, edx
.env_4wg_set:
    mov     [cb_4wg_enabled], edx
    jmp     .env_next
.env_chk_swad:
    lea     rdx, [s_env_swadirect]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_ck78
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 4
    ja      .env_next
    mov     [cb_swadirect_en], edx
    jmp     .env_next
.env_chk_ck78:
    lea     rdx, [s_env_ck78_burst]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_moe_tk
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 2
    ja      .env_next
    mov     [cb_ck78_burst_en], edx
    jmp     .env_next
.env_chk_moe_tk:
    lea     rdx, [s_env_moe_tk512]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_d3_kg8
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 2
    ja      .env_next
    mov     [cb_moe_tk512_mode], edx
    jmp     .env_next
.env_chk_d3_kg8:
    lea     rdx, [s_env_d3_post_kg8]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_s4_opt
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    xor     edx, edx
    cmp     byte [rax], '0'
    je      .env_d3_kg8_set
    cmp     byte [rax], '1'
    jne     .env_next
    mov     edx, 1
.env_d3_kg8_set:
    mov     [cb_d3_post_kg8_en], edx
    jmp     .env_next
.env_chk_s4_opt:
    lea     rdx, [s_env_s4_opt]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_fast_radix
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 4
    ja      .env_next
    mov     [cb_s4_opt_en], edx
    jmp     .env_next
.env_chk_fast_radix:
    lea     rdx, [s_env_fast_radix]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_ck79_min
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    xor     edx, edx
    cmp     byte [rax], '0'
    je      .env_fast_radix_set
    cmp     byte [rax], '1'
    jne     .env_next
    mov     edx, 1
.env_fast_radix_set:
    mov     [cb_fast_radix_cfg], edx
    jmp     .env_next
.env_chk_ck79_min:
    lea     rdx, [s_env_ck79_min]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_ck80_min
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_ck79_min_en], edx
    jmp     .env_next
.env_chk_ck80_min:
    lea     rdx, [s_env_ck80_min]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_ck82_min
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_ck80_min_en], edx
    jmp     .env_next
.env_chk_ck82_min:
    lea     rdx, [s_env_ck82_min]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_ck57_df9
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_ck82_min_en], edx
    jmp     .env_next
.env_chk_ck57_df9:
    lea     rdx, [s_env_ck57_df9]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_ck56_dyn9
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_ck57_df9_en], edx
    jmp     .env_next
.env_chk_ck56_dyn9:
    lea     rdx, [s_env_ck56_dyn9]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_moe_gu_v11
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_ck56_dyn9_en], edx
    jmp     .env_next
.env_chk_moe_gu_v11:
    lea     rdx, [s_env_moe_gu_v11]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_moe_dn_v11
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 3
    ja      .env_next
    mov     [cb_moe_gu_v11_mode], edx
    jmp     .env_next
.env_chk_moe_dn_v11:
    lea     rdx, [s_env_moe_dn_v11]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_ck77_gem9
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 4
    ja      .env_next
    mov     [cb_moe_dn_v11_mode], edx
    jmp     .env_next
.env_chk_ck77_gem9:
    lea     rdx, [s_env_ck77_gem9]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v14_a1
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 5
    ja      .env_next
    mov     [cb_ck77_gem9_mode], edx
    jmp     .env_next
.env_chk_v14_a1:
    lea     rdx, [s_env_v14_a1]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v14_a2
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v14_a1_mode], edx
    jmp     .env_next
.env_chk_v14_a2:
    lea     rdx, [s_env_v14_a2]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v14_e1_gu
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 2
    ja      .env_next
    mov     [cb_v14_a2_mode], edx
    jmp     .env_next
.env_chk_v14_e1_gu:
    lea     rdx, [s_env_v14_e1_gu]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v14_e1_dn
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 4
    ja      .env_next
    mov     [cb_v14_e1_gu_mode], edx
    jmp     .env_next
.env_chk_v14_e1_dn:
    lea     rdx, [s_env_v14_e1_dn]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v14_d4
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 5
    ja      .env_next
    mov     [cb_v14_e1_dn_mode], edx
    jmp     .env_next
.env_chk_v14_d4:
    lea     rdx, [s_env_v14_d4]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v15_d1
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 2
    ja      .env_next
    mov     [cb_v14_d4_mode], edx
    jmp     .env_next
.env_chk_v15_d1:
    lea     rdx, [s_env_v15_d1]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v15_qkv_wide
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v15_d1_mode], edx
    jmp     .env_next
.env_chk_v15_qkv_wide:
    lea     rdx, [s_env_v15_qkv_wide]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v15_sg
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v15_qkv_wide_mode], edx
    jmp     .env_next
.env_chk_v15_sg:
    lea     rdx, [s_env_v15_sg]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_ck80
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 3
    ja      .env_next
    mov     [cb_v15_sg_mode], edx
    jmp     .env_next
.env_chk_v16_ck80:
    lea     rdx, [s_env_v16_ck80]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_atom
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v16_ck80_combo_en], edx
    jmp     .env_next
.env_chk_v16_atom:
    lea     rdx, [s_env_v16_atom]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_min_kv
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v16_atom_full_en], edx
    jmp     .env_next
.env_chk_v16_min_kv:
    lea     rdx, [s_env_v16_min_kv]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_max_b
    push    rdi
    push    rcx
    mov     rdi, rax
    call    cb_parse_u32
    pop     rcx
    pop     rdi
    test    edx, edx
    jz      .env_next
    cmp     eax, 1048576
    ja      .env_next
    mov     [cb_v16_atom_min_kv], eax
    jmp     .env_next
.env_chk_v16_max_b:
    lea     rdx, [s_env_v16_max_b]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_kv_pgs
    push    rdi
    push    rcx
    mov     rdi, rax
    call    cb_parse_u32
    pop     rcx
    pop     rdi
    test    edx, edx
    jz      .env_next
    cmp     eax, 1
    jb      .env_next
    cmp     eax, 8
    ja      .env_next
    mov     [cb_v16_atom_max_batch], eax
    jmp     .env_next
.env_chk_v16_kv_pgs:
    lea     rdx, [s_env_v16_kv_pgs]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_chk_mode
    push    rdi
    push    rcx
    mov     rdi, rax
    call    cb_parse_u32
    pop     rcx
    pop     rdi
    test    edx, edx
    jz      .env_next
    cmp     eax, 64
    jb      .env_next
    cmp     eax, 32768
    ja      .env_next
    mov     [cb_v16_atom_kv_pages], eax
    jmp     .env_next
.env_chk_v16_chk_mode:
    lea     rdx, [s_env_v16_chk_mode]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_timing
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v16_check_mode], edx
    jmp     .env_next
.env_chk_v16_timing:
    lea     rdx, [s_env_v16_timing]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_atom_swa
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v16_timing_en], edx
    jmp     .env_next
.env_chk_v16_atom_swa:
    lea     rdx, [s_env_v16_atom_swa]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v16_swa_maxb
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v16_atom_swa_en], edx
    jmp     .env_next
.env_chk_v16_swa_maxb:
    lea     rdx, [s_env_v16_swa_maxb]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v22_swa_1tg
    push    rdi
    push    rcx
    mov     rdi, rax
    call    cb_parse_u32
    pop     rcx
    pop     rdi
    test    edx, edx
    jz      .env_next
    cmp     eax, 1
    jb      .env_next
    cmp     eax, 64                 ; v22: SWA cap 64 (ATOM_V16_SWA_MAX_BATCH)
    ja      .env_next
    mov     [cb_v16_atom_swa_max_batch], eax
    jmp     .env_next
.env_chk_v22_swa_1tg:
%ifdef MS_SPX_TP4
    lea     rdx, [s_env_v22_swa_1tg]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v22_ck80_maxm
    push    rdi
    push    rcx
    mov     rdi, rax
    call    cb_parse_u32
    pop     rcx
    pop     rdi
    test    edx, edx
    jz      .env_next
    cmp     eax, 64                 ; 0 = off, 1..64 = min batch for 1tg
    ja      .env_next
    mov     [cb_v22_swa_1tg_min_b], eax
    jmp     .env_next
.env_chk_v22_ck80_maxm:
    lea     rdx, [s_env_v22_ck80_maxm]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v17_qkv_fuse
    push    rdi
    push    rcx
    mov     rdi, rax
    call    cb_parse_u32
    pop     rcx
    pop     rdi
    test    edx, edx
    jz      .env_next
    test    eax, eax                ; 0 = off (v21 rule)
    jz      .v22_ck80_set
    cmp     eax, 65                 ; 65..512 accepted; else ignored
    jb      .env_next
    cmp     eax, 512
    ja      .env_next
.v22_ck80_set:
    mov     [cb_v22_ck80_maxm], eax
    jmp     .env_next
%endif
.env_chk_v17_qkv_fuse:
    lea     rdx, [s_env_v17_qkv_fuse]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v17_ck79_tap
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 2
    ja      .env_next
    mov     [cb_v17_qkv_fuse_mode], edx
    jmp     .env_next
.env_chk_v17_ck79_tap:
    lea     rdx, [s_env_v17_ck79_tap]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v18_qkv_v2
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_next
    mov     [cb_v17_ck79_tap_en], edx
    jmp     .env_next
.env_chk_v18_qkv_v2:
    lea     rdx, [s_env_v18_qkv_v2]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v18_dn_grid
    cmp     byte [rax], 0
    je      .env_next
    cmp     byte [rax + 1], 0
    jne     .env_next
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 2
    ja      .env_next
    mov     [cb_v18_qkv_v2_mode], edx
    jmp     .env_next
.env_chk_v18_dn_grid:
    lea     rdx, [s_env_v18_dn_grid]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v19_ep_ring
    push    rdi
    push    rcx
    mov     rdi, rax
    call    cb_parse_u32
    pop     rcx
    pop     rdi
    test    edx, edx
    jz      .env_next
    test    eax, eax
    jz      .env_v18_dn_grid_ok
    cmp     eax, 1152
    jne     .env_next
.env_v18_dn_grid_ok:
    mov     [cb_v18_dn_grid_mode], eax
    jmp     .env_next
.env_chk_v19_ep_ring:
    lea     rdx, [s_env_v19_ep_ring]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_swa_rcf
    cmp     byte [rax], 0
    je      .env_v19_ring_bad
    cmp     byte [rax + 1], 0
    jne     .env_v19_ring_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 2
    ja      .env_v19_ring_bad
    mov     [cb_v19_ep_ring_mode], edx
    jmp     .env_next
.env_v19_ring_bad:
    mov     dword [cb_v19_ep_ring_mode], 0
    jmp     .env_next
.env_chk_swa_rcf:
    lea     rdx, [s_env_swa_rcf]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_desc_vram
    cmp     byte [rax], 0
    je      .env_swa_rcf_bad
    cmp     byte [rax + 1], 0
    jne     .env_swa_rcf_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_swa_rcf_bad
    mov     [cb_swa_radix_commit_first_cfg], edx
    jmp     .env_next
.env_swa_rcf_bad:
    mov     dword [cb_swa_radix_commit_first_cfg], 0
    jmp     .env_next
.env_chk_desc_vram:
    lea     rdx, [s_env_desc_vram]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_p7s_swa
    cmp     byte [rax], 0
    je      .env_desc_vram_bad
    cmp     byte [rax + 1], 0
    jne     .env_desc_vram_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_desc_vram_bad
    mov     [cb_desc_vram_on], edx
    jmp     .env_next
.env_desc_vram_bad:
    mov     dword [cb_desc_vram_on], 0
    jmp     .env_next
.env_chk_p7s_swa:
    lea     rdx, [s_env_p7s_swa]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_df_raw
    cmp     byte [rax], 0
    je      .env_p7s_swa_bad
    cmp     byte [rax + 1], 0
    jne     .env_p7s_swa_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_p7s_swa_bad
    mov     [cb_p7s_swa_on], edx
    jmp     .env_next
.env_p7s_swa_bad:
    mov     dword [cb_p7s_swa_on], 0
    jmp     .env_next
.env_chk_df_raw:                            ; main 16fce6a: PLASM_CB_DF_TOP1_RAW=0 -> 0, any other value -> 1
    lea     rdx, [s_env_df_top1_raw]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v21_highm
    xor     edx, edx
    cmp     byte [rax], '0'
    je      .env_df_raw_set
    mov     edx, 1
.env_df_raw_set:
    mov     [cb_df_top1_raw], edx
    jmp     .env_next
.env_chk_v21_highm:
    lea     rdx, [s_env_v21_highm]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v21_p7s
    cmp     byte [rax], 0
    je      .env_v21_highm_bad
    cmp     byte [rax + 1], 0
    jne     .env_v21_highm_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_v21_highm_bad
    mov     [cb_v21_main_highm_en], edx
    jmp     .env_next
.env_v21_highm_bad:
    mov     dword [cb_v21_main_highm_en], 0
    jmp     .env_next
.env_chk_v21_p7s:
    lea     rdx, [s_env_v21_p7s]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v21_p7m
    cmp     byte [rax], 0
    je      .env_v21_p7s_bad
    cmp     byte [rax + 1], 0
    jne     .env_v21_p7s_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_v21_p7s_bad
    mov     [cb_v21_p7s_bal_en], edx
    jmp     .env_next
.env_v21_p7s_bad:
    mov     dword [cb_v21_p7s_bal_en], 0
    jmp     .env_next
.env_chk_v21_p7m:
    lea     rdx, [s_env_v21_p7m]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v21_k64
    cmp     byte [rax], 0
    je      .env_v21_p7m_bad
    cmp     byte [rax + 1], 0
    jne     .env_v21_p7m_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_v21_p7m_bad
    mov     [cb_v21_p7m_merge_en], edx
    jmp     .env_next
.env_v21_p7m_bad:
    mov     dword [cb_v21_p7m_merge_en], 0
    jmp     .env_next
.env_chk_v21_k64:
    lea     rdx, [s_env_v21_k64]
    call    cb_env_match
    test    rax, rax
    jz      .env_chk_v21_thr768
    cmp     byte [rax], 0
    je      .env_v21_k64_bad
    cmp     byte [rax + 1], 0
    jne     .env_v21_k64_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_v21_k64_bad
    mov     [cb_v21_k64_extend_en], edx
    jmp     .env_next
.env_v21_k64_bad:
    mov     dword [cb_v21_k64_extend_en], 0
    jmp     .env_next
.env_chk_v21_thr768:
    lea     rdx, [s_env_v21_thr768]
    call    cb_env_match
    test    rax, rax
    jz      .env_next
    cmp     byte [rax], 0
    je      .env_v21_thr768_bad
    cmp     byte [rax + 1], 0
    jne     .env_v21_thr768_bad
    movzx   edx, byte [rax]
    sub     edx, '0'
    cmp     edx, 1
    ja      .env_v21_thr768_bad
    mov     [cb_v21_swa_thresh768_en], edx
    jmp     .env_next
.env_v21_thr768_bad:
    mov     dword [cb_v21_swa_thresh768_en], 0
.env_next:
    cmp     rcx, r12
    jge     .env_print
    cmp     byte [rdi + rcx], 0
    je      .env_adv
    inc     rcx
    jmp     .env_next
.env_adv:
    inc     rcx
    jmp     .env_scan
.env_print:
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .env_done
    mov     edi, 2
    lea     rsi, [m_fp8_kv_on]
    mov     edx, (m_fp8_kv_on_end - m_fp8_kv_on)
    mov     eax, SYS_write
    syscall
.env_done:
    pop     r12
    pop     rbx
    ret

; ============================================================================
; i32 muse_cb_init(void) -> eax = 0 or < 0 (idempotent)
; ============================================================================
muse_cb_init:
    cmp     dword [cb_inited], 0
    je      .do_init
    xor     eax, eax
    ret
.do_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    call    cb_parse_fp8_kv_env
%ifdef MS_SPX_TP4
    ; Default to OCP FP8 E4M3 KV on 4x gfx1250 SPX (827,392 full / 65,536 SWA in 131.75 GiB/GPU)
    mov     dword [cb_fp8_kv_enabled], 1
%endif
%if CB_KV_FULL_PAGES > 262144
    cmp     dword [cb_fp8_kv_enabled], 0
    jne     .kv_fp8_guard_ok
    mov     eax, -22
    jmp     .fail
.kv_fp8_guard_ok:
%endif

    ; 1. Load all kernels
    xor     ebx, ebx
.ld_k:
    cmp     ebx, CK_COUNT
    jge     .alloc_shared
    mov     edi, ebx
    call    cb_load_kern_one
    test    eax, eax
    js      .fail
    inc     ebx
    jmp     .ld_k

.alloc_shared:
    ; 2. Coherent GTT: barrier flags (4 KiB), argmax vals+ids (64 KiB), shared meta (512 KiB)
    mov     rdi, 4096
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail_oom
    mov     [cb_barrier_flags], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, 512
    rep     stosq
    mov     dword [cb_barrier_step], 0

    mov     rdi, 131072
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail_oom
    mov     [cb_argmax_vals], rax
    add     rax, 65536
    mov     [cb_argmax_ids], rax

    mov     rdi, CB_SM_SIZE
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail_oom
    mov     [cb_shared_meta], rax

    ; Upload g_ep_remap_host (62 * 256 = 15872 B) if present
    mov     qword [cb_ep_remap_gpu], 0
    mov     rsi, [g_ep_remap_host]
    test    rsi, rsi
    jz      .alloc_gpus
    mov     rdi, 16384
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .fail_oom
    mov     [cb_ep_remap_gpu], rax
    mov     rdi, rax
    mov     rsi, [g_ep_remap_host]
    mov     ecx, (MS_N_LAYER * 256) / 8
    rep     movsq
    sfence

.alloc_gpus:
%ifdef MS_SPX_TP4
    ; Allocate ONE shared 64B sticky P2P health/abort block on rank 0 VRAM (init 0 ONCE, NEVER reset in flight!)
    mov     qword [cb_v14_health], 0
    mov     eax, [cb_v14_a1_mode]
    or      eax, [cb_v14_a2_mode]
    test    eax, eax
    jz      .v14_health_skip
    xor     edi, edi                            ; rank 0 VRAM mapped P2P to all ranks 0..3
    mov     rsi, 4096
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    mov     [cb_v14_health], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, 512                            ; zero full 4 KiB page (sticky abort_word at +0)
    rep     stosq
    sfence
.v14_health_skip:
%endif
    ; 3. Per-GPU P2P slabs + Paged KV pool + DFlash2 rings + Workspace slab + kernargs
    xor     ebx, ebx
.gpu_lp:
    cmp     ebx, [g_n_gpus]
    jge     .init_ok

    ; P2P slabs A & B (64 MiB each, covers M=4096 TP4 / M=2048 TP8)
    mov     edi, ebx
    mov     rsi, (64 * 1024 * 1024)
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_p2p_a]
    mov     [rdx + rbx*8], rax

    mov     edi, ebx
    mov     rsi, (64 * 1024 * 1024)
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_p2p_b]
    mov     [rdx + rbx*8], rax

    ; 3-Slot Lamport RS & AG P2P Inboxes (192 MiB TP4 / 96 MiB TP8, pre-filled with 0x8000 sentinel!)
    mov     edi, ebx
%ifdef MS_SPX_TP4
    mov     rsi, (192 * 1024 * 1024)
%else
    mov     rsi, (96 * 1024 * 1024)
%endif
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_lamp_rs]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rax, 0x8000800080008000
%ifdef MS_SPX_TP4
    mov     rcx, (192 * 1024 * 1024) / 8
%else
    mov     rcx, (96 * 1024 * 1024) / 8
%endif
    rep     stosq

    mov     edi, ebx
%ifdef MS_SPX_TP4
    mov     rsi, (192 * 1024 * 1024)
%else
    mov     rsi, (96 * 1024 * 1024)
%endif
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_lamp_ag]
    mov     [rdx + rbx*8], rax
    mov     rdi, rax
    mov     rax, 0x8000800080008000
%ifdef MS_SPX_TP4
    mov     rcx, (192 * 1024 * 1024) / 8
%else
    mov     rcx, (96 * 1024 * 1024) / 8
%endif
    rep     stosq
    sfence

    ; Paged KV pool (split FULL/SWA layout; exact 131.75 GiB/GPU on TP4 FP8)
    mov     qword [cb_kv_scale_base + rbx*8], 0
    mov     rsi, CB_KV_BF16_TOTAL_B
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .kv_alloc_go
    mov     rsi, CB_KV_FP8_TOTAL_B
.kv_alloc_go:
    mov     edi, ebx
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_kv_base]
    mov     [rdx + rbx*8], rax

    cmp     dword [cb_fp8_kv_enabled], 0
    je      .kv_scale_done
    mov     edi, ebx
    mov     rsi, CB_KV_FP8_SC_TOTAL_B
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_kv_scale_base]
    mov     [rdx + rbx*8], rax
.kv_scale_done:

    ; DFlash2 per-request KV rings: 5 layers * 2 (K+V) * 64 reqs * CB_DF_RING_STRIDE
    mov     qword [cb_df_kv_base + rbx*8], 0
    cmp     qword [g_dflash2_dir], 0
    je      .ws_alloc
    mov     edi, ebx
    mov     rsi, (DF_N_LAYER * 2 * CB_MAX_REQS * CB_DF_RING_STRIDE)
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_df_kv_base]
    mov     [rdx + rbx*8], rax

.ws_alloc:
    ; Single contiguous workspace slab per GPU (3072 MiB TP4 / 1536 MiB TP8)
    mov     edi, ebx
%ifdef MS_SPX_TP4
    mov     rsi, (3072 * 1024 * 1024)
%else
    mov     rsi, (1536 * 1024 * 1024)
%endif
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    mov     r12, rax

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    %macro CB_SLICE 2
        mov     [rbp + CbGpuWs.%1], r12
        add     r12, (%2)
    %endmacro
%ifdef MS_SPX_TP4
    ; Exact M=4096, CB_MAX_TILES=2112 TP4 workspace layout (~2560 MiB <= 3072 MiB!)
    CB_SLICE x_hidden,       (128 * 1024 * 1024)
    CB_SLICE x_norm,         (128 * 1024 * 1024)
    CB_SLICE x_bf16,         ( 64 * 1024 * 1024)
    CB_SLICE qkvg_out,       ( 72 * 1024 * 1024)
    CB_SLICE q_rot,          ( 32 * 1024 * 1024)
    CB_SLICE attn_gate,      ( 32 * 1024 * 1024)
    CB_SLICE attn_out_bf16,  ( 16 * 1024 * 1024)
    CB_SLICE rtr_preexp_out, ( 20 * 1024 * 1024)
    CB_SLICE router_logits,  (  4 * 1024 * 1024)
    CB_SLICE topk_ids,       (128 * 1024)
    CB_SLICE topk_weights,   (128 * 1024)
    CB_SLICE moe_pre,        ( 64 * 1024 * 1024)
    CB_SLICE moe_pre_q4,     (  8 * 1024 * 1024)
    CB_SLICE moe_pre_sc,     (  1 * 1024 * 1024)
    CB_SLICE moe_pre_bf16,   ( 32 * 1024 * 1024)
    CB_SLICE tile_local_e,   ( 16 * 1024)
    CB_SLICE tile_tok_ids,   (256 * 1024)
    CB_SLICE tok_tile_slot,  (128 * 1024)
    CB_SLICE meta,           (  4 * 1024)
    CB_SLICE tile_a_q4,      ( 72 * 1024 * 1024)
    CB_SLICE tile_a_sc,      (  6 * 1024 * 1024)
    CB_SLICE tile_mid_q4,    ( 72 * 1024 * 1024)
    CB_SLICE tile_mid_sc,    (  6 * 1024 * 1024)
    CB_SLICE tile_a_bf16,    (272 * 1024 * 1024)
    CB_SLICE tile_mid_bf16,  (272 * 1024 * 1024)
    CB_SLICE tile_dn_f32,    (544 * 1024 * 1024)
    CB_SLICE taps_bf16,      (320 * 1024 * 1024)
    CB_SLICE logits,         (208 * 1024 * 1024)
    CB_SLICE df_ctx_taps,    ( 80 * 1024 * 1024)
    CB_SLICE df_conv_dyn,    (  4 * 1024 * 1024)
    CB_SLICE df_qkv_out,     ( 16 * 1024 * 1024)
    CB_SLICE df_q,           (  4 * 1024 * 1024)
    CB_SLICE df_k_blk,       (512 * 1024)
    CB_SLICE df_v_blk,       (512 * 1024)
    CB_SLICE df_gate,        ( 14 * 1024 * 1024)
    CB_SLICE df_up,          ( 14 * 1024 * 1024)
    CB_SLICE df_swiglu_bf16, (  7 * 1024 * 1024)
    CB_SLICE sk_partials,    (128 * 1024 * 1024)
    CB_SLICE sk_tile_done,   ( 64 * 1024)
    CB_SLICE ssq_scratch,    (  8 * 1024)
%else
    CB_SLICE x_hidden,       (64 * 1024 * 1024)
    CB_SLICE x_norm,         (64 * 1024 * 1024)
    CB_SLICE x_bf16,         (32 * 1024 * 1024)
    CB_SLICE qkvg_out,       (18 * 1024 * 1024)
    CB_SLICE q_rot,          ( 8 * 1024 * 1024)
    CB_SLICE attn_gate,      ( 8 * 1024 * 1024)
    CB_SLICE attn_out_bf16,  ( 4 * 1024 * 1024)
    CB_SLICE rtr_preexp_out, ( 6 * 1024 * 1024)
    CB_SLICE router_logits,  ( 2 * 1024 * 1024)
    CB_SLICE topk_ids,       (128 * 1024)
    CB_SLICE topk_weights,   (128 * 1024)
    CB_SLICE moe_pre,        (32 * 1024 * 1024)
    CB_SLICE moe_pre_q4,     ( 4 * 1024 * 1024)
    CB_SLICE moe_pre_sc,     (512 * 1024)
    CB_SLICE moe_pre_bf16,   (16 * 1024 * 1024)
    CB_SLICE tile_local_e,   (16 * 1024)
    CB_SLICE tile_tok_ids,   (128 * 1024)
    CB_SLICE tok_tile_slot,  (128 * 1024)
    CB_SLICE meta,           ( 4 * 1024)
    CB_SLICE tile_a_q4,      (36 * 1024 * 1024)
    CB_SLICE tile_a_sc,      ( 4 * 1024 * 1024)
    CB_SLICE tile_mid_q4,    (36 * 1024 * 1024)
    CB_SLICE tile_mid_sc,    ( 4 * 1024 * 1024)
    CB_SLICE tile_a_bf16,    (144 * 1024 * 1024)
    CB_SLICE tile_mid_bf16,  (144 * 1024 * 1024)
    CB_SLICE tile_dn_f32,    (288 * 1024 * 1024)
    CB_SLICE taps_bf16,      (160 * 1024 * 1024)
    CB_SLICE logits,         (208 * 1024 * 1024)
    CB_SLICE df_ctx_taps,    (20 * 1024 * 1024)
    CB_SLICE df_conv_dyn,    ( 8 * 1024 * 1024)
    CB_SLICE df_qkv_out,     ( 6 * 1024 * 1024)
    CB_SLICE df_q,           ( 4 * 1024 * 1024)
    CB_SLICE df_k_blk,       (512 * 1024)
    CB_SLICE df_v_blk,       (512 * 1024)
    CB_SLICE df_gate,        (14 * 1024 * 1024)
    CB_SLICE df_up,          (14 * 1024 * 1024)
    CB_SLICE df_swiglu_bf16, ( 8 * 1024 * 1024)
    CB_SLICE sk_partials,    (64 * 1024 * 1024)
    CB_SLICE sk_tile_done,   (64 * 1024)
    CB_SLICE ssq_scratch,    ( 8 * 1024)
%endif
    %unmacro CB_SLICE 2

    ; Zero self-resetting sk_tile_done[16384] once at init (CPU-mapped VRAM)
    mov     rdi, [rbp + CbGpuWs.sk_tile_done]
    xor     eax, eax
    mov     ecx, (64 * 1024 / 8)
    rep stosq

    ; Init 3-slot 4-WG L2 Lamport ssq_scratch[2048] to 0x80000000 (-0.0f sentinel)
    mov     rdi, [rbp + CbGpuWs.ssq_scratch]
    mov     eax, 0x80000000
    mov     ecx, (8 * 1024 / 4)
    rep stosd

    ; Local VRAM kernarg ring (8 MiB — GPU L2/K-cache hits at 15.2 TB/s vs slow PCIe GTT!)
    mov     edi, ebx
    mov     rsi, CB_KA_POOL_SZ
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    mov     [rbp + CbGpuWs.kernargs], rax
    mov     qword [rbp + CbGpuWs.ka_cursor], 0

%ifdef MS_SPX_TP4
    ; Allocate 1 MiB/GPU BAR descriptor slab ONLY when PLASM_CB_DESC_VRAM=1 and PLASM_META_VRAM=0 (0 B otherwise!)
    lea     rdx, [cb_desc_vram]
    mov     qword [rdx + rbx*8], 0
    cmp     dword [cb_desc_vram_on], 0
    je      .init_no_desc_vram
%ifdef CB_META_VRAM
    cmp     dword [cb_meta_vram], 0
    jne     .init_no_desc_vram
%endif
    mov     edi, ebx
    mov     rsi, CB_DESC_VRAM_SIZE
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .fail_oom
    lea     rdx, [cb_desc_vram]
    mov     [rdx + rbx*8], rax
.init_no_desc_vram:
%endif

    inc     ebx
    jmp     .gpu_lp

.init_ok:
%ifdef MS_SPX_TP4
    mov     dword [cb_v15_sg_ready], 0
    cmp     dword [cb_v15_sg_mode], 0
    je      .sg_init_skip
    cmp     dword [g_n_gpus], 4
    jne     .sg_init_skip
    call    cb_v15_sg_ensure_tables
    test    eax, eax
    js      .fail
.sg_init_skip:
    mov     dword [cb_v16_atom_ready], 0
    mov     dword [cb_v16_atom_full_act], 0
    mov     dword [cb_v16_atom_any_slot_act], 0
    mov     dword [cb_v16_atom_sticky_off], 0
    mov     dword [cb_v16_atom_chk_tag], 0
    mov     dword [cb_v16_atom_chk_enq], 0
    mov     qword [cb_v16_atom_chk_gtt], 0
    mov     qword [cb_v16_stat_atom_disps], 0
    mov     qword [cb_v16_stat_atom_repacks], 0
    mov     qword [cb_v16_stat_atom_fallbacks], 0
    mov     qword [cb_v16_stat_ck80_disps], 0
    mov     qword [cb_v16_t_steps], 0
    mov     qword [cb_v16_t_plan_ns], 0
    mov     qword [cb_v16_t_copy_ns], 0
    mov     qword [cb_v16_t_fill_ns], 0
    mov     qword [cb_v16_t_chk_ns], 0
    cmp     dword [cb_v16_atom_full_en], 0
    je      .v16_atom_skip
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .v16_atom_skip
    cmp     dword [g_n_gpus], 4
    jne     .v16_atom_skip
    call    cb_v16_atom_init
    test    eax, eax
    js      .fail
.v16_atom_skip:
    mov     dword [cb_v16_atom_swa_ready], 0
    mov     dword [cb_v16_atom_swa_act], 0
    mov     dword [cb_v16_atom_swa_any_slot_act], 0
    mov     dword [cb_v16_atom_swa_sticky_off], 0
    mov     qword [cb_v16_stat_swa_disps], 0
%ifdef MS_SPX_TP4
    mov     qword [cb_v22_stat_swa_1tg_disps], 0
    mov     qword [cb_v22_stat_ck80_hi], 0
%endif
    mov     qword [cb_v16_stat_swa_seeds], 0
    mov     qword [cb_v16_stat_swa_fallbacks], 0
    cmp     dword [cb_v16_atom_swa_en], 0
    je      .v16_swa_skip
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .v16_swa_skip
    cmp     dword [g_n_gpus], 4
    jne     .v16_swa_skip
    call    cb_v16_atom_swa_init
    test    eax, eax
    js      .fail
.v16_swa_skip:
    mov     dword [cb_v17_head_done_ready], 0
    mov     dword [cb_v17_qkv_fuse_act], 0
    mov     dword [cb_v17_ck79_tap_act], 0
    mov     dword [cb_v17_ck79_tap_used], 0
    mov     qword [cb_v17_stat_qkv_swa_disps], 0
    mov     qword [cb_v17_stat_qkv_full_disps], 0
    mov     qword [cb_v17_stat_ck79_tap_disps], 0
    mov     dword [cb_v18_qkv_v2_act], 0
    mov     dword [cb_v18_dn_grid_act], 0
    mov     dword [cb_v19_ep_ring_act], 0
    mov     qword [cb_v18_stat_qkv_qwrap_disps], 0
    mov     qword [cb_v18_stat_qkv_qgate_disps], 0
    mov     qword [cb_v18_stat_dn1152_disps], 0
    mov     dword [cb_v19_ep_ring_act], 0
    mov     qword [cb_v19_stat_ring_router_disps], 0
    mov     qword [cb_v19_stat_ring_fallbacks], 0
    xor     eax, eax
    mov     [cb_v17_head_done + 0], rax
    mov     [cb_v17_head_done + 8], rax
    mov     [cb_v17_head_done + 16], rax
    mov     [cb_v17_head_done + 24], rax
    cmp     dword [cb_v17_qkv_fuse_mode], 0
    je      .v17_hd_skip
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .v17_hd_skip
    cmp     dword [g_n_gpus], 4
    jne     .v17_hd_skip
    call    cb_v17_head_done_init
    test    eax, eax
    js      .fail
.v17_hd_skip:
%endif
    mov     dword [cb_inited], 1
    lea     rdi, [m_cb_init_ok]
    call    muse_print_str
    call    cb_print_v9_cfg
    xor     eax, eax
    jmp     .ret

.fail_oom:
    mov     rax, -12
.fail:
    push    rax
    lea     rdi, [m_cb_init_err]
    call    muse_print_str
    pop     rax
    push    rax
    movsxd  rdi, eax
    neg     rdi
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    pop     rax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef MS_SPX_TP4
; ============================================================================
; cb_v15_sg_ensure_tables() -> eax = 0 or < 0
; Allocates 64KiB-aligned 8,126,464 B (62L x 2 gates x 65,536 B = 7.75 MiB) per
; GPU on TP4 and dispatches k_v15_static_gate_init.bin (496 dispatches total =
; 4 GPUs x 62L x 2 gates, inv_temp = MS_INV_RES_TEMP_F32 = 0x40555555) followed
; by a single kfd_mgpu_sync_all(). Idempotent once cb_v15_sg_ready == 1.
; ============================================================================
cb_v15_sg_ensure_tables:
    cmp     dword [cb_v15_sg_ready], 0
    je      .do_sg
    xor     eax, eax
    ret
.do_sg:
    cmp     dword [g_n_gpus], 4
    je      .sg_tp4
    xor     eax, eax
    ret
.sg_tp4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8

    ; 1. Allocate 62 * 2 * 65536 + 65536 = 8,192,000 B VRAM per GPU and 64KiB-align base
    xor     ebx, ebx
.sg_alloc_lp:
    cmp     ebx, 4
    jge     .sg_enq_start
    mov     edi, ebx
    mov     rsi, (MS_N_LAYER * 2 * 65536 + 65536)
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .sg_oom
    add     rax, 65535
    and     rax, ~65535
    mov     [cb_v15_sg_tbl + rbx*8], rax
    inc     ebx
    jmp     .sg_alloc_lp

.sg_enq_start:
    call    cb_reset_ka
    xor     ebx, ebx
.sg_g_lp:
    cmp     ebx, 4
    jge     .sg_sync
    mov     edi, ebx
    mov     esi, CK_V15_STATIC_GATE_INIT
    call    cb_get_kern
    mov     r14, rax                ; r14 = k_v15_static_gate_init code VA
    mov     r12, [cb_v15_sg_tbl + rbx*8] ; r12 = 64KiB-aligned table base for GPU g
    xor     r13d, r13d              ; il = 0..61
.sg_l_lp:
    cmp     r13d, MS_N_LAYER
    jge     .sg_next_g
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax                ; r15 = MuseLayer*

    ; Gate 0: attn res_gate_attn -> table[il * 2 + 0]
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, r13
    shl     rdx, 17                 ; il * 2 * 65536
    add     rdx, r12
    mov     [rax + 0x00], rdx       ; table_out
    mov     rdx, [r15 + MuseLayer.res_gate_attn]
    mov     [rax + 0x08], rdx       ; gate_w_bf16
    mov     dword [rax + 0x10], MS_INV_RES_TEMP_F32
    mov     dword [rax + 0x14], 0
    mov     qword [rax + 0x18], 0
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     ecx, (4 * 256)          ; 4 WGs x 256 threads
    mov     r8d, 256
    xor     r9d, r9d                ; LDS = 0
    call    kfd_mgpu_enqueue

    ; Gate 1: ffn res_gate_ffn -> table[il * 2 + 1]
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, r13
    shl     rdx, 17                 ; il * 2 * 65536
    add     rdx, 65536              ; + 65536 (FFN gate slot)
    add     rdx, r12
    mov     [rax + 0x00], rdx       ; table_out
    mov     rdx, [r15 + MuseLayer.res_gate_ffn]
    mov     [rax + 0x08], rdx       ; gate_w_bf16
    mov     dword [rax + 0x10], MS_INV_RES_TEMP_F32
    mov     dword [rax + 0x14], 0
    mov     qword [rax + 0x18], 0
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     ecx, (4 * 256)          ; 4 WGs x 256 threads
    mov     r8d, 256
    xor     r9d, r9d                ; LDS = 0
    call    kfd_mgpu_enqueue

    inc     r13d
    jmp     .sg_l_lp
.sg_next_g:
    inc     ebx
    jmp     .sg_g_lp

.sg_sync:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .sg_wait_err
    call    cb_reset_ka
    mov     dword [cb_v15_sg_ready], 1
    xor     eax, eax
    jmp     .sg_done
.sg_wait_err:
    mov     rax, KFD_ERR_WAIT_TIMEOUT
    jmp     .sg_done
.sg_oom:
    mov     rax, -12
.sg_done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; v16 ATOM Q8 Init, Step Planner, Radix Repack, Slot Lifecycle, Status Check
; (Allocated ONLY when PLASM_V16_ATOM_FULL=1 && PLASM_CB_FP8_KV=1 && g_n_gpus==4;
;  0 bytes allocated and O(1) no-op when PLASM_V16_ATOM_FULL=0!)
; ============================================================================

cb_v16_atom_init:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    and     rsp, -16
    sub     rsp, 32                 ; [rsp+0]=fd, [rsp+8]=file_sz, [rsp+16]=co_alloc_sz, [rsp+24]=rd_rem

    ; 1. Open pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_ps.co (serving/build/ -> build/)
    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir1]
    call    cb_strcat
    mov     rdi, rax
    lea     rsi, [kn_v16_atom_q8_co]
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .co_opened

    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir2]
    call    cb_strcat
    mov     rdi, rax
    lea     rsi, [kn_v16_atom_q8_co]
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    js      .co_err_open

.co_opened:
    mov     [rsp + 0], rax
    mov     rdi, rax
    lea     rsi, [cb_stat_buf]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .co_err_close
    mov     r13, [cb_stat_buf + STAT_ST_SIZE_OFF]
    cmp     r13, 64
    jb      .co_err_close
    cmp     r13, CB_V16_ATOM_CO_MAX_SZ
    ja      .co_err_close
    mov     [rsp + 8], r13

    ; Read .co into cb_v16_co_buf
    lea     rbx, [cb_v16_co_buf]
    mov     [rsp + 24], r13
.co_rd_lp:
    mov     rdx, [rsp + 24]
    test    rdx, rdx
    jz      .co_rd_done
    mov     rdi, [rsp + 0]
    mov     rsi, rbx
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .co_err_close
    add     rbx, rax
    sub     [rsp + 24], rax
    jmp     .co_rd_lp
.co_rd_done:
    mov     rdi, [rsp + 0]
    mov     eax, SYS_close
    syscall

    ; 2. Parse & validate ELF64 + AMDHSA kernel descriptor
    lea     rdi, [cb_v16_co_buf]
    mov     rsi, [rsp + 8]
    lea     rdx, [cb_v16_co_info]
    call    atom_v16_co_parse
    test    eax, eax
    jz      .co_err_bad

    ; co_alloc_sz = (info.mem_extent + 4096 + 4095) & ~4095
    mov     rax, [cb_v16_co_info + 0x148]
    add     rax, 4096 + 4095
    and     rax, ~4095
    mov     [rsp + 16], rax

    ; 3. Allocate & map .co + ATOM KV pool + ATOM WS on all 4 GPUs
    xor     ebx, ebx
.gpu_lp:
    cmp     ebx, 4
    jge     .alloc_bt

    ; 3a. Executable .co VRAM allocation & PT_LOAD map
    mov     edi, ebx
    mov     rsi, [rsp + 16]
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err_oom
    mov     r12, rax

    lea     rdi, [cb_v16_co_buf]
    mov     rsi, [rsp + 8]
    lea     rdx, [cb_v16_co_info]
    mov     rcx, r12
    mov     r8, [rsp + 16]
    call    atom_v16_co_map
    test    eax, eax
    jz      .co_err_bad
    mov     rax, [cb_v16_co_info + 0x150] ; kd_vaddr = 0x540
    add     rax, r12
    mov     [cb_v16_atom_q8_desc_va + rbx*8], rax

    ; 3b. ATOM 16-full-layer 256-tok KV pool: 16 * kv_pages * 131072 B (16.00 GiB/GPU default)
    mov     esi, [cb_v16_atom_kv_pages]
    shl     rsi, 21                 ; * 16 * 131072 = << 21 (2 MiB per pool page)
    mov     edi, ebx
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err_oom
    mov     [cb_v16_atom_kv_base + rbx*8], rax

    ; 3c. ATOM per-GPU public VRAM working slab (8.96 MiB)
    mov     edi, ebx
    mov     rsi, CB_V16_ATOM_WS_SZ
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .err_oom
    mov     [cb_v16_atom_ws + rbx*8], rax

    ; Zero counters (8 KiB) & status (4 KiB) once at init
    lea     rdi, [rax + CB_V16_WS_COUNTERS]
    xor     eax, eax
    mov     ecx, ((8192 + 4096) / 8)
    rep     stosq

    inc     ebx
    jmp     .gpu_lp

.alloc_bt:
    ; 4. Coherent GTT ATOM block table: u32[64, 4160] (1,064,960 B, mapped to all 4 GPUs)
    mov     rdi, CB_V16_ATOM_BT_BYTES
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .err_oom
    mov     [cb_v16_atom_bt_host], rax

    mov     edi, [cb_v16_atom_kv_pages]
    mov     rsi, rax
    call    atom_v16_pool_init

    ; 5. Coherent GTT verifier slab: 256 B (4 GPUs x 64 B, allocated ONLY when ATOM_FULL=1!)
    mov     rdi, 256
    call    kfd_mgpu_alloc_shared
    test    rax, rax
    jz      .err_oom
    mov     [cb_v16_atom_chk_gtt], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, (256 / 8)
    rep     stosq

    sfence
    mov     dword [cb_v16_atom_ready], 1
    xor     eax, eax
    jmp     .ret

.co_err_close:
    mov     rdi, [rsp + 0]
    mov     eax, SYS_close
    syscall
.co_err_open:
    lea     rdi, [m_cb_kern_err]
    call    muse_print_str
    lea     rdi, [kn_v16_atom_q8_co]
    call    muse_print_str
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    mov     eax, -2
    jmp     .ret
.co_err_bad:
    mov     eax, -22
    jmp     .ret
.err_oom:
    mov     eax, -12
.ret:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; Zero-libc monotonic clock helper for PLASM_V16_TIMING=1 (clobbers only rax)
cb_v16_now_ns:
    push    rcx
    push    rdx
    push    rsi
    push    rdi
    push    r11
    mov     edi, CLOCK_MONOTONIC
    lea     rsi, [cb_v16_ts_tmp]
    mov     eax, SYS_clock_gettime
    syscall
    mov     rax, [cb_v16_ts_tmp]
    imul    rax, rax, 1000000000
    add     rax, [cb_v16_ts_tmp + 8]
    pop     r11
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rcx
    ret

; cb_v16_plan_atom_step(rdi = CbFwdArgs*, esi = M, edx = n_tiles)
; Sets cb_v16_atom_any_slot_act & cb_v16_atom_full_act = 0|1;
; copies meta/ctx_lens/kv_indices to 4 GPUs via 64-bit rep movsq (+ odd-dword tail) if active.
; Explicitly aligns rsp to 16B before calling C atom_v16_plan_step (SysV ABI safe!).
cb_v16_plan_atom_step:
    mov     dword [cb_v16_atom_full_act], 0
    mov     dword [cb_v16_atom_any_slot_act], 0
    mov     dword [cb_v16_atom_chk_enq], 0
    cmp     dword [cb_v16_atom_full_en], 0
    je      .fast_off
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    and     rsp, -16
    sub     rsp, 96                 ; [rsp+0..71] = AtomV16PlanIn (72 B), [rsp+72]=n_decode_reqs, [rsp+80]=t0_ns

    mov     r12, rdi
    mov     rax, [r12 + CbFwdArgs.n_decode_reqs]
    mov     [rsp + 72], rax

    cmp     dword [cb_v16_atom_ready], 0
    je      .plan_fb

    ; Fill AtomV16PlanIn at [rsp + 0]
    mov     rax, [r12 + CbFwdArgs.attn_tiles]
    mov     [rsp + 0x00], rax       ; tiles
    mov     [rsp + 0x08], esi       ; M
    mov     [rsp + 0x0C], edx       ; n_tiles
    mov     rax, [rsp + 72]
    mov     [rsp + 0x10], rax       ; n_decode_reqs
    mov     eax, [g_n_gpus]
    mov     [rsp + 0x18], eax       ; n_gpus
    mov     eax, [cb_fp8_kv_enabled]
    mov     [rsp + 0x1C], eax       ; fp8_kv_en
    mov     eax, [cb_v16_atom_full_en]
    mov     [rsp + 0x20], eax       ; atom_full_en
    mov     eax, [cb_v16_atom_sticky_off]
    mov     [rsp + 0x24], eax       ; sticky_off
    mov     eax, [cb_v16_atom_min_kv]
    mov     [rsp + 0x28], eax       ; min_kv
    mov     eax, [cb_v16_atom_max_batch]
    mov     [rsp + 0x2C], eax       ; max_batch
    lea     rax, [cb_v16_meta_stage]
    mov     [rsp + 0x30], rax       ; meta_dst
    lea     rax, [cb_v16_ctx_stage]
    mov     [rsp + 0x38], rax       ; ctx_lens_dst
    lea     rax, [cb_v16_kvidx_stage]
    mov     [rsp + 0x40], rax       ; kv_indices_dst

    ; Gate Stage A3 dual-write: skip ATOM writer when NO tile belongs to an active ATOM slot
    mov     rdi, [rsp + 0x00]
    mov     esi, [rsp + 0x0C]
    call    atom_v16_any_slot_active_in_tiles
    mov     [cb_v16_atom_any_slot_act], eax

    cmp     dword [cb_v16_timing_en], 0
    je      .plan_no_t0
    call    cb_v16_now_ns
    mov     [rsp + 80], rax
.plan_no_t0:
    lea     rdi, [rsp + 0]
    lea     rsi, [cb_v16_plan_out]
    call    atom_v16_plan_step
    mov     ebx, eax
    cmp     dword [cb_v16_timing_en], 0
    je      .plan_no_t1
    test    ebx, ebx
    jz      .plan_no_t1
    call    cb_v16_now_ns
    sub     rax, [rsp + 80]
    add     [cb_v16_t_plan_ns], rax
.plan_no_t1:
    test    ebx, ebx
    jz      .plan_fb

    ; Active! Copy meta, ctx_lens, kv_indices to all 4 GPUs' cb_v16_atom_ws[g] (64-bit WC + odd-dword tail)
    cmp     dword [cb_v16_timing_en], 0
    je      .cp_no_t0
    call    cb_v16_now_ns
    mov     [rsp + 80], rax
.cp_no_t0:
    mov     r13d, [cb_v16_plan_out + 0x0C] ; meta_dwords
    mov     r14d, [cb_v16_plan_out + 0x04] ; batch
    mov     r15d, [cb_v16_plan_out + 0x08] ; kv_indices_len
    xor     ebx, ebx
.cp_g:
    cmp     ebx, 4
    jge     .cp_done
    mov     r12, [cb_v16_atom_ws + rbx*8]

    lea     rdi, [r12 + CB_V16_WS_META]
    lea     rsi, [cb_v16_meta_stage]
    mov     ecx, r13d
    shr     ecx, 1
    rep     movsq
    test    r13d, 1
    jz      .cp_meta_ok
    movsd
.cp_meta_ok:

    lea     rdi, [r12 + CB_V16_WS_CTX_LENS]
    lea     rsi, [cb_v16_ctx_stage]
    mov     ecx, r14d
    shr     ecx, 1
    rep     movsq
    test    r14d, 1
    jz      .cp_ctx_ok
    movsd
.cp_ctx_ok:

    lea     rdi, [r12 + CB_V16_WS_KV_IDX]
    lea     rsi, [cb_v16_kvidx_stage]
    mov     ecx, r15d
    shr     ecx, 1
    rep     movsq
    test    r15d, 1
    jz      .cp_kv_ok
    movsd
.cp_kv_ok:

    inc     ebx
    jmp     .cp_g
.cp_done:
    sfence
    cmp     dword [cb_v16_timing_en], 0
    je      .cp_no_t1
    call    cb_v16_now_ns
    sub     rax, [rsp + 80]
    add     [cb_v16_t_copy_ns], rax
.cp_no_t1:
    mov     dword [cb_v16_atom_full_act], 1
    jmp     .plan_ret

.plan_fb:
    ; Count decode-step fallbacks (pure prefill with n_decode_reqs==0 is NOT a fallback)
    cmp     qword [rsp + 72], 0
    je      .plan_ret
    inc     qword [cb_v16_stat_atom_fallbacks]
.plan_ret:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
.fast_off:
    ret

; cb_v16_enqueue_gtt_check(void)
; Called at .final_stage (after Layer 61, BEFORE .sync_only / LM-head split!).
; Poisons all 4 coherent GTT slots with {0xDEAD0001, 0xDEAD0002, ~tag, tag} + sfence,
; then enqueues 1-Wave32 k_v16_check_16l_gtt on all 4 GPUs to reduce 16L status+counters in HBM4.
cb_v16_enqueue_gtt_check:
    cmp     dword [cb_v16_atom_full_act], 0
    je      .enq_fast_ret
    cmp     dword [cb_v16_check_mode], 0
    je      .enq_fast_ret
    cmp     qword [cb_v16_atom_chk_gtt], 0
    je      .enq_fast_ret
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    and     rsp, -16

    ; Validate active batch in [1..8] on host (fail-closed by leaving chk_enq=0 if invalid)
    mov     r12d, [cb_v16_plan_out + 0x04]
    cmp     r12d, 1
    jb      .enq_done
    cmp     r12d, 8
    ja      .enq_done

    ; Fresh nonzero monotonic step_tag + ~step_tag complement
    mov     r13d, [cb_v16_atom_chk_tag]
    inc     r13d
    test    r13d, r13d
    jnz     .enq_tag_nz
    mov     r13d, 1
.enq_tag_nz:
    mov     [cb_v16_atom_chk_tag], r13d
    mov     r14d, r13d
    not     r14d                    ; r14d = ~step_tag

    ; Poison all 4 GPUs' 64 B coherent GTT slots before GPU enqueue
    mov     rdi, [cb_v16_atom_chk_gtt]
    xor     ebx, ebx
.poison_lp:
    cmp     ebx, 4
    jge     .poison_done
    mov     rax, rbx
    shl     rax, 6                  ; g * 64
    mov     dword [rdi + rax + 0],  0xDEAD0001
    mov     dword [rdi + rax + 4],  0xDEAD0002
    mov     dword [rdi + rax + 8],  r14d    ; ~tag != tag
    mov     dword [rdi + rax + 12], r13d    ; tag  != ~tag
    inc     ebx
    jmp     .poison_lp
.poison_done:
    sfence

    ; Enqueue 1-Wave32 (grid_x=32, block_x=32, lds=0) verifier on all 4 GPUs
    xor     ebx, ebx
.enq_g:
    cmp     ebx, 4
    jge     .enq_ok
    mov     edi, ebx
    mov     esi, CK_V16_CHECK_16L_GTT
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r10, [cb_v16_atom_ws + rbx*8]
    lea     rdx, [r10 + CB_V16_WS_STATUS]
    mov     [rax + 0x00], rdx       ; status_base (256 B)
    lea     rdx, [r10 + CB_V16_WS_COUNTERS]
    mov     [rax + 0x08], rdx       ; counters_base (8,192 B)
    mov     rdx, rbx
    shl     rdx, 6
    add     rdx, [cb_v16_atom_chk_gtt]
    mov     [rax + 0x10], rdx       ; gtt_out[g] (64 B coherent GTT)
    mov     [rax + 0x18], r12d      ; batch (1..8)
    mov     dword [rax + 0x1C], 0
    mov     [rax + 0x20], r13d      ; step_tag
    mov     [rax + 0x24], r14d      ; ~step_tag
    mov     qword [rax + 0x28], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, 32                 ; grid_x = 32 (1 Wave32 WG)
    mov     r8d, 32                 ; block_x = 32
    xor     r9d, r9d                ; lds = 0
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .enq_g

.enq_ok:
    mov     dword [cb_v16_atom_chk_enq], 1
.enq_done:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
.enq_fast_ret:
    ret

; cb_v16_check_atom_status(void) -> eax = 0 on clean all-zero status+counters, -110 (-ETIMEDOUT) if any nonzero/missing
; Called after clean end-of-step kfd_mgpu_sync_all() BEFORE trace/commit/argmax!
; - PLASM_V16_CHECK_MODE=1 (default): reads 4 x 64 B coherent GTT slots (<0.1 us, ZERO BAR2 reads on clean steps!);
;   fail-closed on missing/stale (tag, ~tag) publication; falls back to BAR2 scan ONLY on nonzero status/counter!
; - PLASM_V16_CHECK_MODE=0 (legacy A/B): direct 4-GPU BAR2 scan via atom_v16_check_clean_16l.
cb_v16_check_atom_status:
    cmp     dword [cb_v16_atom_full_act], 0
    je      .ok_fast
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    and     rsp, -16

    xor     r13d, r13d
    cmp     dword [cb_v16_timing_en], 0
    je      .st_no_t0
    call    cb_v16_now_ns
    mov     r13, rax
    inc     qword [cb_v16_t_steps]
.st_no_t0:
    lfence
    mov     r12d, [cb_v16_plan_out + 0x04] ; active batch (1..8)

    cmp     dword [cb_v16_check_mode], 0
    je      .st_bar2_scan

    ; Fast coherent GTT check (ZERO BAR2 PCIe reads on clean steps!)
    cmp     dword [cb_v16_atom_chk_enq], 0
    je      .st_trip_pub
    mov     rdi, [cb_v16_atom_chk_gtt]
    mov     esi, [cb_v16_atom_chk_tag]
    call    atom_v16_check_gtt_16l
    test    eax, eax
    jz      .st_ok
    cmp     eax, 3
    je      .st_trip_pub

    ; Nonzero status_or (1) or counter_or (2): run cold BAR2 diagnostic scan before aborting -110
    mov     r14d, eax               ; preserve GTT failure class (1=status, 2=counter)
    xor     ebx, ebx
.st_diag_g:
    cmp     ebx, 4
    jge     .st_diag_done
    mov     rax, [cb_v16_atom_ws + rbx*8]
    test    rax, rax
    jz      .st_diag_next
    lea     rdi, [rax + CB_V16_WS_STATUS]
    lea     rsi, [rax + CB_V16_WS_COUNTERS]
    mov     edx, r12d
    call    atom_v16_check_clean_16l
    test    eax, eax
    jnz     .st_trip
.st_diag_next:
    inc     ebx
    jmp     .st_diag_g
.st_diag_done:
    mov     eax, r14d
    jmp     .st_trip

.st_bar2_scan:
    xor     ebx, ebx
.st_g:
    cmp     ebx, 4
    jge     .st_ok
    mov     rax, [cb_v16_atom_ws + rbx*8]
    test    rax, rax
    jz      .st_next
    lea     rdi, [rax + CB_V16_WS_STATUS]
    lea     rsi, [rax + CB_V16_WS_COUNTERS]
    mov     edx, r12d
    call    atom_v16_check_clean_16l
    test    eax, eax
    jnz     .st_trip
.st_next:
    inc     ebx
    jmp     .st_g

.st_trip_pub:
    mov     dword [cb_v16_atom_sticky_off], 1
    lea     rdi, [m_v16_warn_pub]
    jmp     .st_trip_log
.st_trip:
    mov     dword [cb_v16_atom_sticky_off], 1
    cmp     eax, 2
    je      .st_trip_cnt
    lea     rdi, [m_v16_warn_st]
    jmp     .st_trip_log
.st_trip_cnt:
    lea     rdi, [m_v16_warn_cnt]
.st_trip_log:
    call    muse_print_str
    cmp     dword [cb_v16_timing_en], 0
    je      .st_trip_ret
    call    cb_v16_now_ns
    sub     rax, r13
    add     [cb_v16_t_chk_ns], rax
.st_trip_ret:
    lea     rsp, [rbp - 32]
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    mov     eax, -110               ; -ETIMEDOUT: reject current sample BEFORE trace/commit!
    ret
.st_ok:
    cmp     dword [cb_v16_timing_en], 0
    je      .st_ok_ret
    call    cb_v16_now_ns
    sub     rax, r13
    add     [cb_v16_t_chk_ns], rax
.st_ok_ret:
    lea     rsp, [rbp - 32]
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
.ok_fast:
    xor     eax, eax
    ret

; muse_cb_atom_reap_slots(rdi = SchedReq* base, esi = max_reqs) — 16B-aligned wrapper
muse_cb_atom_reap_slots:
    mov     eax, [cb_v16_atom_ready]
    or      eax, [cb_v16_atom_swa_ready]
    test    eax, eax
    jz      .noop
    push    rbp
    mov     rbp, rsp
    push    r12
    push    r13
    and     rsp, -16
    mov     r12, rdi
    mov     r13d, esi
    cmp     dword [cb_v16_atom_ready], 0
    je      .reap_swa
    mov     rdi, r12
    mov     esi, r13d
    call    atom_v16_reap_slots
.reap_swa:
    cmp     dword [cb_v16_atom_swa_ready], 0
    je      .reap_done
    mov     rdi, r12
    mov     esi, r13d
    call    atom_v16_swa_reap_slots
.reap_done:
    lea     rsp, [rbp - 16]
    pop     r13
    pop     r12
    pop     rbp
.noop:
    ret

; muse_cb_atom_release_slot(edi = req_slot) — 16B-aligned wrapper
muse_cb_atom_release_slot:
    mov     eax, [cb_v16_atom_ready]
    or      eax, [cb_v16_atom_swa_ready]
    test    eax, eax
    jz      .noop
    push    rbp
    mov     rbp, rsp
    push    rbx
    and     rsp, -16
    mov     ebx, edi
    cmp     dword [cb_v16_atom_ready], 0
    je      .rel_swa
    mov     edi, ebx
    call    atom_v16_release_slot
.rel_swa:
    cmp     dword [cb_v16_atom_swa_ready], 0
    je      .rel_done
    mov     edi, ebx
    call    atom_v16_swa_release_slot
.rel_done:
    lea     rsp, [rbp - 8]
    pop     rbx
    pop     rbp
.noop:
    ret

; muse_cb_atom_reset_pool(void) — 16B-aligned wrapper
muse_cb_atom_reset_pool:
    mov     eax, [cb_v16_atom_ready]
    or      eax, [cb_v16_atom_swa_ready]
    test    eax, eax
    jz      .noop
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    cmp     dword [cb_v16_atom_ready], 0
    je      .rst_swa
    call    atom_v16_pool_reset
.rst_swa:
    cmp     dword [cb_v16_atom_swa_ready], 0
    je      .rst_done
    call    atom_v16_swa_reset
.rst_done:
    mov     rsp, rbp
    pop     rbp
.noop:
    ret

; i32 muse_cb_atom_sync_and_repack(edi = req_slot, rsi = req_id, rdx = admit_step,
;                                  ecx = target_toks, r8d = radix_hit_pages, r9 = bt_full_row_va)
; Returns eax = 0 on clean no-op / opt-out / success, or < 0 on GPU repack sync fault!
muse_cb_atom_sync_and_repack:
    cmp     dword [cb_v16_atom_ready], 0
    je      .noop_fast
    cmp     dword [cb_v16_atom_sticky_off], 0
    jne     .noop_fast
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    and     rsp, -16
    sub     rsp, 48                 ; [rsp+0]=need_repack_p16 (u32), [rsp+8]=req_slot, [rsp+16]=bt_full_row_va

    mov     [rsp + 8], edi
    mov     [rsp + 16], r9
    mov     dword [rsp + 0], 0
    lea     r9, [rsp + 0]           ; 6th arg: &need_repack_p16
    call    atom_v16_sync_slot
    test    eax, eax
    jz      .sync_ok
    mov     r12d, [rsp + 0]         ; r12d = need_repack_p16
    test    r12d, r12d
    jz      .sync_ok

    ; Dispatch k_v16_plasm16_to_atom256_repack on all 4 GPUs (dedicated KA slot + sync!)
    inc     qword [cb_v16_stat_atom_repacks]
    mov     eax, [rsp + 8]          ; req_slot
    imul    rax, rax, (4160 * 4)
    add     rax, [cb_v16_atom_bt_host]
    mov     r13, rax                ; r13 = atom_bt_row_va
    mov     r14, [rsp + 16]         ; r14 = bt_full_row_va

    xor     ebx, ebx
.rp_g:
    cmp     ebx, 4
    jge     .rp_sync
    mov     edi, ebx
    mov     esi, CK_V16_PLASM16_TO_ATOM256_REPACK
    call    cb_get_kern
    mov     r15, rax                ; r15 = repack kernel VA

    mov     r10, [cb_v16_atom_ws + rbx*8]
    lea     rax, [r10 + CB_V16_WS_REPACK_KA]
    mov     rdx, [cb_kv_base + rbx*8]
    mov     [rax + 0x00], rdx       ; cb_kv_full_base (offset 0)
    mov     rdx, [cb_kv_scale_base + rbx*8]
    mov     [rax + 0x08], rdx       ; cb_kv_scale_full_base (offset 0)
    mov     rdx, [cb_v16_atom_kv_base + rbx*8]
    mov     [rax + 0x10], rdx
    mov     [rax + 0x18], r14       ; bt_full_row
    mov     [rax + 0x20], r13       ; atom_bt_row
    mov     [rax + 0x28], r12d      ; hit_p16
    mov     edx, [cb_v16_atom_kv_pages]
    mov     [rax + 0x2C], edx       ; atom_pool_pages
    mov     dword [rax + 0x30], 0   ; start_p16 = 0
    mov     dword [rax + 0x34], CB_KV_FULL_PAGES ; kv_pool_pages (FULL)
    mov     qword [rax + 0x38], 0

    mov     ecx, r12d
    shl     ecx, 12                 ; hit_p16 * 16 * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .rp_g

.rp_sync:
    call    kfd_mgpu_kick_all
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .rp_fault
.sync_ok:
    xor     eax, eax
.sync_done:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret
.rp_fault:
    ; True KFD sync failure: DO NOT mutate/release in-flight GTT bt_row!
    ; Latch sticky_off, log KFD fault, and pass exact negative sync rc straight to HOLD!
    mov     r12, rax
    mov     dword [cb_v16_atom_sticky_off], 1
    lea     rdi, [m_v16_sync_rp_flt]
    call    muse_print_str
    mov     rax, r12
    jmp     .sync_done
.noop_fast:
    xor     eax, eax
    ret

; ============================================================================
; v16c ATOM SWA 2tg No-Preload Init, Planner, Stage A3 Mode, & Radix Repack
; (Allocated ONLY when PLASM_V16_ATOM_SWA=1 && PLASM_CB_FP8_KV=1 && g_n_gpus==4;
;  100% decoupled from ATOM_FULL, min_kv, sticky_off, counters, & GTT checks!)
; ============================================================================

cb_v16_atom_swa_init:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    and     rsp, -16
    sub     rsp, 32                 ; [rsp+0]=fd, [rsp+8]=file_sz, [rsp+16]=co_alloc_sz, [rsp+24]=rd_rem

    ; 1. Open pa_fp8_pertensorFp8_gqa8_blk256_hm_2tg_8w_qlen8_msk1_swa.co (serving/build/ -> build/)
    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir1]
    call    cb_strcat
    mov     rdi, rax
    lea     rsi, [kn_v16_atom_swa_co]
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .swa_co_opened

    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir2]
    call    cb_strcat
    mov     rdi, rax
    lea     rsi, [kn_v16_atom_swa_co]
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    js      .swa_co_err_open

.swa_co_opened:
    mov     [rsp + 0], rax
    mov     rdi, rax
    lea     rsi, [cb_stat_buf]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .swa_co_err_close
    mov     r13, [cb_stat_buf + STAT_ST_SIZE_OFF]
    cmp     r13, 64
    jb      .swa_co_err_close
    cmp     r13, CB_V16_ATOM_CO_MAX_SZ
    ja      .swa_co_err_close
    mov     [rsp + 8], r13

    lea     rbx, [cb_v16_co_buf]
    mov     [rsp + 24], r13
.swa_co_rd_lp:
    mov     rdx, [rsp + 24]
    test    rdx, rdx
    jz      .swa_co_rd_done
    mov     rdi, [rsp + 0]
    mov     rsi, rbx
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .swa_co_err_close
    add     rbx, rax
    sub     [rsp + 24], rax
    jmp     .swa_co_rd_lp
.swa_co_rd_done:
    mov     rdi, [rsp + 0]
    mov     eax, SYS_close
    syscall

    ; 2. Parse & validate ELF64 + AMDHSA KD + 52 B no-preload prologue
    lea     rdi, [cb_v16_co_buf]
    mov     rsi, [rsp + 8]
    lea     rdx, [cb_v16_co_info]
    call    atom_v16_swa_co_parse
    test    eax, eax
    jz      .swa_co_err_bad

    mov     rax, [cb_v16_co_info + 0x148] ; mem_extent
    add     rax, 4096 + 4095
    and     rax, ~4095
    mov     [rsp + 16], rax

    ; 3. Allocate & map 2tg .co + 5.75 GiB 46L SWA ring + 1.53 MiB WS on all 4 GPUs
    xor     ebx, ebx
.swa_gpu_lp:
    cmp     ebx, 4
    jge     .swa_init_done

    mov     edi, ebx
    mov     rsi, [rsp + 16]
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .swa_err_oom
    mov     r12, rax

    lea     rdi, [cb_v16_co_buf]
    mov     rsi, [rsp + 8]
    lea     rdx, [cb_v16_co_info]
    mov     rcx, r12
    mov     r8, [rsp + 16]
    call    atom_v16_co_map
    test    eax, eax
    jz      .swa_co_err_bad
    mov     rax, [cb_v16_co_info + 0x150] ; kd_vaddr = 0x580
    add     rax, r12
    mov     [cb_v16_atom_swa_desc_va + rbx*8], rax

    ; 46 SWA layers x 64 slots x 16 pages/slot x 128 KiB = 5.75 GiB/GPU
    mov     edi, ebx
    mov     rsi, CB_V16_SWA_KV_BYTES
    mov     edx, KFD_ALLOC_VRAM
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .swa_err_oom
    mov     [cb_v16_atom_swa_kv_base + rbx*8], rax

    ; Per-GPU public VRAM SWA working slab (1.53 MiB, includes static 64x4160 kv_indices!)
    mov     edi, ebx
    mov     rsi, CB_V16_SWA_WS_SZ
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .swa_err_oom
    mov     [cb_v16_atom_swa_ws + rbx*8], rax

    ; Initialize static 64 x 4160 ring index table ONCE at startup: 16*slot + (j & 15)
    lea     rdi, [rax + CB_V16_SWA_WS_KV_INDICES]
    call    atom_v16_swa_init_bt

    inc     ebx
    jmp     .swa_gpu_lp

.swa_init_done:
    call    cb_v22_swa_1tg_init     ; v22: optional 1tg .co (failure -> min_b = 0, 2tg only)
    call    atom_v16_swa_reset
    sfence
    mov     dword [cb_v16_atom_swa_ready], 1
    xor     eax, eax
    jmp     .swa_ret

.swa_co_err_close:
    mov     rdi, [rsp + 0]
    mov     eax, SYS_close
    syscall
.swa_co_err_open:
    lea     rdi, [m_cb_kern_err]
    call    muse_print_str
    lea     rdi, [kn_v16_atom_swa_co]
    call    muse_print_str
    lea     rdi, [m_cb_nl]
    call    muse_print_str
    mov     eax, -2
    jmp     .swa_ret
.swa_co_err_bad:
    mov     eax, -22
    jmp     .swa_ret
.swa_err_oom:
    mov     eax, -12
.swa_ret:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

%ifdef MS_SPX_TP4
; cb_v22_ck80_thr(eax = v21 rule 64/256) -> eax = CK80 fused AR1hop max M. Clobbers edx only.
;   maxm == 0 -> v21 rule. Else max(v21 rule, maxm), then clamp: 256 if PLASM_CB_CK80_MIN=0 (non-min CK80 is
;   384 VGPR -> 1 WG/CU = 256 co-resident WGs; the Lamport poll needs every WG resident), 512 with the min kernel.
;   Inbox: 8 KiB/token (k_cb_moe_norm_scatter_ar1hop_4k_bf16_min tok<<13) -> M <= 2048 per 16 MiB rank inbox.
cb_v22_ck80_thr:
    mov     edx, [cb_v22_ck80_maxm]
    test    edx, edx
    jz      .ret
    cmp     edx, eax
    jbe     .ret
    mov     eax, edx
    mov     edx, 256
    cmp     dword [cb_ck80_min_en], 0
    jne     .ret
    cmp     eax, edx
    jbe     .ret
    mov     eax, edx
.ret:
    ret
%endif

; cb_v22_swa_1tg_init() -> eax = 0 (loaded or off) / -1 (failed: cb_v22_swa_1tg_min_b set to 0)
; v22: loads pa_fp8_pertensorFp8_gqa8_blk256_hm_1tg_8w_qlen8_msk1_swa.co (no-preload patched copy,
; same 52 B prologue, rsrc3 0xE50) when PLASM_V22_SWA_1TG_MIN_B != 0.
; SOTA source: aiter aiter/ops/attention.py pa_decode_bf16_swa_kernel (ATOM image): row-split 2tg
; while 2*B*Hkv <= CUs, plain 1tg for B >= 41 at Hkv 4 on 256 CUs; all variants bitwise equal.
cb_v22_swa_1tg_init:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    and     rsp, -16
    sub     rsp, 32                 ; [rsp+0]=fd, [rsp+8]=file_sz, [rsp+16]=alloc_sz, [rsp+24]=rd_rem
    xor     eax, eax
    cmp     dword [cb_v22_swa_1tg_min_b], 0
    je      .t1_ret

    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir1]
    call    cb_strcat
    mov     rdi, rax
    lea     rsi, [kn_v22_atom_swa_1tg_co]
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    jns     .t1_opened
    lea     rdi, [cb_path_buf]
    lea     rsi, [s_cb_dir2]
    call    cb_strcat
    mov     rdi, rax
    lea     rsi, [kn_v22_atom_swa_1tg_co]
    call    cb_strcat
    lea     rdi, [cb_path_buf]
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_open
    syscall
    test    rax, rax
    js      .t1_fail
.t1_opened:
    mov     [rsp + 0], rax
    mov     rdi, rax
    lea     rsi, [cb_stat_buf]
    mov     eax, SYS_fstat
    syscall
    test    rax, rax
    js      .t1_fail_close
    mov     r13, [cb_stat_buf + STAT_ST_SIZE_OFF]
    cmp     r13, 64
    jb      .t1_fail_close
    cmp     r13, CB_V16_ATOM_CO_MAX_SZ
    ja      .t1_fail_close
    mov     [rsp + 8], r13
    lea     rbx, [cb_v16_co_buf]
    mov     [rsp + 24], r13
.t1_rd_lp:
    mov     rdx, [rsp + 24]
    test    rdx, rdx
    jz      .t1_rd_done
    mov     rdi, [rsp + 0]
    mov     rsi, rbx
    mov     eax, SYS_read
    syscall
    test    rax, rax
    jle     .t1_fail_close
    add     rbx, rax
    sub     [rsp + 24], rax
    jmp     .t1_rd_lp
.t1_rd_done:
    mov     rdi, [rsp + 0]
    mov     eax, SYS_close
    syscall

    lea     rdi, [cb_v16_co_buf]
    mov     rsi, [rsp + 8]
    lea     rdx, [cb_v16_co_info]
    mov     ecx, 0x00000E50         ; 1tg exact rsrc3
    call    atom_v16_swa_co_parse_rsrc3
    test    eax, eax
    jz      .t1_fail
    mov     rax, [cb_v16_co_info + 0x148] ; mem_extent
    add     rax, 4096 + 4095
    and     rax, ~4095
    mov     [rsp + 16], rax

    xor     ebx, ebx
.t1_gpu_lp:
    cmp     ebx, 4
    jge     .t1_ok
    mov     edi, ebx
    mov     rsi, [rsp + 16]
    mov     edx, KFD_ALLOC_VRAM_EXEC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .t1_fail
    mov     r12, rax
    lea     rdi, [cb_v16_co_buf]
    mov     rsi, [rsp + 8]
    lea     rdx, [cb_v16_co_info]
    mov     rcx, r12
    mov     r8, [rsp + 16]
    call    atom_v16_co_map
    test    eax, eax
    jz      .t1_fail
    mov     rax, [cb_v16_co_info + 0x150] ; kd_vaddr = 0x580
    add     rax, r12
    mov     [cb_v22_swa_1tg_desc_va + rbx*8], rax
    inc     ebx
    jmp     .t1_gpu_lp
.t1_ok:
    xor     eax, eax
    jmp     .t1_ret
.t1_fail_close:
    mov     rdi, [rsp + 0]
    mov     eax, SYS_close
    syscall
.t1_fail:
    ; Disable 1tg on ALL ranks (a partial load must never be dispatched)
    mov     dword [cb_v22_swa_1tg_min_b], 0
    xor     ebx, ebx
.t1_clr:
    mov     qword [cb_v22_swa_1tg_desc_va + rbx*8], 0
    inc     ebx
    cmp     ebx, CB_MAX_GPUS
    jb      .t1_clr
    lea     rdi, [m_v22_swa_1tg_fail]
    call    muse_print_str
    mov     eax, -1
.t1_ret:
    lea     rsp, [rbp - 32]
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; cb_v16_a3_mode(edi = is_full_attn) -> r11d = 0 (legacy), 1 (ATOM FULL), 2 (ATOM SWA)
; Preserves all registers except r11d (and flags).
cb_v16_a3_mode:
    test    edi, edi
    jz      .a3_swa
    cmp     dword [cb_v16_atom_ready], 0
    je      .a3_leg
    cmp     dword [cb_v16_atom_sticky_off], 0
    jne     .a3_leg
    cmp     dword [cb_v16_atom_any_slot_act], 0
    je      .a3_leg
    mov     r11d, 1
    ret
.a3_swa:
    cmp     dword [cb_v16_atom_swa_ready], 0
    je      .a3_leg
    cmp     dword [cb_v16_atom_swa_sticky_off], 0
    jne     .a3_leg
    cmp     dword [cb_v16_atom_swa_any_slot_act], 0
    je      .a3_leg
    mov     r11d, 2
    ret
.a3_leg:
    xor     r11d, r11d
    ret

; cb_v17_head_done_init() -> rax = 0 or -12
; Allocates ONE dedicated 4 KiB (0x1000) per-rank public VRAM buffer for
; k_v16_d3_qkvg_wide_kvwrite_atom head_done[320] (1280 B) and explicitly zeroes
; all 4096 bytes on each rank ONCE before sfence. (0 B when PLASM_V17_QKV_FUSE=0!)
cb_v17_head_done_init:
    push    rbx                     ; SysV 16B aligned for nested kfd_mgpu_alloc_vram
    xor     ebx, ebx
.hd_lp:
    cmp     ebx, 4
    jge     .hd_done
    mov     edi, ebx
    mov     rsi, CB_V17_HEAD_DONE_SZ
    mov     edx, KFD_ALLOC_VRAM_PUBLIC
    call    kfd_mgpu_alloc_vram
    test    rax, rax
    jz      .hd_oom
    mov     [cb_v17_head_done + rbx*8], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, (CB_V17_HEAD_DONE_SZ / 8)
    rep     stosq
    inc     ebx
    jmp     .hd_lp
.hd_done:
    sfence
    mov     dword [cb_v17_head_done_ready], 1
    xor     eax, eax
    pop     rbx
    ret
.hd_oom:
    mov     rax, -12
    pop     rbx
    ret

; cb_v16_plan_swa_step(rdi = CbFwdArgs*, esi = M, edx = n_tiles)
; Zero metadata, zero counters, zero status, zero GTT check!
; Copies only batch dwords (4..32 B) of ctx_lens + kv_indptr to 4 GPUs when active.
cb_v16_plan_swa_step:
    mov     dword [cb_v16_atom_swa_act], 0
    mov     dword [cb_v16_atom_swa_any_slot_act], 0
    cmp     dword [cb_v16_atom_swa_en], 0
    je      .swa_fast_off
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    and     rsp, -16
    sub     rsp, 80                 ; [rsp+0..63]=AtomV16SwaPlanIn (64 B), [rsp+64]=n_decode_reqs

    mov     r12, rdi
    mov     rax, [r12 + CbFwdArgs.n_decode_reqs]
    mov     [rsp + 64], rax

    cmp     dword [cb_v16_atom_swa_ready], 0
    je      .swa_plan_fb

    mov     rax, [r12 + CbFwdArgs.attn_tiles]
    mov     [rsp + 0x00], rax       ; tiles
    mov     [rsp + 0x08], esi       ; M
    mov     [rsp + 0x0C], edx       ; n_tiles
    mov     rax, [rsp + 64]
    mov     [rsp + 0x10], rax       ; n_decode_reqs
    mov     eax, [g_n_gpus]
    mov     [rsp + 0x18], eax       ; n_gpus
    mov     eax, [cb_fp8_kv_enabled]
    mov     [rsp + 0x1C], eax       ; fp8_kv_en
    mov     eax, [cb_v16_atom_swa_en]
    mov     [rsp + 0x20], eax       ; atom_swa_en
    mov     eax, [cb_v16_atom_swa_sticky_off]
    mov     [rsp + 0x24], eax       ; sticky_off
    mov     eax, [cb_v16_atom_swa_max_batch]
    mov     [rsp + 0x28], eax       ; max_batch
    mov     dword [rsp + 0x2C], 0
    lea     rax, [cb_v16_swa_ctx_stage]
    mov     [rsp + 0x30], rax       ; ctx_lens_dst
    lea     rax, [cb_v16_swa_indptr_stage]
    mov     [rsp + 0x38], rax       ; kv_indptr_dst

    ; Gate Stage A3 SWA dual-write on >=1 active SWA slot in tiles
    mov     rdi, [rsp + 0x00]
    mov     esi, [rsp + 0x0C]
    call    atom_v16_swa_any_slot_active_in_tiles
    mov     [cb_v16_atom_swa_any_slot_act], eax

    lea     rdi, [rsp + 0]
    lea     rsi, [cb_v16_swa_plan_out]
    call    atom_v16_swa_plan_step
    test    eax, eax
    jz      .swa_plan_fb

    ; Active! Copy batch dwords (4..256 B) of ctx_lens & kv_indptr to 4 GPUs
    mov     r13d, [cb_v16_swa_plan_out + 0x04] ; batch (1..64)
    xor     ebx, ebx
.swa_cp_g:
    cmp     ebx, 4
    jge     .swa_cp_done
    mov     r12, [cb_v16_atom_swa_ws + rbx*8]

    lea     rdi, [r12 + CB_V16_SWA_WS_CTX_LENS]
    lea     rsi, [cb_v16_swa_ctx_stage]
    mov     ecx, r13d
    shr     ecx, 1
    rep     movsq
    test    r13d, 1
    jz      .swa_cp_ctx_ok
    movsd
.swa_cp_ctx_ok:

    lea     rdi, [r12 + CB_V16_SWA_WS_KV_INDPTR]
    lea     rsi, [cb_v16_swa_indptr_stage]
    mov     ecx, r13d
    shr     ecx, 1
    rep     movsq
    test    r13d, 1
    jz      .swa_cp_ip_ok
    movsd
.swa_cp_ip_ok:

    inc     ebx
    jmp     .swa_cp_g
.swa_cp_done:
    sfence
    mov     dword [cb_v16_atom_swa_act], 1
    jmp     .swa_plan_ret

.swa_plan_fb:
    cmp     qword [rsp + 64], 0
    je      .swa_plan_ret
    inc     qword [cb_v16_stat_swa_fallbacks]
.swa_plan_ret:
    lea     rsp, [rbp - 24]
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
.swa_fast_off:
    ret

; i32 muse_cb_atom_swa_sync_and_repack(edi = req_slot, rsi = req_id, rdx = admit_step,
;                                      ecx = target_toks, r8d = radix_hit_pages, r9 = bt_swa_row_va)
; Returns eax = 0 on clean no-op / opt-out / success, or < 0 on GPU repack sync fault!
muse_cb_atom_swa_sync_and_repack:
    cmp     dword [cb_v16_atom_swa_ready], 0
    je      .swa_noop_fast
    cmp     dword [cb_v16_atom_swa_sticky_off], 0
    jne     .swa_noop_fast
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    and     rsp, -16
    sub     rsp, 48                 ; [rsp+0]=start_p16, [rsp+8]=req_slot, [rsp+16]=bt_swa_row_va

    mov     [rsp + 8], edi
    mov     [rsp + 16], r9
    call    atom_v16_swa_sync_slot
    test    rax, rax
    jle     .swa_sync_ok            ; <=0: opted out (-1) or active no-repack (0)

    mov     r12d, eax               ; r12d = count_p16 (1..128)
    shr     rax, 32
    mov     [rsp + 0], eax          ; start_p16 = max(0, H - 128)

    inc     qword [cb_v16_stat_swa_seeds]
    mov     eax, [rsp + 8]          ; req_slot
    imul    rax, rax, (4160 * 4)
    mov     r13, rax                ; r13 = byte offset of req_slot row in static kv_indices
    mov     r14, [rsp + 16]         ; r14 = bt_swa_row_va

    xor     ebx, ebx
.swa_rp_g:
    cmp     ebx, 4
    jge     .swa_rp_sync
    mov     edi, ebx
    mov     esi, CK_V16_PLASM16_TO_ATOM256_SWA_REPACK
    call    cb_get_kern
    mov     r15, rax

    mov     r10, [cb_v16_atom_swa_ws + rbx*8]
    lea     rax, [r10 + CB_V16_SWA_WS_REPACK_KA]
    mov     rdx, [cb_kv_base + rbx*8]
    mov     r11, CB_KV_FP8_SWA_REGION_OFF
    add     rdx, r11
    mov     [rax + 0x00], rdx       ; cb_kv_swa_base (cb_kv_base + 16 * FULL_LAYER_B)
    mov     rdx, [cb_kv_scale_base + rbx*8]
    mov     r11, CB_KV_FP8_SC_SWA_REGION_OFF
    add     rdx, r11
    mov     [rax + 0x08], rdx       ; cb_kv_scale_swa_base (cb_kv_scale_base + 16 * SC_FULL_LAYER_B)
    mov     rdx, [cb_v16_atom_swa_kv_base + rbx*8]
    mov     [rax + 0x10], rdx       ; atom_swa_kv_base
    mov     [rax + 0x18], r14       ; bt_swa_row
    lea     rdx, [r10 + CB_V16_SWA_WS_KV_INDICES]
    add     rdx, r13
    mov     [rax + 0x20], rdx       ; atom_swa_bt_row for req_slot
    mov     [rax + 0x28], r12d      ; count_p16 (1..128)
    mov     dword [rax + 0x2C], 1024 ; swa_pool_pages (64 * 16)
    mov     edx, [rsp + 0]
    mov     [rax + 0x30], edx       ; start_p16
    mov     dword [rax + 0x34], CB_KV_SWA_PAGES ; kv_pool_pages (SWA)
    mov     qword [rax + 0x38], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, (62 * 128 * 256)   ; 7,936 WGs x 256 threads (il=wg>>7, p_rel=wg&127; skips il%4==1)
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .swa_rp_g

.swa_rp_sync:
    call    kfd_mgpu_kick_all
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .swa_rp_fault
.swa_sync_ok:
    xor     eax, eax
.swa_sync_done:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret
.swa_rp_fault:
    mov     r12, rax
    mov     dword [cb_v16_atom_swa_sticky_off], 1
    lea     rdi, [m_v16_sync_swa_flt]
    call    muse_print_str
    mov     rax, r12
    jmp     .swa_sync_done
.swa_noop_fast:
    xor     eax, eax
    ret
%endif

; ============================================================================
; 8-GPU XGMI Barrier & Collectives (Reduce-Scatter + AllGather)
; ============================================================================

cb_xgmi_barrier:
    push    rbx
    push    r12
    push    r13
    inc     dword [cb_barrier_step]
    mov     r12d, [cb_barrier_step]
    xor     ebx, ebx
.lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, CK_XGMI_BARRIER
    call    cb_get_kern
    mov     r13, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [cb_barrier_flags]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], ebx
    mov     [rax + 0x0C], r12d
    mov     ecx, [g_n_gpus]
    mov     [rax + 0x10], ecx
    mov     dword [rax + 0x14], 0

    mov     edi, ebx
    mov     rsi, r13
    mov     rdx, rax
    mov     ecx, 32
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys
    inc     ebx
    jmp     .lp
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_allreduce_rs_ag(edi = total_elems, esi = dst_ws_off)
; Reduces cb_p2p_a[0..7][0..total_elems-1] -> ws[g] + dst_ws_off (total_elems % 4096 == 0)
cb_allreduce_rs_ag:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi               ; total_elems
    shr     r12d, 3                 ; slice_elems = total_elems / 8
    mov     r13d, esi               ; dst_ws_off

    call    cb_xgmi_barrier

    ; Phase 1: Reduce-Scatter p2p_a[0..7] -> p2p_b[g]
    xor     ebx, ebx
.rs_lp:
    cmp     ebx, [g_n_gpus]
    jge     .mid_bar
    mov     edi, ebx
    mov     esi, CK_RS_8GPU
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     ecx, ecx
.rs_cp:
    mov     rdx, [cb_p2p_a + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .rs_cp
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x40], rdx
    mov     [rax + 0x48], ebx
    mov     [rax + 0x4C], r12d
    mov     qword [rax + 0x50], 0
    mov     qword [rax + 0x58], 0

    ; grid_x = (slice_elems / 512) * 128 = slice_elems >> 2
    mov     ecx, r12d
    shr     ecx, 2
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys
    inc     ebx
    jmp     .rs_lp

.mid_bar:
    call    cb_xgmi_barrier

    ; Phase 2: Flat AllGather p2p_b[0..7] -> ws[g] + dst_ws_off (col_shift = 0xFF)
    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, CK_AG_8GPU
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    call    cb_get_ws
    mov     r15, [rax + r13]

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     ecx, ecx
.ag_cp:
    mov     rdx, [cb_p2p_b + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .ag_cp
    mov     [rax + 0x40], r15
    mov     dword [rax + 0x48], 1
    mov     [rax + 0x4C], r12d
    mov     dword [rax + 0x50], 0xFF
    mov     dword [rax + 0x54], 0
    mov     qword [rax + 0x58], 0

    ; grid_x = 8 * ((slice_elems + 2047) / 2048) * 128 = ((slice_elems + 2047) >> 11) << 10
    mov     ecx, r12d
    add     ecx, 2047
    shr     ecx, 11
    shl     ecx, 10
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys
    inc     ebx
    jmp     .ag_lp

.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_allgather_col(edi = M, esi = col_slice, edx = col_shift, ecx = dst_ws_off)
cb_allgather_col:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     [rsp + 0], edi          ; M
    mov     [rsp + 4], esi          ; col_slice
    mov     [rsp + 8], edx          ; col_shift
    mov     [rsp + 12], ecx         ; dst_ws_off

    call    cb_xgmi_barrier

    xor     ebx, ebx
.lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, CK_AG_8GPU
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    call    cb_get_ws
    mov     ecx, [rsp + 12]
    mov     r15, [rax + rcx]

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     ecx, ecx
.cp:
    mov     rdx, [cb_p2p_a + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp
    mov     [rax + 0x40], r15
    mov     ecx, [rsp + 0]
    mov     [rax + 0x48], ecx
    mov     ecx, [rsp + 4]
    mov     [rax + 0x4C], ecx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x50], ecx
    mov     dword [rax + 0x54], 0
    mov     qword [rax + 0x58], 0

    ; grid_x = 8 * M * 128 = M << 10
    mov     ecx, [rsp + 0]
    shl     ecx, 10
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys
    inc     ebx
    jmp     .lp

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; Compact Dispatch Helpers for BF16 GEMM (sk=1), RMSNorm, and 8-GPU Argmax
; ============================================================================

; cb_disp_gemm_bf16(edi=g, rsi=C_out, rdx=A_bf16, rcx=B_bf16, r8d=M, r9d=N, [rsp+8]=K)
%ifdef CB_D3
; Override only the launch image and geometry. Input argument bytes and
; stock destinations stay unchanged. Read shape from CPU state, never VRAM.
%macro D3_SET_KG 5 ; CK, N, SK, KG, LDS
    imul    eax, edi, CK_COUNT
    lea     r11, [cb_kern_va]
    mov     rsi, [r11 + rax*8 + %1*8]
    mov     ecx, ((%2/16)*%3*32)
    mov     r8d, ((%3/%4)*32)
    mov     r9d, %5
%endmacro
%macro D3_SET 4 ; CK, N, SK, LDS
    D3_SET_KG %1, %2, %3, 1, %4
%endmacro
%endif

cb_disp_gemm_bf16:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     ebx, edi                ; g
    mov     r12, rsi                ; C_out
    mov     r13, rdx                ; A_bf16
    mov     r14, rcx                ; B_bf16
    mov     [rsp + 0], r8d          ; M
    mov     [rsp + 4], r9d          ; N
    mov     eax, [rsp + 24 + 40 + 8] ; K (5 pushes=40, sub=24, ret=8)
    mov     [rsp + 8], eax

    mov     edi, ebx
    mov     esi, CK_GEMM_BF16_N128
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx       ; M
    mov     edx, [rsp + 4]
    mov     [rax + 0x1C], edx       ; N
    mov     r8d, [rsp + 8]
    mov     [rax + 0x20], r8d       ; K
    mov     dword [rax + 0x24], 1   ; split_k = 1
    mov     qword [rax + 0x28], 0

    ; grid_x = ((M+15)>>4) * ((N+127)>>7) * 128
    add     ecx, 15
    shr     ecx, 4
    add     edx, 127
    shr     edx, 7
    imul    ecx, edx
    shl     ecx, 7
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; High-BW Dense BF16 TDM GEMM (M_TILE=32, N_TILE=128, dynamic Split-K, opt BF16)
; cb_disp_gemm_bf16_opt(edi=g, rsi=C_out, rdx=A_bf16, rcx=B_bf16,
; r8d=M, r9d=N, [rsp+8]=K, [rsp+16]=out_bf16)
; ============================================================================
cb_disp_gemm_bf16_opt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32
    ; [rsp+0]=M, [rsp+4]=N, [rsp+8]=K, [rsp+12]=out_bf16, [rsp+16]=sk, [rsp+20]=base_wgs
    mov     ebx, edi                ; g
    mov     r12, rsi                ; C_out
    mov     r13, rdx                ; A_bf16
    mov     r14, rcx                ; B_bf16
    mov     [rsp + 0], r8d          ; M
    mov     [rsp + 4], r9d          ; N
    ; 6 pushes = 48, sub 32 = 80, ret = 8 -> arg7 at [rsp+88], arg8 at [rsp+96]
    mov     eax, [rsp + 88]
    mov     [rsp + 8], eax          ; K
    mov     eax, [rsp + 96]
    mov     dword [rsp + 28], 0     ; no_reduce = 0
    cmp     eax, 2
    jne     .ob_ok
    mov     dword [rsp + 28], 1     ; out_bf16==2 -> F32 partials only, skip reduce_splitk & return sk!
    xor     eax, eax
.ob_ok:
    mov     [rsp + 12], eax         ; out_bf16 (0=F32, 1=BF16)

    ; Select M_TILE=64, N_TILE=64 (CK_GEMM_BF16_M64_N64, 27 KiB LDS -> 2 WGs/CU!) for ALL M >= 48!
    ; At M=512: qkvg (N=2304) gets 288 WGs at sk=1 (ZERO k_cb_reduce_splitk!),
    ; B_rtr (N=768) gets 192 WGs at sk=2 (2x less Split-K traffic!).
    ; M_TILE=32, N_TILE=128 (CK_GEMM_BF16_M32) when M >= 24, else M_TILE=16.
    ; [rsp+24] = tile_mode (0=M16_N128, 1=M32, 2=M64_N128, 3=M64_N64, 4=M64_N64_AB, 5=M16_N64_AB)
    mov     ecx, [rsp + 0]
%ifdef MS_SPX_TP4
    ; Empirically optimal 256-CU gfx1250 SPX BF16 tile selection (cold HBM4 rotating B pool):
    ; - M <= 16 (or rtr_pexp N<=1280 & M<=64) with N%64==0: M16_N64_AB (96 VGPRs, 34.5 KiB LDS, f=0/1!)
    ; - M >= 17 with N%64==0 & K>=128 & (out_bf16==0 || (M<=192 && N==8192)): M64_N64_AB (sk>=2 when out_bf16=1!)
    ; - Fallback (e.g. N%64!=0 LM head): M16_N128 / M64_N128 / M64_N64
    test    dword [rsp + 4], 63
    jnz     .tp4_non_ab
    cmp     ecx, 17
    jl      .use_m16_ab
    cmp     dword [rsp + 4], 1280
    ja      .tp4_chk_m64_ab
    cmp     ecx, 64
    jbe     .use_m16_ab
.tp4_chk_m64_ab:
    cmp     dword [rsp + 8], 128
    jb      .tp4_non_ab
    cmp     dword [rsp + 12], 0
    jne     .tp4_chk_o
    ; Opt-in v21 (PLASM_V21_MAIN_HIGHM=1): Large-M F32 GEMM (M>=512, N>=4096, N%128==0) -> 128x128 4-wave BIG_AB
    cmp     dword [cb_v21_main_highm_en], 0
    je      .use_m64_ab
    cmp     ecx, 512
    jb      .use_m64_ab
    cmp     dword [rsp + 4], 4096
    jb      .use_m64_ab
    test    dword [rsp + 4], 127
    jnz     .use_m64_ab
    jmp     .use_big_ab
.tp4_chk_o:
    cmp     ecx, 192
    ja      .tp4_non_ab
    cmp     dword [rsp + 4], 8192
    je      .use_m64_ab
.tp4_non_ab:
    cmp     ecx, 17
    jl      .use_m16
    cmp     dword [rsp + 4], 8192
    jae     .use_m64_n128
    cmp     dword [rsp + 4], 2048
    jne     .use_m64_n64
    cmp     ecx, 256
    jae     .use_m64_n128
    jmp     .use_m64_n64
.use_big_ab:
    mov     dword [rsp + 24], 6
    add     ecx, 127
    shr     ecx, 7                  ; m_tiles = (M + 127) >> 7
    mov     edx, [rsp + 4]
    shr     edx, 7                  ; n_tiles = N >> 7 (N % 128 == 0)
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
    jmp     .wgs_ready
.use_m16_ab:
    mov     dword [rsp + 24], 5
    add     ecx, 15
    shr     ecx, 4                  ; m_tiles = (M + 15) >> 4
    mov     edx, [rsp + 4]
    add     edx, 63
    shr     edx, 6                  ; n_tiles = (N + 63) >> 6
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
    jmp     .wgs_ready
.use_m64_ab:
    mov     dword [rsp + 24], 4
    add     ecx, 63
    shr     ecx, 6                  ; m_tiles = (M + 63) >> 6
    mov     edx, [rsp + 4]
    add     edx, 63
    shr     edx, 6                  ; n_tiles = (N + 63) >> 6
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
    jmp     .wgs_ready
%else
    cmp     ecx, 48
    jl      .chk_m32
    jmp     .use_m64_n64
%endif
.use_m64_n128:
    mov     dword [rsp + 24], 2
    add     ecx, 63
    shr     ecx, 6                  ; m_tiles = (M + 63) >> 6
    jmp     .mtiles_n128
.use_m64_n64:
    mov     dword [rsp + 24], 3
    add     ecx, 63
    shr     ecx, 6                  ; m_tiles = (M + 63) >> 6
    mov     edx, [rsp + 4]
    add     edx, 63
    shr     edx, 6                  ; n_tiles = (N + 63) >> 6
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
    jmp     .wgs_ready
.chk_m32:
    cmp     ecx, 24
    jl      .use_m16
    mov     dword [rsp + 24], 1
    add     ecx, 31
    shr     ecx, 5                  ; m_tiles = (M + 31) >> 5
    jmp     .mtiles_n128
.use_m16:
    mov     dword [rsp + 24], 0
    add     ecx, 15
    shr     ecx, 4                  ; m_tiles = (M + 15) >> 4
.mtiles_n128:
    mov     edx, [rsp + 4]
    add     edx, 127
    shr     edx, 7
    imul    ecx, edx
    mov     [rsp + 20], ecx         ; base_wgs
.wgs_ready:

    ; Dynamic split_k selection: target >= 160 WGs when tile_mode == 2 && K >= 4096,
    ; else target >= 96 WGs across 96 CUs.
    mov     r15d, 1                 ; sk = 1
    ; Check (M * N) % 256 == 0 (required by k_cb_reduce_splitk)
    mov     eax, [rsp + 0]
    imul    eax, [rsp + 4]
    test    eax, 255
    jnz     .sk_chosen
    mov     ebp, eax                ; ebp = total_elems = M * N
%ifdef MS_SPX_TP4
    ; Cold HBM4 optimal target on 256-CU gfx1250 SPX: target >= 512 WGs (capped at sk <= 8)
    ; For 4-wave BIG_AB (mode 6), target >= 256 WGs (sk=2 at M=512, sk=1 at M>=896!)
    mov     r10d, 512
    cmp     dword [rsp + 24], 6
    jne     .sk_try
    mov     r10d, 256
%else
    mov     r10d, 96
    cmp     dword [rsp + 24], 2
    jb      .sk_try
    cmp     dword [rsp + 8], 4096
    jb      .sk_try
    mov     r10d, 192
%endif
.sk_try:
    mov     eax, ecx
    imul    eax, r15d
    cmp     eax, r10d
    jge     .sk_chosen
%ifdef MS_SPX_TP4
    cmp     r15d, 8
    jl      .sk_cap_ok
    cmp     r15d, 16
    jge     .sk_chosen
    ; Allow sk=16 for M16_AB_SK when base_wgs*sk < 256 (e.g. rtr_preexp N=1280 M<=16 -> 320 WGs)
    cmp     dword [rsp + 24], 5
    jne     .sk_chosen
    cmp     eax, 256
    jge     .sk_chosen
.sk_cap_ok:
%else
    cmp     r15d, 16
    jge     .sk_chosen
%endif
    ; Check K % (64 * sk * 2) == 0 (and K >= 128 * (2 * sk) for M64_N64_AB & M16_N64_AB_SK)
    mov     edx, r15d
    shl     edx, 7                  ; 128 * sk = 64 * (2 * sk)
    dec     edx
    test    [rsp + 8], edx
    jnz     .sk_chosen
    cmp     dword [rsp + 24], 4
    jb      .sk_ab_ok
    mov     edx, r15d
    shl     edx, 8                  ; 256 * sk = 128 * (2 * sk)
    cmp     [rsp + 8], edx
    jb      .sk_chosen
.sk_ab_ok:
    ; Check total_elems * (2 * sk) * 4 <= sk_partials budget (48 MiB TP4 / 32 MiB TP8)
    mov     eax, ebp
    imul    eax, r15d
    shl     eax, 3                  ; total_elems * (2 * sk) * 4
%ifdef MS_SPX_TP4
    cmp     eax, (96 * 1024 * 1024)
%else
    cmp     eax, (32 * 1024 * 1024)
%endif
    ja      .sk_chosen
    shl     r15d, 1
    jmp     .sk_try
.sk_chosen:
    mov     [rsp + 16], r15d        ; sk

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax                ; rbp = CbGpuWs*

    mov     edi, ebx
%ifndef N128SA_OFF
    ; M < 24: split-A n128 kernel (each wave stages one quarter of the 16-row A tile in LDS;
    ; same WMMA chain, K order, partial stores and grid -> bit-exact).
    mov     esi, CK_GEMM_BF16_N128_SA
%else
    mov     esi, CK_GEMM_BF16_N128
%endif
    cmp     dword [rsp + 24], 0
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M32
    cmp     dword [rsp + 24], 1
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M64
    cmp     dword [rsp + 24], 2
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M64_N64
%ifdef MS_SPX_TP4
    cmp     dword [rsp + 24], 3
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M64_AB
    cmp     dword [rsp + 24], 4
    je      .got_kid
    mov     esi, CK_GEMM_BF16_BIG_AB
    cmp     dword [rsp + 24], 6
    je      .got_kid
    mov     esi, CK_GEMM_BF16_M16_AB
    cmp     dword [rsp + 16], 1
    jle     .got_kid
    ; Single-pass self-reducing atomic Split-K (eliminates k_cb_reduce_splitk + AQL barrier)
    mov     esi, CK_GEMM_BF16_M16_AB_SK
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     [rax + 0x00], r12       ; final C_out
    mov     [rax + 0x08], r13       ; A
    mov     [rax + 0x10], r14       ; B
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx       ; M
    mov     ecx, [rsp + 4]
    mov     [rax + 0x1C], ecx       ; N
    mov     ecx, [rsp + 8]
    mov     [rax + 0x20], ecx       ; K
    mov     ecx, [rsp + 16]
    mov     [rax + 0x24], ecx       ; split_k
    mov     ecx, [rsp + 12]
    mov     [rax + 0x28], ecx       ; flags = out_bf16
    mov     dword [rax + 0x2C], 0
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x30], rdx       ; sk_partials
    mov     rdx, [rbp + CbGpuWs.sk_tile_done]
    mov     [rax + 0x38], rdx       ; tile_done (self-resetting)

    mov     ecx, [rsp + 20]
    imul    ecx, [rsp + 16]
    shl     ecx, 5                  ; base_wgs * sk * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    mov     r9d, 34560
%ifdef CB_D3
    test    dword [cb_d3_mode], 3
    jz      .d3_keep
    mov     eax, [rsp]
    dec     eax
    cmp     eax, 7
    ja      .d3_keep
    cmp     dword [rsp + 12], 0
    jne     .d3_keep
    cmp     dword [rsp + 8], 8192
    jne     .d3_keep
    cmp     dword [rsp + 4], 1280
    jne     .d3_maybe_qkv
    test    dword [cb_d3_mode], 1
    jz      .d3_keep
    cmp     dword [rsp + 16], 16
    jne     .d3_keep
    D3_SET  CK_D3_PRE, 1280, 16, 118784
    jmp     .d3_keep
.d3_maybe_qkv:
    test    dword [cb_d3_mode], 2
    jz      .d3_keep
    cmp     dword [rsp + 4], 4608
    jne     .d3_keep
    cmp     dword [rsp + 16], 8
    jne     .d3_keep
%ifdef MS_SPX_TP4
    cmp     dword [cb_v15_qkv_wide_act], 0
    jne     .d3_qkv_wide
%endif
    D3_SET  CK_D3_QKV, 4608, 8, 59392
%ifdef MS_SPX_TP4
    jmp     .d3_keep
.d3_qkv_wide:
    D3_SET  CK_V15_QKV_WIDE, 4608, 8, 108544
%endif
.d3_keep:
%endif
    call    kfd_mgpu_enqueue
    mov     eax, 1                  ; M16_AB_SK / D3 / V15_QKV_WIDE self-reduced into C_out!
    jmp     .opt_done
%else
    ; A2 and B4 produce F32. The AB kernel uses the same tile and split-K
    ; partition, with one wave per tile and three pairs of LDS panels.
    cmp     dword [rsp + 12], 0
    jne     .got_kid
    cmp     dword [rsp + 8], MS_HIDDEN
    jne     .got_kid
    cmp     dword [rsp + 4], (2 * MS_Q_DIM_PER_GPU + 2 * MS_KV_DIM_PER_GPU)
    je      .use_ab
    cmp     dword [rsp + 4], (256 + MS_PRE_EXP_PER_GPU)
    jne     .got_kid
.use_ab:
    mov     dword [rsp + 24], 4
    mov     esi, CK_GEMM_BF16_M64_AB
%endif
.got_kid:
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    ; Determine C_out and flags:
    ; If sk == 1 && use_m32 == 1: write directly to C_out with flags = out_bf16 (ZERO k_f32_to_bf16!)
    ; Else if sk == 1 && out_bf16 == 0: write directly to C_out with flags = 0
    ; Else: write F32 partials to ws.sk_partials with flags = 0
    cmp     dword [rsp + 16], 1
    jne     .use_partials
    cmp     dword [rsp + 24], 0
    jne     .direct_m32
    cmp     dword [rsp + 12], 0
    jne     .use_partials
    mov     [rax + 0x00], r12
    mov     qword [rax + 0x28], 0
    jmp     .ka_rest
.direct_m32:
    mov     [rax + 0x00], r12
    mov     ecx, [rsp + 12]
    mov     [rax + 0x28], ecx       ; flags = out_bf16 (0=F32, 1=BF16)
    mov     dword [rax + 0x2C], 0
    jmp     .ka_rest
.use_partials:
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x28], 0
.ka_rest:
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx       ; M
    mov     ecx, [rsp + 4]
    mov     [rax + 0x1C], ecx       ; N
    mov     ecx, [rsp + 8]
    mov     [rax + 0x20], ecx       ; K
    mov     ecx, [rsp + 16]
    mov     [rax + 0x24], ecx       ; split_k

    ; grid_x = base_wgs * sk * block_x (32 for AB, 64 for M64_N64, 128 otherwise)
    mov     ecx, [rsp + 20]
    imul    ecx, [rsp + 16]
    cmp     dword [rsp + 24], 6
    je      .enq_big_ab
    cmp     dword [rsp + 24], 5
    je      .enq_m16_ab
    cmp     dword [rsp + 24], 4
    je      .enq_ab
    cmp     dword [rsp + 24], 3
    je      .enq_n64
    ja      .enq_ab
    shl     ecx, 7
    mov     r8d, 128
    mov     r9d, 55296
    jmp     .enq_do
.enq_big_ab:
    shl     ecx, 7
    mov     r8d, 128
    mov     r9d, 147456   ; main 16fce6a NSTAGE=4 big_ab
    jmp     .enq_do
.enq_m16_ab:
    shl     ecx, 5
    mov     r8d, 32
    mov     r9d, 34560
    jmp     .enq_do
.enq_ab:
    shl     ecx, 5
    mov     r8d, 32
    mov     r9d, 55296
    jmp     .enq_do
.enq_n64:
    shl     ecx, 6
    mov     r8d, 64
    mov     r9d, 27648
.enq_do:
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    call    kfd_mgpu_enqueue

    ; If sk > 1: dispatch k_cb_reduce_splitk unless caller requested raw partials (no_reduce==1)
    cmp     dword [rsp + 16], 1
    jg      .chk_reduce_sk
    mov     eax, 1
    ; If use_m32 == 1: BF16 output already written directly by k_cb_gemm_bf16_m32_n128_tdm!
    cmp     dword [rsp + 24], 0
    jne     .opt_done
    ; If sk == 1 && out_bf16 == 1 && use_m32 == 0: dispatch k_f32_to_bf16
    cmp     dword [rsp + 12], 0
    je      .opt_done

    mov     edi, ebx
    mov     esi, CK_F32_TO_BF16
    call    cb_get_kern
    mov     r15, rax
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     [rax + 0x00], r12
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x08], rdx
    mov     ecx, [rsp + 0]
    imul    ecx, [rsp + 4]
    mov     [rax + 0x10], ecx
    mov     dword [rax + 0x14], 0
    mov     qword [rax + 0x18], 0
    shr     ecx, 1
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    mov     eax, 1
    jmp     .opt_done

.chk_reduce_sk:
    cmp     dword [rsp + 28], 0
    je      .do_reduce_sk
    mov     eax, [rsp + 16]         ; return sk to caller for fused Split-K reduction!
    jmp     .opt_done

.do_reduce_sk:

    mov     edi, ebx
    mov     esi, CK_REDUCE_SPLITK
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     [rax + 0x00], r12       ; out_ptr
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x08], rdx       ; partials_ptr
    mov     ecx, [rsp + 0]
    imul    ecx, [rsp + 4]          ; total_elems = M * N
    mov     [rax + 0x10], ecx
    mov     edx, [rsp + 16]
    mov     [rax + 0x14], edx       ; split_k
    mov     edx, [rsp + 12]
    mov     [rax + 0x18], edx       ; out_bf16
    mov     dword [rax + 0x1C], 0

    ; grid_x = ((total_elems + 255) >> 8) * 64 = (total_elems >> 8) << 6
    add     ecx, 255
    shr     ecx, 8
    shl     ecx, 6
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    mov     eax, 1                  ; reduced into C_out!

.opt_done:
    add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Dynamic per-row BF16 -> OCP FP8 E4M3 Activation Quantizer
; cb_disp_quant_bf16_to_fp8(edi=g, rsi=out_fp8, rdx=out_sc, rcx=in_bf16,
; r8d=M, r9d=K)
; ============================================================================
cb_disp_quant_bf16_to_fp8:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     [rsp + 0], r8d
    mov     [rsp + 4], r9d

    mov     edi, ebx
    call    df_get_fp8_quant_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     [rax + 0x00], r12
    mov     [rax + 0x08], r13
    mov     [rax + 0x10], r14
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx
    mov     edx, [rsp + 4]
    mov     [rax + 0x1C], edx

    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ============================================================================
; High-BW Native FP8 WMMA TDM GEMM (M_TILE=64, N_TILE=128, K_TILE=128 FP8)
; cb_disp_gemm_fp8_opt(edi=g, rsi=C_out, rdx=A_fp8, rcx=B_fp8,
; r8d=M, r9d=N, [rsp+8]=K, [rsp+16]=out_bf16,
; [rsp+24]=scale_B, [rsp+32]=scale_A)
; ============================================================================
cb_disp_gemm_fp8_opt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; [rsp+0]=M, [rsp+4]=N, [rsp+8]=K, [rsp+12]=out_bf16, [rsp+16]=sk, [rsp+20]=base_wgs
    ; [rsp+24]=scale_B, [rsp+32]=scale_A
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     [rsp + 0], r8d
    mov     [rsp + 4], r9d
    ; 6 pushes=48, sub 48=96, ret=8 -> args at +104, +112, +120, +128
    mov     eax, [rsp + 104]
    mov     [rsp + 8], eax          ; K
    mov     eax, [rsp + 112]
    mov     [rsp + 12], eax         ; out_bf16
    mov     rax, [rsp + 120]
    mov     [rsp + 24], rax         ; scale_B
    mov     rax, [rsp + 128]
    mov     [rsp + 32], rax         ; scale_A

    ; Under MS_SPX_TP4 select triple-buffered TDM A+B FP8 ([rsp+40]: 2=M16_N64_AB, 1=M64_N64_AB):
    ;   - M <= 16: M16_N64_AB (96 VGPRs, 34.5 KiB LDS -> wins every DFlash2 shape by 2.5-3.0x!)
    ;   - M <= 64 & N <= 8192 & K != 7168 (df_conv, df_qkv, df_oproj): M16_N64_AB
    ;   - All other M >= 17: M64_N64_AB (beats M64_N128 across all cold shapes!)
    mov     dword [rsp + 40], 1
%ifdef MS_SPX_TP4
    ; Under TP4: M16_N64_AB for all M <= 64 (full Split-K across df_conv, df_qkv, df_oproj, df_gu, df_down!)
    mov     dword [rsp + 40], 1
    cmp     dword [rsp + 0], 64
    ja      .fp8_pick_done
.fp8_pick_m16:
    mov     dword [rsp + 40], 2
.fp8_pick_done:
%endif
    mov     ecx, [rsp + 0]
%ifdef MS_SPX_TP4
    cmp     dword [rsp + 40], 2
    jne     .fp8_mt64
    add     ecx, 15
    shr     ecx, 4
    jmp     .fp8_mt_ok
.fp8_mt64:
    add     ecx, 63
    shr     ecx, 6
.fp8_mt_ok:
    mov     edx, [rsp + 4]
    add     edx, 63
    shr     edx, 6
%else
    add     ecx, 63
    shr     ecx, 6
    mov     edx, [rsp + 4]
    add     edx, 63
    shr     edx, 6
%endif
    imul    ecx, edx
    mov     [rsp + 20], ecx

    ; Dynamic split_k: target >= 512 WGs (capped at sk <= 8) in TP4 cold HBM4, >= 96 in TP8
    mov     r15d, 1
    mov     eax, [rsp + 0]
    imul    eax, [rsp + 4]
%ifdef MS_SPX_TP4
    test    eax, 3                  ; k_cb_reduce_splitk supports any total_elems % 4 == 0 (e.g. N=2576!)
%else
    test    eax, 255
%endif
    jnz     .fsk_done
    mov     ebp, eax                ; total_elems = M * N
%ifdef MS_SPX_TP4
    mov     r10d, 512
%else
    mov     r10d, 96
%endif
.fsk_try:
    mov     eax, ecx
    imul    eax, r15d
    cmp     eax, r10d
    jge     .fsk_done
%ifdef MS_SPX_TP4
    cmp     r15d, 8
%else
    cmp     r15d, 16
%endif
    jge     .fsk_done
    ; Check K % (128 * sk * 2) == 0
    mov     edx, r15d
    shl     edx, 8                  ; 256 * sk
    dec     edx
    test    [rsp + 8], edx
    jnz     .fsk_done
    ; Check total_elems * (2 * sk) * 4 <= 48 MiB TP4 / 32 MiB TP8
    mov     eax, ebp
    imul    eax, r15d
    shl     eax, 3
%ifdef MS_SPX_TP4
    cmp     eax, (96 * 1024 * 1024)
%else
    cmp     eax, (32 * 1024 * 1024)
%endif
    ja      .fsk_done
    shl     r15d, 1
    jmp     .fsk_try
.fsk_done:
    mov     [rsp + 16], r15d

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    mov     edi, ebx
%ifdef MS_SPX_TP4
    mov     esi, CK_GEMM_FP8_M64_AB
    cmp     dword [rsp + 40], 2
    jne     .fp8_got_kid
    mov     esi, CK_GEMM_FP8_M16_AB
    cmp     dword [rsp + 16], 1
    jle     .fp8_got_kid
    ; Single-pass self-reducing atomic Split-K FP8 (eliminates k_cb_reduce_splitk + AQL barrier)
    call    cb_pick_ck77_kid
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     [rax + 0x00], r12       ; final C_out
    mov     [rax + 0x08], r13       ; A_fp8
    mov     [rax + 0x10], r14       ; B_fp8
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx       ; M
    mov     ecx, [rsp + 4]
    mov     [rax + 0x1C], ecx       ; N
    mov     ecx, [rsp + 8]
    mov     [rax + 0x20], ecx       ; K
    mov     ecx, [rsp + 16]
    mov     [rax + 0x24], ecx       ; split_k
    mov     ecx, [rsp + 12]
    mov     [rax + 0x28], ecx       ; flags = out_bf16
    mov     dword [rax + 0x2C], 0
    mov     rdx, [rsp + 24]
    mov     [rax + 0x30], rdx       ; scale_B
    mov     rdx, [rsp + 32]
    mov     [rax + 0x38], rdx       ; scale_A
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x40], rdx       ; sk_partials
    mov     rdx, [rbp + CbGpuWs.sk_tile_done]
    mov     [rax + 0x48], rdx       ; tile_done (self-resetting)

    mov     ecx, [rsp + 20]
    imul    ecx, [rsp + 16]
    shl     ecx, 5                  ; base_wgs * sk * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    mov     r9d, 34560
    call    kfd_mgpu_enqueue
    jmp     .fp8_done
.fp8_got_kid:
%else
    mov     esi, CK_GEMM_FP8_M64_N64
    mov     dword [rsp + 40], 64   ; threads per M64 x N64 tile
    cmp     dword [rsp + 0], 256
    jb      .fp8_dispatch
    mov     edx, [rsp + 16]
    shl     edx, 7
    dec     edx
    test    [rsp + 8], edx         ; 128 FP8 elements per TDM row
    jnz     .fp8_dispatch
    mov     esi, CK_GEMM_FP8_M64_AB
    mov     dword [rsp + 40], 32
.fp8_dispatch:
%endif
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    cmp     dword [rsp + 16], 1
    jne     .fp8_partials
    mov     [rax + 0x00], r12       ; direct C_out
    mov     ecx, [rsp + 12]
    mov     [rax + 0x28], ecx       ; flags = out_bf16 (0=F32, 1=BF16)
    mov     dword [rax + 0x2C], 0
    jmp     .fp8_ka_rest
.fp8_partials:
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x28], 0
.fp8_ka_rest:
    mov     [rax + 0x08], r13       ; A_fp8
    mov     [rax + 0x10], r14       ; B_fp8
    mov     ecx, [rsp + 0]
    mov     [rax + 0x18], ecx       ; M
    mov     ecx, [rsp + 4]
    mov     [rax + 0x1C], ecx       ; N
    mov     ecx, [rsp + 8]
    mov     [rax + 0x20], ecx       ; K
    mov     ecx, [rsp + 16]
    mov     [rax + 0x24], ecx       ; split_k
    mov     rdx, [rsp + 24]
    mov     [rax + 0x30], rdx       ; scale_B
    mov     rdx, [rsp + 32]
    mov     [rax + 0x38], rdx       ; scale_A

    mov     ecx, [rsp + 20]
    imul    ecx, [rsp + 16]
%ifdef MS_SPX_TP4
    shl     ecx, 5
    mov     r8d, 32
    mov     r9d, 55296
    cmp     dword [rsp + 40], 2
    jne     .fp8_enq_go
    mov     r9d, 34560
.fp8_enq_go:
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
%else
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, [rsp + 40]
    imul    ecx, r8d
    mov     r9d, 27648
    cmp     r8d, 32
    jne     .fp8_launch
    mov     r9d, 55296
.fp8_launch:
%endif
    call    kfd_mgpu_enqueue

    cmp     dword [rsp + 16], 1
    jle     .fp8_done

    ; Reduce Split-K partials -> C_out (F32 or BF16)
    mov     edi, ebx
    mov     esi, CK_REDUCE_SPLITK
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     [rax + 0x00], r12
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x08], rdx
    mov     ecx, [rsp + 0]
    imul    ecx, [rsp + 4]
    mov     [rax + 0x10], ecx
    mov     edx, [rsp + 16]
    mov     [rax + 0x14], edx
    mov     edx, [rsp + 12]
    mov     [rax + 0x18], edx
    mov     dword [rax + 0x1C], 0

    add     ecx, 255
    shr     ecx, 8
    shl     ecx, 6
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

.fp8_done:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Zero-Barrier Lamport BF16 Packed XGMI Collectives + Fused Epilogues!
; Eliminates ALL 372 cb_xgmi_barrier calls/step (0 barriers/layer!)
; 3-slot rotating P2P inbox ring with immediate self-clear -> 100% safe for
; variable M (1..1024) and 100% deadlock-free!
; ============================================================================

; cb_next_rs_slot -> eax = slot << 26 (TP4: 64 MiB/slot) | slot << 25 (TP8: 32 MiB/slot)
cb_next_rs_slot:
    mov     eax, [cb_lamp_rs_slot]
    lea     ecx, [eax + 1]
    cmp     ecx, 3
    jb      .ok
    xor     ecx, ecx
.ok:
    mov     [cb_lamp_rs_slot], ecx
%ifdef MS_SPX_TP4
    shl     eax, 26
%else
    shl     eax, 25
%endif
    ret

; cb_next_ag_slot -> eax = slot << 26 (TP4: 64 MiB/slot) | slot << 25 (TP8: 32 MiB/slot)
cb_next_ag_slot:
    mov     eax, [cb_lamp_ag_slot]
    lea     ecx, [eax + 1]
    cmp     ecx, 3
    jb      .ok
    xor     ecx, ecx
.ok:
    mov     [cb_lamp_ag_slot], ecx
%ifdef MS_SPX_TP4
    shl     eax, 26
%else
    shl     eax, 25
%endif
    ret

; cb_next_ssq_slot -> eax = cur_ssq_off (slot*2048), edx = clr_ssq_off (((slot+2)%3)*2048)
cb_next_ssq_slot:
    mov     eax, [cb_ssq_slot]
    lea     ecx, [eax + 1]
    cmp     ecx, 3
    jb      .s_ok
    xor     ecx, ecx
.s_ok:
    mov     [cb_ssq_slot], ecx
    lea     edx, [eax + 2]
    cmp     edx, 3
    jb      .c_ok
    sub     edx, 3
.c_ok:
    shl     eax, 11                 ; * 2048
    shl     edx, 11                 ; * 2048
    ret

; cb_lamp_rs_push_ag(edi = M, esi = col_shift, edx = rs_slot_off, ecx = ag_slot_off)
; Stage 1: k_cb_lamp_push_rs_bf16 (non-blocking 7-peer push)
; Stage 2: k_cb_lamp_rs_push_ag_bf16 (poll RS + det 0..7 reduce -> local p2p_b + 7-peer AG push + clear RS)
cb_lamp_rs_push_ag:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; col_shift
    mov     [rsp + 0], edx          ; rs_slot_off
    mov     [rsp + 4], ecx          ; ag_slot_off

    ; Stage 1: Push local cb_p2p_a[g] slices -> peers' cb_lamp_rs[p]
    xor     ebx, ebx
.push_lp:
    cmp     ebx, [g_n_gpus]
    jge     near .rs_stage
    mov     edi, ebx
    mov     esi, CK_LAMP_PUSH_RS
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     ecx, ecx
.cp1:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp1
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     [rax + 0x48], ebx
    mov     [rax + 0x4C], r12d
    mov     [rax + 0x50], r13d
    mov     edx, [rsp + 0]
    mov     [rax + 0x54], edx
    mov     qword [rax + 0x58], 0

    mov     ecx, r12d
    test    r13d, r13d
    jz      .p_sh0
    shl     ecx, 1
.p_sh0:
%ifdef MS_SPX_TP4
    shl     ecx, 7
%else
    shl     ecx, 6
%endif
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel
    inc     ebx
    jmp     .push_lp

.rs_stage:
    ; Stage 2: Poll RS inbox + det 0..7 sum -> local cb_p2p_b[g] + push peers' cb_lamp_ag[p] + clear RS
    xor     ebx, ebx
.rs_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, CK_LAMP_RS_PUSH_AG
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    xor     ecx, ecx
.cp2:
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp2
    mov     rdx, [cb_lamp_rs + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x48], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x50], rdx
    mov     [rax + 0x58], ebx
    mov     [rax + 0x5C], r12d
    mov     [rax + 0x60], r13d
    mov     edx, [rsp + 0]
    mov     [rax + 0x64], edx
    mov     edx, [rsp + 4]
    mov     [rax + 0x68], edx
    mov     dword [rax + 0x6C], 0
    mov     qword [rax + 0x70], 0  ; lamp_err = NULL (no error word on Muse)

    mov     ecx, r12d
    test    r13d, r13d
    jz      .r_sh0
    shl     ecx, 1
.r_sh0:
%ifdef MS_SPX_TP4
    shl     ecx, 7
%else
    shl     ecx, 6
%endif
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .rs_lp

.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_lamp_push_ag(edi = M, esi = col_shift, edx = ag_slot_off)
; Non-blocking 7-peer AG push from cb_p2p_a[g] -> cb_lamp_ag[p]
cb_lamp_push_ag:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi               ; M
    mov     r13d, esi               ; col_shift
    mov     r15d, edx               ; ag_slot_off

    xor     ebx, ebx
.lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, CK_LAMP_PUSH_AG
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     ecx, ecx
.cp:
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     [rax + 0x48], ebx
    mov     [rax + 0x4C], r12d
    mov     [rax + 0x50], r13d
    mov     [rax + 0x54], r15d
    mov     qword [rax + 0x58], 0

    mov     ecx, r12d
    test    r13d, r13d
    jz      .sh0
    shl     ecx, 1
.sh0:
%ifdef MS_SPX_TP4
    shl     ecx, 7
%else
    shl     ecx, 6
%endif
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel
    inc     ebx
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_ar_attn_tail_bf16_nopush(edi = M, esi = il, edx = rs_slot_off)
; ZERO-BARRIER Lamport 8K BF16 RS+AG+AttnTail (push_rs already fused into o_proj!)
cb_ar_attn_tail_bf16_nopush:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; il
    mov     [rsp + 0], edx          ; rs_slot_off
    call    cb_next_ag_slot
    mov     [rsp + 4], eax          ; ag_slot_off

    ; Stage 2 only: Poll RS inbox + det 0..7 sum -> local cb_p2p_b[g] + push peers' cb_lamp_ag[p] + clear RS
    xor     ebx, ebx
.rs_lp:
    cmp     ebx, [g_n_gpus]
    jge     .ag_stage
    mov     edi, ebx
    mov     esi, CK_LAMP_RS_PUSH_AG
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    xor     ecx, ecx
.cp2:
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp2
    mov     rdx, [cb_lamp_rs + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x48], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x50], rdx
    mov     [rax + 0x58], ebx
    mov     [rax + 0x5C], r12d
    mov     dword [rax + 0x60], 1   ; col_shift = 1 (8K)
    mov     edx, [rsp + 0]
    mov     [rax + 0x64], edx
    mov     edx, [rsp + 4]
    mov     [rax + 0x68], edx
    mov     dword [rax + 0x6C], 0
    mov     qword [rax + 0x70], 0  ; lamp_err = NULL (no error word on Muse)

    mov     ecx, r12d
%ifdef MS_SPX_TP4
    shl     ecx, 8                  ; (M << 2) * 64 (4 chunks/tok in TP4)
%else
    shl     ecx, 7                  ; (M << 1) * 64
%endif
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .rs_lp

.ag_stage:
    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     esi, CK_LAMP_AG_ATTN_TAIL
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_attn]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + MuseLayer.pre_ffn_norm]
    mov     [rax + 0x28], rdx
    mov     [rax + 0x30], r12d
    mov     dword [rax + 0x34], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x38], MS_RMS_EPS_F32
    mov     dword [rax + 0x3C], MS_INV_RES_TEMP_F32
    mov     [rax + 0x40], ebx
    mov     edx, [rsp + 4]
    mov     [rax + 0x44], edx
    mov     qword [rax + 0x48], 0

    mov     ecx, r12d
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_lamp_bcast8k(edi = M, edx = rs_slot_off)
; 1-Hop direct 4-GPU 8K BF16 broadcast push from cb_p2p_a[g] -> peers' cb_lamp_rs[p] (M <= 64)
cb_lamp_bcast8k:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12d, edi               ; M
    mov     r13d, edx               ; rs_slot_off
    xor     ebx, ebx
.lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    mov     esi, CK_LAMP_BCAST8K
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     ecx, ecx
.cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     [rax + 0x48], ebx
    mov     [rax + 0x4C], r12d
    mov     dword [rax + 0x50], 0
    mov     [rax + 0x54], r13d
    mov     qword [rax + 0x58], 0

    mov     ecx, r12d
    shl     ecx, 10                 ; M * 16 * 64
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel
    inc     ebx
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cb_ar_attn_tail_bf16(edi = M, esi = il)
; ZERO-BARRIER Lamport 8K BF16 AR + post_attn_norm + res_gate_attn + pre_ffn_norm -> ws.x_bf16
cb_ar_attn_tail_bf16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; il

    call    cb_next_rs_slot
    mov     [rsp + 0], eax          ; rs_slot_off

%ifdef MS_SPX_TP4
    ; 1-Hop Direct 4-GPU Lamport AR for M <= 32 (c=1..4)
    cmp     r12d, 32
    ja      .use_2hop
    mov     edi, r12d
    mov     edx, [rsp + 0]
    call    cb_lamp_bcast8k
.ar1_entry:
    xor     ebx, ebx
.ar1_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     esi, CK_LAMP_AR1HOP_ATTN_TAIL
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_rs + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_attn]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + MuseLayer.pre_ffn_norm]
    mov     [rax + 0x28], rdx
    mov     [rax + 0x30], r12d
    mov     dword [rax + 0x34], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x38], MS_RMS_EPS_F32
    mov     dword [rax + 0x3C], MS_INV_RES_TEMP_F32
    mov     [rax + 0x40], ebx
    mov     edx, [rsp + 0]
    mov     [rax + 0x44], edx
    mov     qword [rax + 0x48], 0

    mov     ecx, r12d
    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ar1_lp
.use_2hop:
%endif
    call    cb_next_ag_slot
    mov     [rsp + 4], eax          ; ag_slot_off

    mov     edi, r12d
    mov     esi, 1                  ; col_shift = 1 (1024/GPU, 8K)
    mov     edx, [rsp + 0]
    mov     ecx, [rsp + 4]
    call    cb_lamp_rs_push_ag

    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     esi, CK_LAMP_AG_ATTN_TAIL
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_attn]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + MuseLayer.pre_ffn_norm]
    mov     [rax + 0x28], rdx
    mov     [rax + 0x30], r12d
    mov     dword [rax + 0x34], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x38], MS_RMS_EPS_F32
    mov     dword [rax + 0x3C], MS_INV_RES_TEMP_F32
    mov     [rax + 0x40], ebx
    mov     edx, [rsp + 4]
    mov     [rax + 0x44], edx
    mov     qword [rax + 0x48], 0

    mov     ecx, r12d
    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ag_preexp_norm_q4(edi = M, esi = il)
; ZERO-BARRIER Lamport 4K BF16 AG + pre_expert_norm + MXFP4 quant (or BF16 pack for L0/L61)
cb_ag_preexp_norm_q4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; il

    call    cb_next_ag_slot
    mov     [rsp + 0], eax          ; ag_slot_off

    mov     edi, r12d
    xor     esi, esi                ; col_shift = 0 (512/GPU, 4K)
    mov     edx, eax
    call    cb_lamp_push_ag

    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     esi, CK_LAMP_AG_PREEXP_Q4
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx
    cmp     dword [r15 + MuseLayer.quant_type], MS_QUANT_BF16
    je      .is_bf16
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x30], 0   ; mode = 0 (MXFP4)
    jmp     .mode_ok
.is_bf16:
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x10], rdx
    mov     qword [rax + 0x18], 0
    mov     dword [rax + 0x30], 1   ; mode = 1 (BF16)
.mode_ok:
    mov     rdx, [r15 + MuseLayer.pre_expert_norm]
    mov     [rax + 0x20], rdx
    mov     [rax + 0x28], r12d
    mov     dword [rax + 0x2C], MS_RMS_EPS_F32
    mov     [rax + 0x34], ebx
    mov     edx, [rsp + 0]
    mov     [rax + 0x38], edx
    mov     dword [rax + 0x3C], 0

    mov     ecx, r12d
    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ar_moe_bf16_nopush(edi = M, esi = rs_slot_off)
; ZERO-BARRIER Lamport 4K BF16 RS+AG (skips push_rs — already fused into norm_scatter!)
cb_ar_moe_bf16_nopush:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     [rsp + 0], esi          ; rs_slot_off
    call    cb_next_ag_slot
    mov     [rsp + 4], eax          ; ag_slot_off

    ; Stage 2 only: Poll RS inbox + det 0..7 sum -> local cb_p2p_b[g] + push peers' cb_lamp_ag[p] + clear RS
    xor     ebx, ebx
.rs_lp:
    cmp     ebx, [g_n_gpus]
    jge     .ag_stage
    mov     edi, ebx
    mov     esi, CK_LAMP_RS_PUSH_AG
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    xor     ecx, ecx
.cp2:
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .cp2
    mov     rdx, [cb_lamp_rs + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x48], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x50], rdx
    mov     [rax + 0x58], ebx
    mov     [rax + 0x5C], r12d
    mov     dword [rax + 0x60], 0   ; col_shift = 0 (4K)
    mov     edx, [rsp + 0]
    mov     [rax + 0x64], edx
    mov     edx, [rsp + 4]
    mov     [rax + 0x68], edx
    mov     dword [rax + 0x6C], 0
    mov     qword [rax + 0x70], 0  ; lamp_err = NULL (no error word on Muse)

    mov     ecx, r12d
%ifdef MS_SPX_TP4
    shl     ecx, 7                  ; (M << 1) * 64 (2 chunks/tok in TP4)
%else
    shl     ecx, 6                  ; M * 64
%endif
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .rs_lp

.ag_stage:
    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, CK_LAMP_AG_BF16
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x10], rdx
    mov     [rax + 0x18], ebx
    mov     [rax + 0x1C], r12d
    mov     edx, [rsp + 4]
    mov     [rax + 0x20], edx
    mov     dword [rax + 0x24], 0
    mov     qword [rax + 0x28], 0

    mov     ecx, r12d
    shl     ecx, 9                  ; 8 * M * 64
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ar_moe_bf16(edi = M)
; ZERO-BARRIER Lamport 4K BF16 RS + AG -> ws.moe_pre_bf16
cb_ar_moe_bf16:
    push    rbx
    push    rbp
    push    r12
    push    r14
    sub     rsp, 16
    mov     r12d, edi               ; M

    call    cb_next_rs_slot
    mov     [rsp + 0], eax          ; rs_slot_off
    call    cb_next_ag_slot
    mov     [rsp + 4], eax          ; ag_slot_off

    mov     edi, r12d
    xor     esi, esi                ; col_shift = 0 (512/GPU, 4K)
    mov     edx, [rsp + 0]
    mov     ecx, [rsp + 4]
    call    cb_lamp_rs_push_ag

    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, CK_LAMP_AG_BF16
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x10], rdx
    mov     [rax + 0x18], ebx
    mov     [rax + 0x1C], r12d
    mov     edx, [rsp + 4]
    mov     [rax + 0x20], edx
    mov     dword [rax + 0x24], 0
    mov     qword [rax + 0x28], 0

    mov     ecx, r12d
    shl     ecx, 9                  ; 8 * M * 64
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r14
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ag_postffn_tail_bf16(edi = M, esi = il)
; ZERO-BARRIER Lamport 8K BF16 AG + post_ffn_norm + ffn_res_gate + next layer's input_layernorm -> ws.x_bf16
cb_ag_postffn_tail_bf16:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; il

    call    cb_next_ag_slot
    mov     [rsp + 8], eax          ; ag_slot_off

    mov     edi, r12d
    mov     esi, 1                  ; col_shift = 1 (1024/GPU, 8K)
    mov     edx, eax
    call    cb_lamp_push_ag

    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    ; Next layer's input_layernorm (or 0 if il == MS_N_LAYER - 1)
    mov     qword [rsp + 0], 0
    lea     esi, [r13d + 1]
    cmp     esi, MS_N_LAYER
    jge     .no_next
    mov     edi, ebx
    call    st_get_layer
    mov     rdx, [rax + MuseLayer.input_layernorm]
    mov     [rsp + 0], rdx
.no_next:

    mov     edi, ebx
    mov     esi, CK_LAMP_AG_POSTFFN_TAIL
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + MuseLayer.post_ffn_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_ffn]
    mov     [rax + 0x28], rdx
    mov     rdx, [rsp + 0]
    mov     [rax + 0x30], rdx       ; next_inorm_w (0 on last layer)
    mov     [rax + 0x38], r12d
    mov     dword [rax + 0x3C], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x40], MS_RMS_EPS_F32
    mov     dword [rax + 0x44], MS_INV_RES_TEMP_F32
    mov     [rax + 0x48], ebx
    mov     edx, [rsp + 8]
    mov     [rax + 0x4C], edx
    mov     qword [rax + 0x50], 0
    mov     qword [rax + 0x58], 0

    mov     ecx, r12d
    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ag_postffn_tail_bf16_nopush(edi = M, esi = il, edx = ag_slot_off)
; ZERO-BARRIER Lamport 8K BF16 AG + post_ffn_norm + ffn_res_gate + next inorm
; (push_ag ALREADY fused into D2 k_cb_reduce_splitk_push_ag_bf16!)
cb_ag_postffn_tail_bf16_nopush:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; il
    mov     [rsp + 8], edx          ; ag_slot_off

    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     qword [rsp + 0], 0
    lea     esi, [r13d + 1]
    cmp     esi, MS_N_LAYER
    jge     .no_next
    mov     edi, ebx
    call    st_get_layer
    mov     rdx, [rax + MuseLayer.input_layernorm]
    mov     [rsp + 0], rdx
.no_next:

    mov     edi, ebx
    mov     esi, CK_LAMP_AG_POSTFFN_TAIL
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + MuseLayer.post_ffn_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_ffn]
    mov     [rax + 0x28], rdx
    mov     rdx, [rsp + 0]
    mov     [rax + 0x30], rdx
    mov     [rax + 0x38], r12d
    mov     dword [rax + 0x3C], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x40], MS_RMS_EPS_F32
    mov     dword [rax + 0x44], MS_INV_RES_TEMP_F32
    mov     [rax + 0x48], ebx
    mov     edx, [rsp + 8]
    mov     [rax + 0x4C], edx
    mov     qword [rax + 0x50], 0
    mov     qword [rax + 0x58], 0

    mov     ecx, r12d
    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef MS_SPX_TP4
; cb_ar_attn_tail_4wg_tp4(edi = M, esi = il, edx = rs_slot_off)
; 4-WG/token Fused Split-K (sk=4 for M<=16, sk=2 for 17..32) + 1-Hop 8K AR + Attn Tail
cb_ar_attn_tail_4wg_tp4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12d, edi               ; M
    mov     r13d, esi               ; il
    mov     [rsp + 0], edx          ; rs_slot_off
    call    cb_next_ssq_slot
    mov     [rsp + 4], eax          ; cur_ssq_off
    mov     [rsp + 8], edx          ; clr_ssq_off
    mov     eax, 4
    cmp     r12d, 16
    jbe     .ar4w_sk_ok
    mov     eax, 2
.ar4w_sk_ok:
    mov     [rsp + 12], eax         ; sk

    xor     ebx, ebx
.ar4w_lp:
    cmp     ebx, [g_n_gpus]
    jge     .ar4w_done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     esi, CK_LAMP_AR1HOP_ATTN_4WG_TP4
%ifdef MS_SPX_TP4
    cmp     dword [cb_v15_sg_act], 0
    je      .ar4w_no_sg
    cmp     dword [cb_v15_sg_ready], 0
    je      .ar4w_no_sg
    mov     esi, CK_V15_CK78_4WG_SG
    cmp     dword [cb_v15_sg_act], 2
    jne     .ar4w_k_ok
    mov     esi, CK_V15_CK78_4WG_SG_PK
    jmp     .ar4w_k_ok
.ar4w_no_sg:
    cmp     dword [cb_ck78_burst_en], 1
    jb      .ar4w_k_ok
    je      .ar4w_k_burst
    mov     esi, CK_LAMP_AR1HOP_ATTN_4WG_TP4_BURST_MIN
    jmp     .ar4w_k_ok
.ar4w_k_burst:
    mov     esi, CK_LAMP_AR1HOP_ATTN_4WG_TP4_BURST
.ar4w_k_ok:
%endif
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 160
    call    cb_alloc_ka
    xor     edx, edx
.ar4w_cp:
    mov     rcx, [cb_lamp_rs + rdx*8]
    mov     [rax + rdx*8], rcx
    inc     edx
    cmp     edx, 4
    jl      .ar4w_cp
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x20], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x30], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x38], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_attn]
%ifdef MS_SPX_TP4
    cmp     dword [cb_v15_sg_act], 0
    je      .ar4w_rg_ok
    cmp     dword [cb_v15_sg_ready], 0
    je      .ar4w_rg_ok
    mov     rdx, r13
    shl     rdx, 17                 ; il * 2 * 65536 (attn gate table)
    add     rdx, [cb_v15_sg_tbl + rbx*8]
.ar4w_rg_ok:
%endif
    mov     [rax + 0x40], rdx
    mov     rdx, [r15 + MuseLayer.pre_ffn_norm]
    mov     [rax + 0x48], rdx
    mov     rdx, [rbp + CbGpuWs.ssq_scratch]
    mov     [rax + 0x50], rdx
    mov     [rax + 0x58], r12d
    mov     edx, [rsp + 12]
    mov     [rax + 0x5C], edx
    mov     dword [rax + 0x60], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x64], MS_RMS_EPS_F32
    mov     dword [rax + 0x68], MS_INV_RES_TEMP_F32
    mov     [rax + 0x6C], ebx
    mov     edx, [rsp + 0]
    mov     [rax + 0x70], edx
    mov     edx, [rsp + 4]
    mov     [rax + 0x74], edx
    mov     edx, [rsp + 8]
    mov     [rax + 0x78], edx
    mov     dword [rax + 0x7C], 0

    mov     ecx, r12d
    shl     ecx, 10                 ; (4 * M) * 256
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ar4w_lp
.ar4w_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ag_postffn_tail_4wg_tp4(edi = M, esi = il, edx = ag_slot_off, ecx = tap_idx)
; 4-WG/token Fused Split-K (sk=8) + 1-Hop 8K AG + Post-FFN Tail
; tap_idx: -1 = no fused tap (or non-tap layer), 0..4 = fused DFlash2 tap capture on tap layers {1,16,30,44,59}
cb_ag_postffn_tail_4wg_tp4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                 ; [rsp+0]=next_inorm_w, [rsp+8]=ag_slot_off, [rsp+12]=cur_ssq, [rsp+16]=clr_ssq, [rsp+20]=tap_idx
    mov     r12d, edi               ; M
    mov     r13d, esi               ; il
    mov     [rsp + 8], edx          ; ag_slot_off
    mov     [rsp + 20], ecx         ; tap_idx (-1 or 0..4; spare helper slot!)
    call    cb_next_ssq_slot
    mov     [rsp + 12], eax         ; cur_ssq_off
    mov     [rsp + 16], edx         ; clr_ssq_off

    xor     ebx, ebx
.ag4w_lp:
    cmp     ebx, [g_n_gpus]
    jge     .ag4w_done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     qword [rsp + 0], 0
    lea     esi, [r13d + 1]
    cmp     esi, MS_N_LAYER
    jge     .ag4w_no_next
    mov     edi, ebx
    call    st_get_layer
    mov     rdx, [rax + MuseLayer.input_layernorm]
    mov     [rsp + 0], rdx
.ag4w_no_next:

    mov     edi, ebx
    mov     esi, CK_LAMP_AG_POSTFFN_4WG_TP4
%ifdef MS_SPX_TP4
    cmp     dword [cb_v15_sg_act], 0
    je      .ag4w_no_sg
    cmp     dword [cb_v15_sg_ready], 0
    je      .ag4w_no_sg
    mov     esi, CK_V15_CK79_4WG_SG_PK
    cmp     dword [cb_v15_sg_act], 1
    je      .ag4w_sg_nopk
    ; v17 Pair #1: CK79 SG_PK + fused DFlash2 tap capture on tap layers {1,16,30,44,59} ONLY!
    cmp     dword [cb_v17_ck79_tap_act], 0
    je      .ag4w_k_ok
    cmp     dword [rsp + 20], 4     ; unsigned: tap_idx in 0..4 (rejects -1!)
    ja      .ag4w_k_ok
    lea     eax, [r12d - 1]
    cmp     eax, 7                  ; M in 1..8
    ja      .ag4w_k_ok
    mov     esi, CK_V17_CK79_4WG_SG_PK_TAP
    jmp     .ag4w_k_ok
.ag4w_sg_nopk:
    mov     esi, CK_V15_CK79_4WG_SG
    jmp     .ag4w_k_ok
.ag4w_no_sg:
    cmp     dword [cb_ck79_min_en], 0
    je      .ag4w_k_ok
    mov     esi, CK_LAMP_AG_POSTFFN_4WG_TP4_MIN
.ag4w_k_ok:
%endif
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 176
    call    cb_alloc_ka
    xor     edx, edx
.ag4w_cp:
    mov     rcx, [cb_lamp_ag + rdx*8]
    mov     [rax + rdx*8], rcx
    inc     edx
    cmp     edx, 4
    jl      .ag4w_cp
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x20], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x30], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x38], rdx
    mov     rdx, [r15 + MuseLayer.post_ffn_norm]
    mov     [rax + 0x40], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_ffn]
%ifdef MS_SPX_TP4
    cmp     dword [cb_v15_sg_act], 0
    je      .ag4w_rg_ok
    cmp     dword [cb_v15_sg_ready], 0
    je      .ag4w_rg_ok
    mov     rdx, r13
    shl     rdx, 17                 ; il * 2 * 65536
    add     rdx, 65536              ; + 65536 (FFN gate table)
    add     rdx, [cb_v15_sg_tbl + rbx*8]
.ag4w_rg_ok:
%endif
    mov     [rax + 0x48], rdx
    mov     rdx, [rsp + 0]
    mov     [rax + 0x50], rdx
    mov     rdx, [rbp + CbGpuWs.ssq_scratch]
    mov     [rax + 0x58], rdx
    mov     [rax + 0x60], r12d
    mov     dword [rax + 0x64], 8   ; sk = 8 (matches .d2_tp4_m16)
    mov     dword [rax + 0x68], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x6C], MS_RMS_EPS_F32
    mov     dword [rax + 0x70], MS_INV_RES_TEMP_F32
    mov     [rax + 0x74], ebx
    mov     edx, [rsp + 8]
    mov     [rax + 0x78], edx
    mov     edx, [rsp + 12]
    mov     [rax + 0x7C], edx
    mov     edx, [rsp + 16]
    mov     [rax + 0x80], edx
    mov     dword [rax + 0x84], 0
    mov     qword [rax + 0x88], 0
    mov     qword [rax + 0x90], 0
    mov     qword [rax + 0x98], 0
    mov     qword [rax + 0xA0], 0
    mov     qword [rax + 0xA8], 0
%ifdef MS_SPX_TP4
    cmp     dword [cb_v17_ck79_tap_act], 0
    je      .ag4w_tap_ka_done
    cmp     dword [cb_v15_sg_act], 2
    jb      .ag4w_tap_ka_done
    cmp     dword [cb_v15_sg_ready], 0
    je      .ag4w_tap_ka_done
    cmp     dword [rsp + 20], 4
    ja      .ag4w_tap_ka_done
    lea     edx, [r12d - 1]
    cmp     edx, 7
    ja      .ag4w_tap_ka_done
    mov     edx, [rsp + 20]
    mov     [rax + 0x84], edx       ; tap_idx (0..4)
    mov     rdx, [rbp + CbGpuWs.taps_bf16]
    mov     [rax + 0x88], rdx       ; taps_bf16 (bf16[M, 5, 8192], or 0 to skip store)
    test    ebx, ebx
    jnz     .ag4w_tap_ka_done
    mov     dword [cb_v17_ck79_tap_used], 1
    inc     qword [cb_v17_stat_ck79_tap_disps]
.ag4w_tap_ka_done:
%endif

    mov     ecx, r12d
    shl     ecx, 10                 ; (4 * M) * 256
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag4w_lp
.ag4w_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ar_attn_tail_1hop_nopush(edi = M, esi = il, edx = rs_slot_off)
; 1-Hop Direct 4-GPU Lamport AR tail when bcast8k was ALREADY fused into o_proj Split-K reduce!
cb_ar_attn_tail_1hop_nopush:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; il
    mov     [rsp + 0], edx          ; rs_slot_off
    jmp     cb_ar_attn_tail_bf16.ar1_entry

; cb_ar_attn_tail_v14_recv(edi = M, esi = il, edx = rs_slot_off)
; v14 A1: 1-WG/token receiver for d3_o_push_n64. ZERO SSQ -> NEVER calls cb_next_ssq_slot!
cb_ar_attn_tail_v14_recv:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12d, edi               ; M (1..8)
    mov     r13d, esi               ; il
    mov     [rsp + 0], edx          ; rs_slot_off

    xor     ebx, ebx
.a1r_lp:
    cmp     ebx, [g_n_gpus]
    jge     .a1r_done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     edi, ebx
    mov     esi, CK_V14_CK78_RECV_1WG
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_rs + rbx*8]
    mov     [rax + 0x00], rdx       ; own_rs_inbox
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx       ; local_in
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_attn]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + MuseLayer.pre_ffn_norm]
    mov     [rax + 0x28], rdx
    mov     rdx, [cb_v14_health]
    mov     [rax + 0x30], rdx       ; sticky P2P health/abort block
    mov     [rax + 0x38], r12d      ; M
    mov     dword [rax + 0x3C], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x40], MS_RMS_EPS_F32
    mov     dword [rax + 0x44], MS_INV_RES_TEMP_F32
    mov     [rax + 0x48], ebx       ; my_rank
    mov     edx, [rsp + 0]
    mov     [rax + 0x4C], edx       ; rs_slot_off
    mov     dword [rax + 0x50], 500000      ; 5 ms @ 100 MHz
    mov     dword [rax + 0x54], 0x00100000  ; max_polls
    mov     qword [rax + 0x58], 0
    mov     qword [rax + 0x60], 0
    mov     qword [rax + 0x68], 0

    mov     ecx, r12d
    shl     ecx, 8                  ; M * 256 (1 WG/token)
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 288
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .a1r_lp
.a1r_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ag_postffn_tail_v14_nossq(edi = M, esi = il, edx = ag_slot_off)
; v14 A2 mode 1: 1-WG/token no-SSQ CK79 (consumes sk_partials from unchanged D3_POST). NEVER calls cb_next_ssq_slot!
cb_ag_postffn_tail_v14_nossq:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12d, edi               ; M (1..8)
    mov     r13d, esi               ; il
    mov     [rsp + 8], edx          ; ag_slot_off

    xor     ebx, ebx
.a2ns_lp:
    cmp     ebx, [g_n_gpus]
    jge     .a2ns_done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     qword [rsp + 0], 0
    lea     esi, [r13d + 1]
    cmp     esi, MS_N_LAYER
    jge     .a2ns_no_next
    mov     edi, ebx
    call    st_get_layer
    mov     rdx, [rax + MuseLayer.input_layernorm]
    mov     [rsp + 0], rdx
.a2ns_no_next:

    mov     edi, ebx
    mov     esi, CK_V14_CK79_1WG_NO_SSQ
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 144
    call    cb_alloc_ka
    xor     edx, edx
.a2ns_cp:
    mov     rcx, [cb_lamp_ag + rdx*8]
    mov     [rax + rdx*8], rcx
    inc     edx
    cmp     edx, 4
    jl      .a2ns_cp
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x30], rdx
    mov     rdx, [r15 + MuseLayer.post_ffn_norm]
    mov     [rax + 0x38], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_ffn]
    mov     [rax + 0x40], rdx
    mov     rdx, [rsp + 0]
    mov     [rax + 0x48], rdx       ; next_inorm_w (0 on L61)
    mov     rdx, [cb_v14_health]
    mov     [rax + 0x50], rdx       ; sticky P2P health/abort block
    mov     [rax + 0x58], r12d      ; M
    mov     dword [rax + 0x5C], 8   ; split_k = 8
    mov     dword [rax + 0x60], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x64], MS_RMS_EPS_F32
    mov     dword [rax + 0x68], MS_INV_RES_TEMP_F32
    mov     [rax + 0x6C], ebx       ; my_rank
    mov     edx, [rsp + 8]
    mov     [rax + 0x70], edx       ; ag_slot_off
    mov     dword [rax + 0x74], 500000      ; 5 ms @ 100 MHz
    mov     dword [rax + 0x78], 0x00100000  ; max_polls
    mov     dword [rax + 0x7C], 0
    mov     qword [rax + 0x80], 0
    mov     qword [rax + 0x88], 0

    mov     ecx, r12d
    shl     ecx, 8                  ; M * 256 (1 WG/token)
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 288
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .a2ns_lp
.a2ns_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_ag_postffn_tail_v14_recv(edi = M, esi = il, edx = ag_slot_off)
; v14 A2 mode 2: 1-WG/token receiver for d3_post_push_n64. ZERO SSQ -> NEVER calls cb_next_ssq_slot!
cb_ag_postffn_tail_v14_recv:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r12d, edi               ; M (1..8)
    mov     r13d, esi               ; il
    mov     [rsp + 8], edx          ; ag_slot_off

    xor     ebx, ebx
.a2r_lp:
    cmp     ebx, [g_n_gpus]
    jge     .a2r_done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r13d
    call    st_get_layer
    mov     r15, rax

    mov     qword [rsp + 0], 0
    lea     esi, [r13d + 1]
    cmp     esi, MS_N_LAYER
    jge     .a2r_no_next
    mov     edi, ebx
    call    st_get_layer
    mov     rdx, [rax + MuseLayer.input_layernorm]
    mov     [rsp + 0], rdx
.a2r_no_next:

    mov     edi, ebx
    mov     esi, CK_V14_CK79_RECV_1WG
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx       ; own_ag_inbox
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx       ; local_in
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x18], rdx
    mov     rdx, [r15 + MuseLayer.post_ffn_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [r15 + MuseLayer.res_gate_ffn]
    mov     [rax + 0x28], rdx
    mov     rdx, [rsp + 0]
    mov     [rax + 0x30], rdx       ; next_inorm_w (0 on L61)
    mov     rdx, [cb_v14_health]
    mov     [rax + 0x38], rdx       ; sticky P2P health/abort block
    mov     [rax + 0x40], r12d      ; M
    mov     dword [rax + 0x44], MS_POST_NORM_EPS_F32
    mov     dword [rax + 0x48], MS_RMS_EPS_F32
    mov     dword [rax + 0x4C], MS_INV_RES_TEMP_F32
    mov     [rax + 0x50], ebx       ; my_rank
    mov     edx, [rsp + 8]
    mov     [rax + 0x54], edx       ; ag_slot_off
    mov     dword [rax + 0x58], 500000      ; 5 ms @ 100 MHz
    mov     dword [rax + 0x5C], 0x00100000  ; max_polls

    mov     ecx, r12d
    shl     ecx, 8                  ; M * 256 (1 WG/token)
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 288
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .a2r_lp
.a2r_done:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; cb_ar_8k_bf16_to_f32(edi = M, esi = dst_ws_off)
; ZERO-BARRIER Lamport 8K BF16 RS + AG -> ws[g] + dst_ws_off (f32[M, 8192])
cb_ar_8k_bf16_to_f32:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 16
    mov     r12d, edi               ; M
    mov     r13d, esi               ; dst_ws_off

    call    cb_next_rs_slot
    mov     [rsp + 0], eax          ; rs_slot_off

%ifdef MS_SPX_TP4
    ; 1-Hop Direct 4-GPU Lamport AR->F32 for M <= 32 (c=1..4 DFlash2)
    cmp     r12d, 32
    ja      .df_2hop
    cmp     dword [cb_4wg_enabled], 0
    je      .df_ar1_2kern
    ; Single-dispatch fused Bcast8K + Poll + Self-Clear + AR->F32
    xor     ebx, ebx
.df_ar1_fus_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, CK_LAMP_AR1HOP_8K_F32_FUSED
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    xor     ecx, ecx
.df_fus_cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .df_fus_cp
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [rbp + r13]
    mov     [rax + 0x48], rdx       ; dst_out (f32[M, 8192])
    mov     [rax + 0x50], ebx       ; my_rank
    mov     [rax + 0x54], r12d      ; M
    mov     edx, [rsp + 0]
    mov     [rax + 0x58], edx       ; rs_slot_off
    mov     dword [rax + 0x5C], 0
    mov     qword [rax + 0x60], 0  ; lamp_err = NULL (no error word on Muse)

    mov     ecx, r12d
    shl     ecx, 10                 ; 8 * M * 128
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .df_ar1_fus_lp
.df_ar1_2kern:
    mov     edi, r12d
    mov     edx, [rsp + 0]
    call    cb_lamp_bcast8k

    xor     ebx, ebx
.df_ar1_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, CK_LAMP_AR1HOP_8K_F32
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_rs + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + r13]
    mov     [rax + 0x10], rdx       ; dst_out (f32[M, 8192])
    mov     [rax + 0x18], ebx       ; my_rank
    mov     [rax + 0x1C], r12d      ; M
    mov     edx, [rsp + 0]
    mov     [rax + 0x20], edx       ; rs_slot_off
    mov     dword [rax + 0x24], 0
    mov     qword [rax + 0x28], 0

    mov     ecx, r12d
    shl     ecx, 10                 ; 8 * M * 128
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .df_ar1_lp
.df_2hop:
%endif
    call    cb_next_ag_slot
    mov     [rsp + 4], eax          ; ag_slot_off

    mov     edi, r12d
    mov     esi, 1                  ; col_shift = 1 (1024/GPU, 8K)
    mov     edx, [rsp + 0]
    mov     ecx, [rsp + 4]
    call    cb_lamp_rs_push_ag

    xor     ebx, ebx
.ag_lp:
    cmp     ebx, [g_n_gpus]
    jge     .done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, CK_LAMP_AG_8K_F32
    call    cb_get_kern
    mov     r14, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_b + rbx*8]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + r13]
    mov     [rax + 0x10], rdx       ; dst_out (f32[M, 8192])
    mov     [rax + 0x18], ebx       ; my_rank
    mov     [rax + 0x1C], r12d      ; M
    mov     edx, [rsp + 4]
    mov     [rax + 0x20], edx       ; ag_slot_off
    mov     dword [rax + 0x24], 0
    mov     qword [rax + 0x28], 0

    mov     ecx, r12d
    shl     ecx, 10                 ; 8 * M * 128
    mov     edi, ebx
    mov     rsi, r14
    mov     rdx, rax
    mov     r8d, 128
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .ag_lp
.done:
    add     rsp, 16
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cb_reduce_argmax_host(rdi = u32 *out_ids, esi = n_toks, rdx = optional const u32 *row_idx)
global cb_df_overlap_fn
cb_reduce_argmax_host:
    mov     r11, rdx                ; r11 = row_idx (0 = contiguous)
    mov     r8, [cb_argmax_vals]
    mov     r9, [cb_argmax_ids]
    xor     ecx, ecx                ; t = 0..n_toks-1
.t_lp:
    cmp     ecx, esi
    jge     .done
    vmovss  xmm0, dword [r8 + rcx*4]
    mov     eax, [r9 + rcx*4]
    mov     edx, 1
.g_lp:
    cmp     edx, [g_n_gpus]
    jge     .t_st
    mov     r10d, edx
    shl     r10d, 11                ; g * 2048
    add     r10d, ecx
    vmovss  xmm1, dword [r8 + r10*4]
    vucomiss xmm1, xmm0
    jbe     .g_next
    vmovaps xmm0, xmm1
    mov     eax, [r9 + r10*4]
.g_next:
    inc     edx
    jmp     .g_lp
.t_st:
    test    r11, r11
    jz      .t_st_contig
    mov     r10d, [r11 + rcx*4]
    mov     [rdi + r10*4], eax
    inc     ecx
    jmp     .t_lp
.t_st_contig:
    mov     [rdi + rcx*4], eax
    inc     ecx
    jmp     .t_lp
.done:
    ret

; ============================================================================
; i32 muse_cb_forward_816b(rdi = const CbFwdArgs *args) -> eax = 0 or < 0
; 62-Layer Ragged Paged Continuous-Batching 816B Target Forward Pass
; ============================================================================
muse_cb_forward_816b:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    ; Stack locals:
    ; [rsp+0] = CbFwdArgs*
    ; [rsp+8] = M
    ; [rsp+12] = n_tiles (GQA)
    ; [rsp+16] = num_moe_slots
    ; [rsp+20] = max_pages_req
    ; [rsp+24] = MuseLayer* (cur layer)
    ; [rsp+32] = capture_taps
    ; [rsp+36] = tap_idx (0..4)
    ; [rsp+40] = sm_base (cb_shared_meta)
    mov     [rsp + 0], rdi

    call    muse_cb_init
    test    eax, eax
    js      .ret

    mov     r12, [rsp + 0]
    mov     eax, [r12 + CbFwdArgs.M]
    test    eax, eax
    jle     .err_inval
    cmp     eax, CB_MAX_M
    ja      .err_inval
    mov     [rsp + 8], eax
    PROF_STEP
    PROF_PHASE PROF_PH_CB_FWD
    PROF_AUX ax
    mov     ecx, [r12 + CbFwdArgs.n_tiles]
    test    ecx, ecx
    jle     .err_inval
    cmp     ecx, CB_MAX_ATTN_TILES
    ja      .err_inval
    mov     [rsp + 12], ecx
    mov     ecx, [r12 + CbFwdArgs.max_reqs]
    cmp     ecx, CB_MAX_REQS
    ja      .err_inval
    mov     ecx, [r12 + CbFwdArgs.max_pages_req]
    cmp     ecx, CB_MAX_PAGES_REQ
    ja      .err_inval
    mov     [rsp + 20], ecx
    mov     ecx, [r12 + CbFwdArgs.capture_taps]
    mov     [rsp + 32], ecx

%if (((CB_MAX_M * 8 + 15) >> 4) + MS_EXPERTS_PER_GPU) > CB_MAX_TILES
    %error "CB_MAX_TILES is smaller than worst-case M16 tile count for CB_MAX_M"
%endif
    ; num_moe_slots = ((M * 8 + 15) >> 4) + MS_EXPERTS_PER_GPU (reject if > CB_MAX_TILES)
    mov     ecx, eax
    shl     ecx, 3
    add     ecx, 15
    shr     ecx, 4
    add     ecx, MS_EXPERTS_PER_GPU
    cmp     ecx, CB_MAX_TILES
    ja      .err_inval
    mov     [rsp + 16], ecx

    ; Runtime SWA/FULL page-id bounds guard (O(M + active_reqs * window), zero GPU overhead):
    ; reject any out-of-bounds page_id before launching any kernel!
    mov     rdi, r12
    call    muse_cb_validate_bt_bounds
    test    eax, eax
    js      .err_inval

%ifdef MS_SPX_TP4
    ; Unified per-forward v14 pure-decode & producer/receiver mode decisions:
    ; Pure decode iff: g_n_gpus == 4 && 1 <= M <= 8 && n_decode_reqs > 0 && n_decode_reqs == n_tiles && n_decode_reqs <= M
    ; (Matches scheduler.asm:850-892: 1 tile per decode req, tile_m up to 8 for DFlash2 verify!
    ;  Unconditionally OFF for short prefill, mixed batches, M > 8, and separate DFlash2 draft!)
    xor     eax, eax
    mov     [cb_v14_pure_dec], eax
    mov     [cb_v14_a1_act], eax
    mov     [cb_v14_a2_act], eax
    mov     [cb_v14_e1_gu_act], eax
    mov     [cb_v14_e1_dn_act], eax
    mov     [cb_v14_d4_act], eax
    mov     [cb_v15_qkv_wide_act], eax
    mov     [cb_v15_sg_act], eax
    mov     [cb_v16_atom_full_act], eax
    mov     [cb_v17_qkv_fuse_act], eax
    mov     [cb_v17_ck79_tap_act], eax
    mov     [cb_v17_ck79_tap_used], eax
    mov     [cb_v18_qkv_v2_act], eax
    mov     [cb_v18_dn_grid_act], eax
    mov     [cb_v19_ep_ring_act], eax
    ; If sticky P2P health/abort block was ever tripped, fail immediately on ALL subsequent forwards!
    mov     rcx, [cb_v14_health]
    test    rcx, rcx
    jz      .v14_entry_clean
    lfence
    cmp     dword [rcx], 0
    jne     .err_v14_timeout
.v14_entry_clean:
    cmp     dword [g_n_gpus], 4
    jne     .v14_dec_done
    mov     ecx, [rsp + 8]          ; M
    cmp     ecx, 8
    ja      .v14_dec_done
    mov     rdx, [r12 + CbFwdArgs.n_decode_reqs]
    test    rdx, rdx
    jz      .v14_dec_done
    mov     r8d, [rsp + 12]         ; n_tiles (zero-extended into r8)
    cmp     rdx, r8
    jne     .v14_dec_done
    cmp     rdx, rcx
    ja      .v14_dec_done
    mov     dword [cb_v14_pure_dec], 1
    mov     eax, [cb_v14_e1_gu_mode]
    mov     [cb_v14_e1_gu_act], eax
    mov     eax, [cb_v14_e1_dn_mode]
    mov     [cb_v14_e1_dn_act], eax
    cmp     eax, 3
    jne     .v18_dn_grid_skip
    cmp     dword [cb_v18_dn_grid_mode], 1152
    jne     .v18_dn_grid_skip
    mov     dword [cb_v18_dn_grid_act], 1152
.v18_dn_grid_skip:
    mov     eax, [cb_v14_d4_mode]
    mov     [cb_v14_d4_act], eax
    mov     eax, [cb_v15_qkv_wide_mode]
    mov     [cb_v15_qkv_wide_act], eax
%ifdef CB_D3
    test    eax, eax                ; Pair #3 requires exact D3 QKVG wide eligibility (PLASM_V15_QKV_WIDE=1)
    jz      .v17_qkv_skip
    test    dword [cb_d3_mode], 2   ; exact same D3 QKV bit guard as cb_disp_gemm_bf16_opt
    jz      .v17_qkv_skip
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .v17_qkv_skip
    cmp     dword [cb_v17_head_done_ready], 0
    je      .v17_qkv_skip
    mov     edx, [cb_v17_qkv_fuse_mode]
    mov     [cb_v17_qkv_fuse_act], edx
    test    edx, edx
    jz      .v17_qkv_skip
    mov     edx, [cb_v18_qkv_v2_mode]
    cmp     edx, 2
    ja      .v17_qkv_skip
    mov     [cb_v18_qkv_v2_act], edx
.v17_qkv_skip:
%endif
    cmp     dword [cb_4wg_enabled], 0
    je      .v14_dec_done
    ; v19 EP Ring-1 active ONLY when mode==1 (NOT 0, NOT 2 same-layout control!),
    ; ring_ready==1, TP4, pure decode 1<=M<=8, cb_4wg_enabled!=0, and contiguous EP!
    cmp     dword [cb_v19_ep_ring_mode], 1
    jne     .v19_ring_skip
    cmp     dword [cb_v19_ep_ring_ready], 1
    jne     .v19_ring_skip
    cmp     qword [g_ep_remap_host], 0
    jne     .v19_ring_skip
    mov     dword [cb_v19_ep_ring_act], 1
.v19_ring_skip:
    mov     eax, [cb_v15_sg_mode]
    test    eax, eax
    jz      .v15_sg_skip
    cmp     dword [cb_v15_sg_ready], 0
    jne     .v15_sg_set
    call    cb_v15_sg_ensure_tables
    test    eax, eax
    js      .ret
    mov     eax, [cb_v15_sg_mode]
.v15_sg_set:
    mov     [cb_v15_sg_act], eax
.v15_sg_skip:
    mov     eax, [cb_v14_a1_mode]
    mov     [cb_v14_a1_act], eax
    mov     edx, [cb_v14_a2_mode]
    mov     [cb_v14_a2_act], edx
    ; Pair #1: CK79 SG_PK + tap active iff PLASM_V17_CK79_TAP=1, CK79 SG_PK selected (sg_act>=2),
    ; sg_ready!=0, and 4WG CK79 runs (a2_act==0). Preserves eax & edx for or eax, edx below!
    cmp     dword [cb_v17_ck79_tap_en], 0
    je      .v17_tap_skip
    cmp     dword [cb_v15_sg_act], 2
    jb      .v17_tap_skip
    cmp     dword [cb_v15_sg_ready], 0
    je      .v17_tap_skip
    test    edx, edx
    jnz     .v17_tap_skip
    mov     dword [cb_v17_ck79_tap_act], 1
.v17_tap_skip:
    or      eax, edx
    test    eax, eax
    jz      .v14_dec_done
    ; Sticky health/abort block: alloc ONCE if not yet allocated, NEVER reset in flight!
    mov     rcx, [cb_v14_health]
    test    rcx, rcx
    jnz     .v14_health_chk
    xor     edi, edi
    mov     rsi, 4096
    call    kfd_mgpu_alloc_vram_p2p
    test    rax, rax
    jz      .err_v14_oom
    mov     [cb_v14_health], rax
    mov     rdi, rax
    xor     eax, eax
    mov     ecx, 512
    rep     stosq
    sfence
    mov     rcx, [cb_v14_health]
.v14_health_chk:
    lfence
    cmp     dword [rcx], 0
    jne     .err_v14_timeout
.v14_dec_done:
%endif

    ; Upload tok_ids, tok_meta, attn_tiles, bt_full, bt_swa -> coherent GTT slab
    mov     r13, [cb_shared_meta]
    mov     [rsp + 40], r13

    lea     rdi, [r13 + CB_SM_TOK_IDS]
    mov     rsi, [r12 + CbFwdArgs.tok_ids]
    mov     ecx, [rsp + 8]
    rep     movsd

    lea     rdi, [r13 + CB_SM_TOK_META]
    mov     rsi, [r12 + CbFwdArgs.tok_meta]
    mov     ecx, [rsp + 8]
    rep     movsq

    lea     rdi, [r13 + CB_SM_ATTN_TILES]
    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ecx, [rsp + 12]
    shl     ecx, 1                  ; 16B = 2 qwords per AttnTileDesc
    rep     movsq

    ; Upload optional selective LM row indices -> cb_shared_meta + CB_SM_LM_ROWS
    mov     rsi, [r12 + CbFwdArgs.lm_row_idx]
    test    rsi, rsi
    jz      .lm_rows_done
    mov     ecx, [r12 + CbFwdArgs.n_lm]
%ifdef CB_META_VRAM
    cmp     ecx, CB_MAX_M
    ja      .err_inval
    test    ecx, ecx
    jz      .lm_rows_done
%else
    test    ecx, ecx
    jle     .lm_rows_done
%endif
    lea     rdi, [r13 + CB_SM_LM_ROWS]
    rep     movsd
.lm_rows_done:

%ifdef MS_SPX_TP4
    ; Compute max seq_pos & single-request flag across all active AttnTileDesc entries
    mov     rsi, [r12 + CbFwdArgs.attn_tiles]
    mov     ecx, [rsp + 12]
    xor     edx, edx
    mov     r8d, 1                  ; all_same_req = 1
    test    ecx, ecx
    jz      .msp_done
    mov     r9d, [rsi + 8]          ; tile0.req_slot
.msp_lp:
    test    ecx, ecx
    jz      .msp_done
    mov     eax, [rsi + 4]          ; tile.seq_pos
    cmp     eax, edx
    cmova   edx, eax
    cmp     [rsi + 8], r9d          ; tile.req_slot == tile0.req_slot?
    je      .msp_sr_ok
    xor     r8d, r8d
.msp_sr_ok:
    add     rsi, 16
    dec     ecx
    jmp     .msp_lp
.msp_done:
    mov     [cb_max_seq_pos], edx
    mov     [cb_all_same_req], r8d
%ifdef CB_S3
    mov     qword [cb_s3_plan], 0
    cmp     dword [cb_s3_mode], 0
    je      .plan_done
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .plan_done
    mov     rdi, [r12 + CbFwdArgs.attn_tiles]
    lea     rsi, [r13 + CB_SM_S3_EDGE]
    lea     rdx, [r13 + CB_SM_S3_BODY]
    mov     ecx, [rsp + 12]
    mov     r8d, [rsp + 8]
    mov     r9, [r12 + CbFwdArgs.n_decode_reqs]
    call    cb_partition_s3
    mov     [cb_s3_plan], rax
.plan_done:
%endif
%ifdef CB_S4
    mov     rdi, [r12 + CbFwdArgs.attn_tiles]
    mov     edx, [rsp + 12]
    mov     ecx, [rsp + 8]
    mov     r8, [r12 + CbFwdArgs.n_decode_reqs]
    call    cb_plan_s4
%endif
    ; v16 ATOM Q8 per-step planner (0-cost no-op when PLASM_V16_ATOM_FULL=0)
    mov     rdi, r12
    mov     esi, [rsp + 8]
    mov     edx, [rsp + 12]
    call    cb_v16_plan_atom_step
    ; v16c ATOM SWA 2tg per-step planner (0-cost no-op when PLASM_V16_ATOM_SWA=0; decoupled from FULL!)
    mov     rdi, r12
    mov     esi, [rsp + 8]
    mov     edx, [rsp + 12]
    call    cb_v16_plan_swa_step
%ifdef CB_S7
    mov     rax, [rsp + 8]
    mov     [cb_s7_whole], rax
    mov     rdi, [r12 + CbFwdArgs.attn_tiles]
    lea     rsi, [r13 + CB_SM_S7_TILES]
    mov     edx, [rsp + 12]
    mov     ecx, [rsp + 8]
    mov     r8, [r12 + CbFwdArgs.n_decode_reqs]
    call    cb_plan_s7
%ifdef CB_S3
    ; Give S7 priority when both S7 and S3 qualify on a mixed batch (M >= 1024):
    ; S7 narrows M and shifts buffers across two passes, so S3 whole-batch lists must not fire.
    cmp     dword [cb_s7_dec], 0
    je      .s7_s3_ok
    mov     qword [cb_s3_plan], 0
.s7_s3_ok:
%endif
%endif
%endif

%ifdef CB_META_VRAM
    mov     rdi, r12
    call    cb_meta_publish
    test    eax, eax
    js      .ret
    ; Single pointer owner: when PLASM_META_VRAM=0 and opt-in PLASM_CB_DESC_VRAM=1 (S3/S7 inactive),
    ; mirror descriptors + <=450,560 B (PR #97) block tables into per-GPU BAR VRAM and publish via cb_meta_*.
    cmp     dword [cb_meta_vram], 0
    jne     .desc_fwd_done
    cmp     dword [cb_desc_vram_on], 0
    je      .desc_fwd_done
%ifdef CB_S3
    cmp     qword [cb_s3_plan], 0
    jne     .desc_fwd_done
%endif
%ifdef CB_S7
    cmp     dword [cb_s7_dec], 0
    jne     .desc_fwd_done
%endif
    xor     ebx, ebx
.desc_chk_alloc:
    cmp     ebx, [g_n_gpus]
    jge     .desc_do_upload
    cmp     qword [cb_desc_vram + rbx*8], 0
    je      .desc_fwd_done
    inc     ebx
    jmp     .desc_chk_alloc
.desc_do_upload:
    mov     rdi, r12
    mov     rsi, r13
    call    cb_desc_vram_upload_fwd
    xor     ebx, ebx
.desc_pub_lp:
    cmp     ebx, [g_n_gpus]
    jge     .desc_fwd_done
    mov     rax, [cb_cur_desc_ptr + rbx*8]
    mov     [cb_meta_sm + rbx*8], rax
    mov     rax, [cb_cur_bt_full_gpu + rbx*8]
    mov     [cb_meta_full + rbx*8], rax
    mov     rax, [cb_cur_bt_swa_gpu + rbx*8]
    mov     [cb_meta_swa + rbx*8], rax
    inc     ebx
    jmp     .desc_pub_lp
.desc_fwd_done:
%elifdef MS_SPX_TP4
    ; Zero-copy: bt_full & bt_swa are allocated directly in coherent GTT (kfd_mgpu_alloc_shared)!
    mov     rax, [r12 + CbFwdArgs.bt_full]
    mov     [cb_cur_bt_full], rax
    mov     rax, [r12 + CbFwdArgs.bt_swa]
    mov     [cb_cur_bt_swa], rax
%else
    mov     eax, [r12 + CbFwdArgs.max_reqs]
    imul    eax, [rsp + 20]         ; total u32 entries in block_table
    lea     rdi, [r13 + CB_SM_BT_FULL]
    mov     rsi, [r12 + CbFwdArgs.bt_full]
    mov     ecx, eax
    rep     movsd

    lea     rdi, [r13 + CB_SM_BT_SWA]
    mov     rsi, [r12 + CbFwdArgs.bt_swa]
    mov     ecx, eax
    rep     movsd
%endif
    sfence

    call    cb_reset_ka

    ; --- Stage 0: Embed Lookup + Weightless Embed RMSNorm ---
%ifdef CB_PROFILE
    cmp     dword [rsp + 8], 6
    jb      .pf_no0
    cmp     dword [cb_prof_fwd_seen], 8
    jae     .pf_no0
    call    cb_prof_now_ns
    mov     [cb_prof_step_t0], rax
.pf_no0:
%endif
    xor     ebx, ebx
.emb_g:
    cmp     ebx, [g_n_gpus]
    jge     .layers_start
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, CK_EMBED
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     rdx, [g_embed_tokens_vram + rbx*8]
    mov     [rax + 0x08], rdx
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
%else
    mov     rdx, [rsp + 40]
%endif
    add     rdx, CB_SM_TOK_IDS
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     ecx, [rsp + 8]
    mov     [rax + 0x1C], ecx

    shl     ecx, 10                 ; M * 16 * 64
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys

    ; Weightless RMSNorm on x_hidden (dim=8192, eps=1e-5, flags=0)
    mov     edi, ebx
    mov     esi, CK_RMSNORM
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], rdx
    mov     qword [rax + 0x10], 0
    mov     dword [rax + 0x18], MS_HIDDEN
    mov     dword [rax + 0x1C], MS_RMS_EPS_F32
    mov     dword [rax + 0x20], MS_NORM_WEIGHTLESS
    mov     dword [rax + 0x24], 0

    mov     ecx, [rsp + 8]
    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .emb_g

    ; --- Stage 1: 62 Transformer Layers (ZERO host syncs!) ---
.layers_start:
    ; Kick embedding + initial RMSNorm immediately so GPUs start executing while CPU dispatches L0..L7
    call    kfd_mgpu_kick_all
    xor     r14d, r14d              ; il = 0..61
.layer_lp:
    cmp     r14d, MS_N_LAYER
    jge     .final_stage
    PROF_LAYER r14b
%ifdef CB_PROFILE
    cmp     r14d, 2
    jne     .prof_no_st
    mov     edi, [rsp + 8]
    call    cb_prof_check_start
.prof_no_st:
%endif

    ; --- Stage A: Input Norm + QKVG + RoPE/PagedKV + Mixed-Batch GQA + Fused O-Proj+PushRS ---
%ifdef MS_SPX_TP4
    mov     eax, 193
    cmp     dword [cb_v21_main_highm_en], 0
    je      .a_rs_thr_ok
    mov     eax, 128
.a_rs_thr_ok:
    cmp     dword [rsp + 8], eax
    jae     .a_need_rs_slot
    cmp     dword [rsp + 8], 32
    ja      .a_no_rs_slot
.a_need_rs_slot:
%else
    cmp     dword [rsp + 8], 48
    jb      .a_no_rs_slot
%endif
    call    cb_next_rs_slot
    mov     [rsp + 36], eax         ; rs_slot_off for fused o_proj (AB_RS or SK+bcast8k)
.a_no_rs_slot:
    xor     ebx, ebx
.attn_g:
    cmp     ebx, [g_n_gpus]
    jge     .attn_ar

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    ; A1. input_layernorm -> x_bf16 (ONLY on layer 0; layers 1..61 fused into prev postffn_tail!)
    test    r14d, r14d
    jnz     .a1_skip
    mov     edi, ebx
    mov     esi, CK_RMSNORM_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.input_layernorm]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], MS_RMS_EPS_F32
    mov     dword [rax + 0x28], MS_NORM_ZERO_CENTER
    mov     dword [rax + 0x2C], 0

    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
.a1_skip:
    CB_PROF_SUB_START

    ; A2. qkvg_proj: [M, 8192] x [2304, 8192]^T -> qkvg_out (F32, M32 TDM + dynamic Split-K)
%ifdef MS_SPX_TP4
%if MS_HIDDEN != 8192 || (2 * MS_Q_DIM_PER_GPU + 2 * MS_KV_DIM_PER_GPU) != 4608 || MS_Q_PER_GPU != 32 || MS_KV_PER_GPU != 4
    %error "v17 Pair #3 fused QKVG+KVwrite geometry mismatch"
%endif
    ; v17 Pair #3: Fused D3 QKVG wide + Dual/Legacy FP8 KV Writer (1 launch replacing A2+A3!)
    ; Mode 1 = SWA 46 layers only (is_full_attn == 0); Mode 2 = ALL 62 layers (46 SWA + 16 Full).
    mov     eax, [cb_v17_qkv_fuse_act]
    test    eax, eax
    jz      .a2_unfused
    mov     r8, [rsp + 24]
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    test    ecx, ecx
    jz      .a2_v17_fused           ; SWA layer: eligible for mode 1 or 2
    cmp     eax, 2
    jne     .a2_unfused             ; Full layer: eligible ONLY for mode 2
.a2_v17_fused:
    mov     edi, ebx
    mov     esi, CK_V17_D3_QKVG_WIDE_KVWRITE_ATOM
    mov     eax, [cb_v18_qkv_v2_act]
    cmp     eax, 1
    je      .v17_f_k_qwrap
    cmp     eax, 2
    jne     .v17_f_k_ok
    mov     esi, CK_V18_QKV_V2_QGATE
    jmp     .v17_f_k_ok
.v17_f_k_qwrap:
    mov     esi, CK_V18_QKV_V2_QWRAP
.v17_f_k_ok:
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 160
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    ; +0x00..+0x2F: D3 QKVG wide GEMM args + is_full_attn
    mov     rdx, [rbp + CbGpuWs.qkvg_out]
    mov     [rax + 0x00], rdx       ; qkvg_stage (unused downstream after A3)
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x08], rdx       ; A
    mov     rdx, [r8 + MuseLayer.qkvg_proj]
    mov     [rax + 0x10], rdx       ; B
    mov     edx, [rsp + 8]
    mov     [rax + 0x18], edx       ; M (1..8)
    mov     dword [rax + 0x1C], 4608 ; N
    mov     dword [rax + 0x20], 8192 ; K
    mov     dword [rax + 0x24], 8   ; split_k
    mov     dword [rax + 0x28], 0   ; flags
    mov     [rax + 0x2C], ecx       ; is_full_attn (0=SWA+RoPE, 1=Full+NoPE)
    ; +0x30..+0x3F: head_done, max_pages_req, qk_scale
    mov     rdx, [cb_v17_head_done + rbx*8]
    mov     [rax + 0x30], rdx       ; head_done[320] (dedicated 4 KiB per-rank zeroed VRAM)
    mov     edx, [rsp + 20]
    mov     [rax + 0x38], edx       ; max_pages_req
    mov     dword [rax + 0x3C], MS_QK_SCALE_F32 ; 0x40AF230E
    ; +0x40..+0x7F: Legacy Q/Gate + Plasm 16-tok FP8 KV + tok_meta + bt + scales
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [rax + 0x40], rdx       ; q_out (skipped inside kernel iff s65==1)
    mov     rdx, [rbp + CbGpuWs.attn_gate]
    mov     [rax + 0x48], rdx       ; attn_gate_out (skipped inside kernel iff s65==1)
    lea     r10, [cb_kv_fp8_k_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x50], r9        ; k_pool
    lea     r10, [cb_kv_fp8_v_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x58], r9        ; v_pool
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
%else
    mov     rdx, [rsp + 40]
%endif
    lea     r10, [rdx + CB_SM_TOK_META]
    mov     [rax + 0x60], r10       ; tok_meta_ptr
%ifdef CB_META_VRAM
    mov     r10, [cb_meta_swa + rbx*8]
    test    ecx, ecx
    jz      .v17_f_bt_ok
    mov     r10, [cb_meta_full + rbx*8]
%else
    mov     r10, [cb_cur_bt_swa]
    test    ecx, ecx
    jz      .v17_f_bt_ok
    mov     r10, [cb_cur_bt_full]
%endif
.v17_f_bt_ok:
    mov     [rax + 0x68], r10       ; block_table_ptr
    lea     r10, [cb_kv_fp8_sc_k_off]
    mov     r9, [cb_kv_scale_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x70], r9        ; k_scale_pool
    lea     r10, [cb_kv_fp8_sc_v_off]
    mov     r9, [cb_kv_scale_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x78], r9        ; v_scale_pool
    ; +0x80..+0x9F: ATOM KV + ATOM BT + ATOM Q_FP8 + ATOM GATE_BF16
    ; CRITICAL: When ATOM is inactive for this layer (r11d==0), explicitly ZERO all 4 pointers
    ; (+0x80..+0x9F) so s65=0 and exact legacy FP32 Q/Gate + Plasm KV mode runs!
    mov     edi, ecx
    call    cb_v16_a3_mode          ; r11d = 0 (legacy), 1 (ATOM FULL), 2 (ATOM SWA)
    test    r11d, r11d
    jz      .v17_f_no_atom
    cmp     r11d, 2
    je      .v17_f_atom_swa
    ; --- ATOM FULL (r11d == 1) ---
    mov     r9d, r14d
    shr     r9d, 2                  ; fl = il >> 2 (0..15)
    mov     r10d, [cb_v16_atom_kv_pages]
    imul    r9, r10
    shl     r9, 17                  ; * 131072 B/page
    add     r9, [cb_v16_atom_kv_base + rbx*8]
    mov     [rax + 0x80], r9        ; atom_kv_layer_base
    mov     r9, [cb_v16_atom_bt_host]
    mov     [rax + 0x88], r9        ; atom_bt_ptr
    xor     r9d, r9d
    xor     r10d, r10d
    cmp     dword [cb_v16_atom_full_act], 0
    je      .v17_f_atom_qg_set
    mov     r11, [cb_v16_atom_ws + rbx*8]
    lea     r9, [r11 + CB_V16_WS_Q_FP8]
    lea     r10, [r11 + CB_V16_WS_GATE_BF16]
    jmp     .v17_f_atom_qg_set
.v17_f_atom_swa:
    ; --- ATOM SWA (r11d == 2) ---
    lea     r9d, [r14d + 2]
    shr     r9d, 2
    mov     r10d, r14d
    sub     r10d, r9d               ; r10 = sl (0..45)
    shl     r10, 27                 ; * 128 MiB
    add     r10, [cb_v16_atom_swa_kv_base + rbx*8]
    mov     [rax + 0x80], r10       ; atom_kv_layer_base
    mov     r11, [cb_v16_atom_swa_ws + rbx*8]
    lea     r9, [r11 + CB_V16_SWA_WS_KV_INDICES]
    mov     [rax + 0x88], r9        ; atom_bt_ptr
    xor     r9d, r9d
    xor     r10d, r10d
    cmp     dword [cb_v16_atom_swa_act], 0
    je      .v17_f_atom_qg_set
    lea     r9, [r11 + CB_V16_SWA_WS_Q_FP8]
    lea     r10, [r11 + CB_V16_SWA_WS_GATE_BF16]
.v17_f_atom_qg_set:
    mov     [rax + 0x90], r9        ; atom_q_fp8_out
    mov     [rax + 0x98], r10       ; atom_gate_bf16_out
    jmp     .v17_f_enq
.v17_f_no_atom:
    xor     r9d, r9d
    mov     [rax + 0x80], r9        ; atom_kv_layer_base = NULL
    mov     [rax + 0x88], r9        ; atom_bt_ptr        = NULL
    mov     [rax + 0x90], r9        ; atom_q_fp8_out     = NULL (s65 = 0!)
    mov     [rax + 0x98], r9        ; atom_gate_bf16_out = NULL (s65 = 0!)
.v17_f_enq:
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, CB_V17_QKV_FUSE_GRID_X
    mov     r8d, CB_V17_QKV_FUSE_BLOCK_X
    mov     r9d, CB_V17_QKV_FUSE_LDS
    call    kfd_mgpu_enqueue
    test    ebx, ebx
    jnz     .v17_f_stat_done
    mov     r8, [rsp + 24]
    cmp     dword [r8 + MuseLayer.is_full_attn], 0
    jne     .v17_f_stat_full
    inc     qword [cb_v17_stat_qkv_swa_disps]
    jmp     .v18_f_stat_chk
.v17_f_stat_full:
    inc     qword [cb_v17_stat_qkv_full_disps]
.v18_f_stat_chk:
    mov     eax, [cb_v18_qkv_v2_act]
    cmp     eax, 1
    je      .v18_f_stat_qwrap
    cmp     eax, 2
    jne     .v17_f_stat_done
    inc     qword [cb_v18_stat_qkv_qgate_disps]
    jmp     .v17_f_stat_done
.v18_f_stat_qwrap:
    inc     qword [cb_v18_stat_qkv_qwrap_disps]
.v17_f_stat_done:
    CB_PROF_SUB 1
    jmp     .gqa_dispatch_fp8
.a2_unfused:
%endif
    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], MS_HIDDEN
%ifdef MS_SPX_TP4
    xor     eax, eax
    cmp     dword [cb_v21_main_highm_en], 0
    je      .a2_ob_ok
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .a2_ob_ok
    cmp     dword [rsp + 16 + 8], 128
    jb      .a2_ob_ok               ; M<128: parallel k_cb_reduce_splitk beats <128-WG serial reduce
    ; CRITICAL: raw A2 partials ONLY when legacy A3 runs (cb_v16_a3_mode == 0)!
    ; ATOM A3 (r11d != 0, including shadow writes during prefill) owns +0x60/+0x68 and expects reduced F32.
    mov     edi, [r8 + MuseLayer.is_full_attn]
    call    cb_v16_a3_mode
    test    r11d, r11d
    jnz     .a2_ob_ok
    mov     eax, 2                  ; M>=128 & legacy A3: raw F32 partials -> fused Split-K in A3 qkvg_rope_fp8!
.a2_ob_ok:
    mov     [rsp + 8], eax
%else
    mov     dword [rsp + 8], 0      ; out_bf16 = 0 (F32)
%endif
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.qkvg_out]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [r8 + MuseLayer.qkvg_proj]
    mov     r8d, [rsp + 16 + 8]
    mov     r9d, (2 * MS_Q_DIM_PER_GPU + 2 * MS_KV_DIM_PER_GPU)
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
%ifdef MS_SPX_TP4
    mov     [cb_qkvg_sk], eax
%endif
    CB_PROF_SUB 0

    ; A3. k_cb_qkvg_rope_paged_kv[_fp8] -> q_rot, attn_gate, k_pool[il], v_pool[il]
    cmp     dword [cb_fp8_kv_enabled], 0
    je      .qkvg_bf16

    mov     r8, [rsp + 24]
    mov     edi, ebx
    mov     esi, CK_QKVG_ROPE_PKV_FP8
%ifdef MS_SPX_TP4
    mov     edi, [r8 + MuseLayer.is_full_attn]
    call    cb_v16_a3_mode
    mov     edi, ebx
    test    r11d, r11d
    jz      .qkvg_fp8_k_ok
    mov     esi, CK_V16_QKVG_ROPE_PKV_FP8_ATOM
.qkvg_fp8_k_ok:
%endif
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 112
%ifdef MS_SPX_TP4
    mov     r8, [rsp + 24]
    mov     edi, [r8 + MuseLayer.is_full_attn]
    call    cb_v16_a3_mode
    mov     edi, ebx
    test    r11d, r11d
    jz      .qkvg_fp8_kasz_ok
    mov     esi, 128
.qkvg_fp8_kasz_ok:
%endif
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.qkvg_out]
%ifdef MS_SPX_TP4
    mov     edi, [r8 + MuseLayer.is_full_attn]
    call    cb_v16_a3_mode
    test    r11d, r11d
    jnz     .a3_in_ok               ; ATOM A3 (r11d != 0): always reduced qkvg_out; +0x60..+0x7F written below
    mov     ecx, [cb_qkvg_sk]
    cmp     ecx, 1
    jle     .a3_sk_set
    mov     rdx, [rbp + CbGpuWs.sk_partials]
.a3_sk_set:
    mov     [rax + 0x60], ecx       ; explicit split_k in 112 B legacy A3 kernarg (even when M < 128!)
    mov     dword [rax + 0x64], 0
    mov     qword [rax + 0x68], 0
.a3_in_ok:
%else
    mov     qword [rax + 0x60], 0
    mov     qword [rax + 0x68], 0
%endif
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.attn_gate]
    mov     [rax + 0x10], rdx
    ; FP8 KV pool & scale plane offsets
    lea     r10, [cb_kv_fp8_k_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x18], r9
    lea     r10, [cb_kv_fp8_v_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x20], r9
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
%else
    mov     rdx, [rsp + 40]
%endif
    lea     r10, [rdx + CB_SM_TOK_META]
    mov     [rax + 0x28], r10
    mov     ecx, [r8 + MuseLayer.is_full_attn]
%ifdef CB_META_VRAM
    mov     r10, [cb_meta_swa + rbx*8]
    test    ecx, ecx
    jz      .qkv_fp8_bt_ok
    mov     r10, [cb_meta_full + rbx*8]
%elifdef MS_SPX_TP4
    mov     r10, [cb_cur_bt_swa]
    test    ecx, ecx
    jz      .qkv_fp8_bt_ok
    mov     r10, [cb_cur_bt_full]
%else
    lea     r10, [rdx + CB_SM_BT_SWA]
    test    ecx, ecx
    jz      .qkv_fp8_bt_ok
    lea     r10, [rdx + CB_SM_BT_FULL]
%endif
.qkv_fp8_bt_ok:
    mov     [rax + 0x30], r10
    mov     edx, [rsp + 8]
    mov     [rax + 0x38], edx       ; M
    mov     dword [rax + 0x3C], MS_Q_PER_GPU
    mov     dword [rax + 0x40], MS_KV_PER_GPU
    mov     [rax + 0x44], ecx       ; is_full_attn
    mov     edx, [rsp + 20]
    mov     [rax + 0x48], edx       ; max_pages_req
    mov     dword [rax + 0x4C], MS_QK_SCALE_F32
    ; Scale table plane offsets
    lea     r10, [cb_kv_fp8_sc_k_off]
    mov     r9, [cb_kv_scale_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x50], r9
    lea     r10, [cb_kv_fp8_sc_v_off]
    mov     r9, [cb_kv_scale_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x58], r9
%ifdef MS_SPX_TP4
    ; Optional v16 ATOM shadow KV + FP8 Q + BF16 Gate kernargs (+0x60..+0x7F)
    ; Decoupled FULL (r11d==1) vs SWA (r11d==2)!
    mov     edi, ecx
    call    cb_v16_a3_mode
    test    r11d, r11d
    jz      .qkv_fp8_no_atom
    cmp     r11d, 2
    je      .qkv_fp8_atom_swa
    ; --- FULL layer: atom_kv_layer_base = cb_v16_atom_kv_base[g] + ((il >> 2) * atom_kv_pages) << 17 ---
    mov     r9d, r14d
    shr     r9d, 2                  ; fl = il >> 2 (0..15)
    mov     r10d, [cb_v16_atom_kv_pages]
    imul    r9, r10
    shl     r9, 17                  ; * 131072 B/page
    add     r9, [cb_v16_atom_kv_base + rbx*8]
    mov     [rax + 0x60], r9
    mov     r9, [cb_v16_atom_bt_host]
    mov     [rax + 0x68], r9
    xor     r9d, r9d
    xor     r10d, r10d
    cmp     dword [cb_v16_atom_full_act], 0
    je      .qkv_fp8_atom_qg_set
    mov     r11, [cb_v16_atom_ws + rbx*8]
    lea     r9, [r11 + CB_V16_WS_Q_FP8]
    lea     r10, [r11 + CB_V16_WS_GATE_BF16]
    jmp     .qkv_fp8_atom_qg_set
.qkv_fp8_atom_swa:
    ; --- SWA layer: sl = il - ((il + 2) >> 2) in [0..45], 128 MiB/layer (1024 * 128 KiB) ---
    lea     r9d, [r14d + 2]
    shr     r9d, 2
    mov     r10d, r14d
    sub     r10d, r9d               ; r10 = sl (0..45)
    shl     r10, 27                 ; * 128 MiB
    add     r10, [cb_v16_atom_swa_kv_base + rbx*8]
    mov     [rax + 0x60], r10
    mov     r11, [cb_v16_atom_swa_ws + rbx*8]
    lea     r9, [r11 + CB_V16_SWA_WS_KV_INDICES]
    mov     [rax + 0x68], r9
    xor     r9d, r9d
    xor     r10d, r10d
    cmp     dword [cb_v16_atom_swa_act], 0
    je      .qkv_fp8_atom_qg_set
    lea     r9, [r11 + CB_V16_SWA_WS_Q_FP8]
    lea     r10, [r11 + CB_V16_SWA_WS_GATE_BF16]
.qkv_fp8_atom_qg_set:
    mov     [rax + 0x70], r9
    mov     [rax + 0x78], r10
.qkv_fp8_no_atom:
%endif

    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    CB_PROF_SUB 1
    jmp     .gqa_dispatch_fp8

.qkvg_bf16:
    mov     edi, ebx
    mov     esi, CK_QKVG_ROPE_PKV
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.qkvg_out]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.attn_gate]
    mov     [rax + 0x10], rdx
    ; BF16 KV pool plane offsets
    lea     r10, [cb_kv_bf16_k_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x18], r9
    lea     r10, [cb_kv_bf16_v_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x20], r9
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
%else
    mov     rdx, [rsp + 40]
%endif
    lea     r10, [rdx + CB_SM_TOK_META]
    mov     [rax + 0x28], r10
    ; Select bt_full vs bt_swa based on MuseLayer.is_full_attn
    mov     ecx, [r8 + MuseLayer.is_full_attn]
%ifdef CB_META_VRAM
    mov     r10, [cb_meta_swa + rbx*8]
    test    ecx, ecx
    jz      .qkv_bt_ok
    mov     r10, [cb_meta_full + rbx*8]
%elifdef MS_SPX_TP4
    mov     r10, [cb_cur_bt_swa]
    test    ecx, ecx
    jz      .qkv_bt_ok
    mov     r10, [cb_cur_bt_full]
%else
    lea     r10, [rdx + CB_SM_BT_SWA]
    test    ecx, ecx
    jz      .qkv_bt_ok
    lea     r10, [rdx + CB_SM_BT_FULL]
%endif
.qkv_bt_ok:
    mov     [rax + 0x30], r10
    mov     edx, [rsp + 8]
    mov     [rax + 0x38], edx       ; M
    mov     dword [rax + 0x3C], MS_Q_PER_GPU
    mov     dword [rax + 0x40], MS_KV_PER_GPU
    mov     [rax + 0x44], ecx       ; is_full_attn
    mov     edx, [rsp + 20]
    mov     [rax + 0x48], edx       ; max_pages_req
    mov     dword [rax + 0x4C], MS_QK_SCALE_F32

    ; grid_x = M * 256 (8-Wave32/token -> 36x fewer WGs: 18432 -> 512!)
    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    CB_PROF_SUB 1

    ; A4. Adaptive BF16 GQA: k_gqa_paged_wmma_bf16 for n_tiles < 8 (c <= 7), else k_gqa_mixed_batch_wmma_bf16 (8x less KV reads!)
    cmp     dword [rsp + 12], 8
    jae     .gqa_use_mixed

    ; Fast Split-KV Paged GQA (M * kv_heads_pg WGs = 64..384 WGs for c=4..24!)
    mov     edi, ebx
    mov     esi, CK_GQA_PAGED
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [rax + 0x08], rdx
    lea     r10, [cb_kv_bf16_k_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x10], r9        ; k_pool
    lea     r10, [cb_kv_bf16_v_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x18], r9        ; v_pool
    mov     rdx, [rbp + CbGpuWs.attn_gate]
    mov     [rax + 0x20], rdx
    mov     edx, [rsp + 20]
    mov     [rax + 0x28], edx       ; max_pages_req
    mov     edx, [rsp + 8]
    mov     [rax + 0x2C], edx       ; M
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    mov     [rax + 0x30], ecx       ; is_full_attn
    mov     dword [rax + 0x34], MS_Q_PER_GPU
    mov     dword [rax + 0x38], MS_KV_PER_GPU
    mov     dword [rax + 0x3C], 0xFFFFFFFF ; linear block_table
    mov     qword [rax + 0x40], 0   ; out_f32 = NULL
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
%else
    mov     rdx, [rsp + 40]
%endif
    lea     r10, [rdx + CB_SM_TOK_META]
    mov     [rax + 0x48], r10       ; tok_meta_ptr
%ifdef CB_META_VRAM
    mov     r10, [cb_meta_swa + rbx*8]
    test    ecx, ecx
    jz      .gqap_bt_ok
    mov     r10, [cb_meta_full + rbx*8]
%elifdef MS_SPX_TP4
    mov     r10, [cb_cur_bt_swa]
    test    ecx, ecx
    jz      .gqap_bt_ok
    mov     r10, [cb_cur_bt_full]
%else
    lea     r10, [rdx + CB_SM_BT_SWA]
    test    ecx, ecx
    jz      .gqap_bt_ok
    lea     r10, [rdx + CB_SM_BT_FULL]
%endif
.gqap_bt_ok:
    mov     [rax + 0x50], r10       ; block_table_ptr
    mov     qword [rax + 0x58], 0

    mov     ecx, [rsp + 8]
    imul    ecx, ecx, (MS_KV_PER_GPU * 256)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 18432
    call    kfd_mgpu_enqueue
    jmp     .gqa_done

.gqa_use_mixed:
    ; Use Split-KV Mixed-Batch GQA to eliminate 1.33-wave tail on 96 CUs:
    ; - Full-attn long-context (seq_pos >= 2048): n_splits = 6 (M <= 512) or 3 (M > 512)
    ; - Medium/short-context (seq_pos >= 512 && n_tiles >= 16, BOTH SWA and Full!):
    ; n_splits = 3 -> exact // 96 CUs at c=16/32/64!
    mov     r8, [rsp + 24]
    mov     rdx, [rsp + 40]
    mov     eax, [rdx + CB_SM_ATTN_TILES + 4]
    cmp     dword [r8 + MuseLayer.is_full_attn], 0
    je      .gqa_chk_sp3
    cmp     eax, 2048
    jb      .gqa_chk_sp3
    mov     r13d, 6
    cmp     dword [rsp + 8], 512
    jbe     .gqa_ns_ok
    mov     r13d, 3
    jmp     .gqa_ns_ok
.gqa_chk_sp3:
    cmp     eax, 512
    jb      .gqa_use_nosplit
    ; Eight B8 decode requests give 8 * 2 KV heads * 6 splits = 96 WGs.
    ; Check the request count too. Four 16-row prefill tails also form eight tiles.
    cmp     dword [rsp + 12], 8
    jne     .gqa_check_large
    cmp     dword [rsp + 8], 64
    jne     .gqa_use_nosplit
    mov     rdx, [rsp + 0]
    cmp     qword [rdx + CbFwdArgs.n_decode_reqs], 8
    jne     .gqa_use_nosplit
    mov     r13d, 6
    jmp     .gqa_ns_ok
.gqa_check_large:
    cmp     dword [rsp + 12], 16
    jb      .gqa_use_nosplit
    mov     r13d, 3
.gqa_ns_ok:

    mov     edi, ebx
    mov     esi, CK_GQA_MIXED_SPLITKV
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx       ; O_part (+0)
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [rax + 0x08], rdx
    lea     r10, [cb_kv_bf16_k_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x10], r9        ; k_pool
    lea     r10, [cb_kv_bf16_v_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x18], r9        ; v_pool
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    add     rdx, CB_SK_ML_OFF
    mov     [rax + 0x20], rdx       ; ml_part
    mov     edx, [rsp + 20]
    mov     [rax + 0x28], edx       ; max_pages_req
    mov     edx, [rsp + 12]
    mov     [rax + 0x2C], edx       ; n_tiles
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    mov     [rax + 0x30], ecx       ; is_full_attn
    mov     dword [rax + 0x34], MS_Q_PER_GPU
    mov     dword [rax + 0x38], MS_KV_PER_GPU
    mov     dword [rax + 0x3C], 0xFFFFFFFF ; linear block_table
    mov     edx, [rsp + 8]
    mov     [rax + 0x40], edx       ; M_total
    mov     [rax + 0x44], r13d      ; n_splits
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
    mov     r10, [cb_meta_swa + rbx*8]
    test    ecx, ecx
    jz      .gqa_bt_ok
    mov     r10, [cb_meta_full + rbx*8]
%elifdef MS_SPX_TP4
    mov     rdx, [rsp + 40]
    mov     r10, [cb_cur_bt_swa]
    test    ecx, ecx
    jz      .gqa_bt_ok
    mov     r10, [cb_cur_bt_full]
%else
    mov     rdx, [rsp + 40]
    lea     r10, [rdx + CB_SM_BT_SWA]
    test    ecx, ecx
    jz      .gqa_bt_ok
    lea     r10, [rdx + CB_SM_BT_FULL]
%endif
.gqa_bt_ok:
    mov     [rax + 0x48], r10
    lea     r10, [rdx + CB_SM_ATTN_TILES]
    mov     [rax + 0x50], r10
    mov     qword [rax + 0x58], 0

    ; grid_x = n_tiles * kv_heads_pg * n_splits * 256
    mov     ecx, [rsp + 12]
    imul    ecx, r13d
    imul    ecx, ecx, (MS_KV_PER_GPU * 256)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 18432
    call    kfd_mgpu_enqueue

    ; A4b. FlashDecoding Log-Sum-Exp Merge + Per-Head RMSNorm + Sigmoid Gate -> attn_out_bf16
.gqa_splitkv_merge:
    mov     edi, ebx
    mov     esi, CK_GQA_SPLITKV_MERGE
%ifdef MS_SPX_TP4
    cmp     dword [cb_v21_p7m_merge_en], 0
    je      .gqa_merge_kid_ok
    cmp     r13d, 16
    jb      .gqa_merge_kid_ok
    mov     esi, CK_GQA_SPLITKV_MERGE_PAR
.gqa_merge_kid_ok:
%endif
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
%ifdef CB_S7
    CB_S7_OFFSET 12
%endif
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x08], rdx       ; O_part
    add     rdx, CB_SK_ML_OFF
    mov     [rax + 0x10], rdx       ; ml_part
    mov     rdx, [rbp + CbGpuWs.attn_gate]
%ifdef CB_S7
    CB_S7_OFFSET 13
%endif
    mov     [rax + 0x18], rdx
    mov     ecx, [rsp + 8]
    imul    ecx, ecx, MS_Q_PER_GPU  ; total_heads = M * 16
    mov     [rax + 0x20], ecx
    mov     [rax + 0x24], r13d      ; n_splits
    mov     qword [rax + 0x28], 0

    shl     ecx, 5                  ; total_heads * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    jmp     .gqa_done

.gqa_dispatch_fp8:
    ; Native HW FP8 WMMA Split-KV GQA (or v16 ATOM Q8 full / v16c ATOM SWA 2tg)
    mov     r8, [rsp + 24]
%ifdef MS_SPX_TP4
    cmp     dword [r8 + MuseLayer.is_full_attn], 0
    je      .gqa_fp8_chk_swa
    cmp     dword [cb_v16_atom_full_act], 0
    je      .gqa_fp8_not_atom

    ; --- v16 ATOM Q8 Persistent Head-Major Full Attention (16 full layers) ---
    mov     edi, ebx
    mov     esi, 256
    call    cb_alloc_ka
    mov     r15, rax                ; r15 = 256 B AtomV16HmPsKernelArgs*

    push    r13
    mov     r13, rsp
    and     rsp, -16
    sub     rsp, 112                ; [rsp+0..0x5F]=AtomV16KaParams (96 B), [rsp+0x60]=t0_ns
    mov     r11, [cb_v16_atom_ws + rbx*8]
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rsp + 0x00], rdx       ; out_bf16
    lea     rdx, [r11 + CB_V16_WS_Q_FP8]
    mov     [rsp + 0x08], rdx       ; q_fp8
    lea     rdx, [r11 + CB_V16_WS_GATE_BF16]
    mov     [rsp + 0x10], rdx       ; gate_bf16
    mov     r9d, r14d
    shr     r9d, 2                  ; fl = il >> 2 (0..15)
    mov     r10d, [cb_v16_atom_kv_pages]
    imul    r9, r10
    shl     r9, 17                  ; * 131072 B/page
    add     r9, [cb_v16_atom_kv_base + rbx*8]
    mov     [rsp + 0x18], r9        ; kv_layer_base
    lea     rdx, [r11 + CB_V16_WS_META]
    mov     [rsp + 0x20], rdx       ; meta_dev_va
    lea     rdx, [r11 + CB_V16_WS_CTX_LENS]
    mov     [rsp + 0x28], rdx       ; ctx_lens_va
    lea     rdx, [r11 + CB_V16_WS_KV_IDX]
    mov     [rsp + 0x30], rdx       ; kv_indices_va
    lea     rdx, [r11 + CB_V16_WS_SPLIT_O]
    mov     [rsp + 0x38], rdx       ; split_o_va
    lea     rdx, [r11 + CB_V16_WS_SPLIT_LSE]
    mov     [rsp + 0x40], rdx       ; split_lse_va
    lea     rdx, [r11 + CB_V16_WS_COUNTERS]
    mov     [rsp + 0x48], rdx       ; counters_base
    lea     rdx, [r11 + CB_V16_WS_STATUS]
    mov     [rsp + 0x50], rdx       ; status_base
    mov     eax, r14d
    shr     eax, 2
    mov     [rsp + 0x58], eax       ; fl (0..15)
    mov     dword [rsp + 0x5C], 8   ; max_batch = ATOM_V16_MAX_BATCH

    cmp     dword [cb_v16_timing_en], 0
    je      .gqa_fill_no_t0
    call    cb_v16_now_ns
    mov     [rsp + 0x60], rax
.gqa_fill_no_t0:
    mov     rdi, r15
    mov     rsi, rsp
    call    atom_v16_fill_ka
    cmp     dword [cb_v16_timing_en], 0
    je      .gqa_fill_no_t1
    call    cb_v16_now_ns
    sub     rax, [rsp + 0x60]
    add     [cb_v16_t_fill_ns], rax
.gqa_fill_no_t1:
    mov     rsp, r13
    pop     r13

    mov     edi, ebx
    mov     rsi, [cb_v16_atom_q8_desc_va + rbx*8]
    mov     rdx, r15
    mov     ecx, CB_V16_ATOM_GRID_X
    mov     r8d, CB_V16_ATOM_BLOCK_X
    mov     r9d, CB_V16_ATOM_LDS_BYTES
    call    kfd_mgpu_enqueue

    test    ebx, ebx
    jnz     .gqa_atom_done
    inc     qword [cb_v16_stat_atom_disps]
.gqa_atom_done:
    jmp     .gqa_done

.gqa_fp8_chk_swa:
    cmp     dword [cb_v16_atom_swa_act], 0
    je      .gqa_fp8_not_atom

    ; --- v16c ATOM SWA 2tg No-Preload Head-Major Attention (46 SWA layers) ---
    mov     edi, ebx
    mov     esi, 144
    call    cb_alloc_ka
    mov     r15, rax                ; r15 = 144 B AtomV16HmSwaKernelArgs*

    push    r13
    mov     r13, rsp
    and     rsp, -16
    sub     rsp, 64                 ; [rsp+0..0x3F] = AtomV16SwaKaParams (64 B)
    mov     r11, [cb_v16_atom_swa_ws + rbx*8]
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rsp + 0x00], rdx       ; out_bf16
    lea     rdx, [r11 + CB_V16_SWA_WS_Q_FP8]
    mov     [rsp + 0x08], rdx       ; q_fp8
    lea     rdx, [r11 + CB_V16_SWA_WS_GATE_BF16]
    mov     [rsp + 0x10], rdx       ; gate_bf16
    ; kv_layer_base = cb_v16_atom_swa_kv_base[g] + ((u64)sl << 27), sl = il - ((il + 2) >> 2)
    lea     r9d, [r14d + 2]
    shr     r9d, 2
    mov     r10d, r14d
    sub     r10d, r9d               ; r10 = sl (0..45)
    shl     r10, 27                 ; * 128 MiB
    add     r10, [cb_v16_atom_swa_kv_base + rbx*8]
    mov     [rsp + 0x18], r10       ; kv_layer_base
    lea     rdx, [r11 + CB_V16_SWA_WS_CTX_LENS]
    mov     [rsp + 0x20], rdx       ; ctx_lens_va
    lea     rdx, [r11 + CB_V16_SWA_WS_KV_INDPTR]
    mov     [rsp + 0x28], rdx       ; kv_indptr_va
    lea     rdx, [r11 + CB_V16_SWA_WS_KV_INDICES]
    mov     [rsp + 0x30], rdx       ; kv_indices_va
    mov     eax, [cb_v16_swa_plan_out + 0x04] ; batch (1..64)
    mov     [rsp + 0x38], eax       ; batch
    mov     dword [rsp + 0x3C], 0

    mov     rdi, r15
    mov     rsi, rsp
    call    atom_v16_swa_fill_ka
    mov     rsp, r13
    pop     r13

    mov     ecx, [cb_v16_swa_plan_out + 0x04]
    mov     rsi, [cb_v16_atom_swa_desc_va + rbx*8]
    ; v22: plain 1tg (B * 4 WGs) when batch >= PLASM_V22_SWA_1TG_MIN_B and the 1tg .co is loaded
    mov     eax, [cb_v22_swa_1tg_min_b]
    test    eax, eax
    jz      .gqa_swa_2tg
    cmp     ecx, eax
    jb      .gqa_swa_2tg
    mov     rax, [cb_v22_swa_1tg_desc_va + rbx*8]
    test    rax, rax
    jz      .gqa_swa_2tg
    mov     rsi, rax
    shl     ecx, 10                 ; grid_x = batch * 4 WGs * 256 threads (1tg)
    test    ebx, ebx
    jnz     .gqa_swa_enq
    inc     qword [cb_v22_stat_swa_1tg_disps]
    jmp     .gqa_swa_enq
.gqa_swa_2tg:
    shl     ecx, 11                 ; grid_x = batch * 8 WGs * 256 threads (2tg)
.gqa_swa_enq:
    mov     edi, ebx
    mov     rdx, r15
    mov     r8d, CB_V16_SWA_BLOCK_X
    mov     r9d, CB_V16_SWA_LDS_BYTES
    call    kfd_mgpu_enqueue

    test    ebx, ebx
    jnz     .gqa_swa_done
    inc     qword [cb_v16_stat_swa_disps]
.gqa_swa_done:
    jmp     .gqa_done

.gqa_fp8_not_atom:
    mov     r8, [rsp + 24]
    ; Empirically optimal 256-CU SPX Split-KV sizing + zero-merge fused n_splits==1:
    ; - SWA & short Full-Attn (<8192): cap at r11d=4 (avoids +113us/L merge regression at c=4..16!)
    ;   and target_wgs=256 so base_wgs>=256 uses fused n_splits==1 (-31us/L)
    ; - Long Full-Attn (>=8192): target_wgs=1024, r11d=64 (4 WGs/CU even at c=64, 1M ctx scaling!)
    mov     eax, [cb_max_seq_pos]
    add     eax, 8                  ; eff_len = max_seq_pos + 8
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    test    ecx, ecx
%ifdef CB_S7
    jz      .s7_stock_size
    cmp     dword [cb_s7_dec], 0
    je      .s7_stock_size
    mov     dword [cb_s7_pass], 1
    ; Mode 2 computes one split count using the original M and tile count.
    cmp     dword [cb_s7_mode], 2
    je      .sp4_len_ok
    mov     rax, [cb_s7_dec]
    mov     [rsp + 8], rax
    mov     eax, [cb_s7_dec_end]
    jmp     .sp4_len_ok
.s7_stock_size:
    test    ecx, ecx
%endif
    jnz     .sp4_len_ok
    cmp     eax, 2048
    jbe     .sp4_len_ok
    mov     eax, 2048               ; SWA window cap
.sp4_len_ok:
    cmp     eax, 256
    jb      .gqa_fp8_sp1
    ; base_wgs = n_tiles * MS_KV_PER_GPU (4) -> r8d
    mov     r8d, [rsp + 12]
    shl     r8d, 2
    ; max_useful = ceil(eff_len / 128) (avoids excess Q-quant & O_part write overhead!)
    lea     r10d, [eax + 127]
    shr     r10d, 7
    ; target_wgs (r9d) & max_cap (r11d):
    ; - SWA & short Full (<8192): target=256, max_cap=4 (or 16 for c=1 eff_len>=1536)
    ; - Long Full (>=8192): target=1024, max_cap=64 (16-way parallel merge -> 4 bursts)
    mov     r11d, 4
    mov     r9d, 256
    cmp     dword [rsp + 12], 1
    jne     .sp4_cap_def
    mov     edx, 1536
%ifdef CB_DECODE_KNOBS
    cmp     dword [cb_v21_swa_thresh768_en], 0
    je      .sp4_c1_thr_ok
    mov     edx, 768
.sp4_c1_thr_ok:
%endif
    cmp     eax, edx
    jb      .sp4_cap_def
    test    ecx, ecx
    jnz     .sp4_swa_knob_skip
    cmp     eax, 1536               ; NEVER broaden SWA_SPLITS=33 override below 1536!
    jb      .sp4_swa_knob_skip
    mov     r13d, [cb_swa_splits]
    test    r13d, r13d
    jz      .sp4_swa_knob_skip
    mov     eax, 12288
    xor     edx, edx
    mov     ecx, [rsp + 8]
    div     ecx
    cmp     r13d, eax
    jbe     .gqa_fp8_ns_ok
    mov     r13d, eax
    jmp     .gqa_fp8_ns_ok
.sp4_swa_knob_skip:
    mov     r11d, 16
    lea     r10d, [eax + 63]
    shr     r10d, 6
.sp4_cap_def:
    test    ecx, ecx
    jz      .sp4_tgt_ok
    cmp     eax, 8192
    jb      .sp4_tgt_ok
    mov     r9d, 1024
    mov     r11d, 64
.sp4_tgt_ok:
    ; want_splits = (target_wgs + base_wgs - 1) / base_wgs
    lea     eax, [r9d + r8d - 1]
    xor     edx, edx
    div     r8d
    mov     r13d, eax
    ; Clamp to max_cap
    cmp     r13d, r11d
    jbe     .sp4_cap_ok
    mov     r13d, r11d
.sp4_cap_ok:
    ; Clamp to max_useful
    cmp     r13d, r10d
    jbe     .sp4_mu_ok
    mov     r13d, r10d
.sp4_mu_ok:
    ; Clamp to memory budget: floor(12288 / M) so O_part <= 96 MiB (CB_SK_ML_OFF)
    mov     eax, 12288
    xor     edx, edx
    mov     ecx, [rsp + 8]
    div     ecx
    cmp     r13d, eax
    jbe     .sp4_mem_ok
    mov     r13d, eax
.sp4_mem_ok:
    ; Round down to largest power-of-2 <= r13d (1,2,4,8,16,32,64)
    mov     eax, 1
.sp4_p2_lp:
    lea     ecx, [eax * 2]
    cmp     ecx, r13d
    ja      .sp4_p2_done
    mov     eax, ecx
    jmp     .sp4_p2_lp
.sp4_p2_done:
    mov     r13d, eax
    jmp     .gqa_fp8_ns_ok
%else
    mov     rdx, [rsp + 40]
    mov     eax, [rdx + CB_SM_ATTN_TILES + 4]   ; tile0.seq_pos
    cmp     dword [r8 + MuseLayer.is_full_attn], 0
    je      .gqa_fp8_chk_sp3
    cmp     eax, 2048
    jb      .gqa_fp8_chk_sp3
    mov     r13d, 6
    cmp     dword [rsp + 8], 512
    jbe     .gqa_fp8_ns_ok
    mov     r13d, 3
    jmp     .gqa_fp8_ns_ok
.gqa_fp8_chk_sp3:
    cmp     eax, 512
    jb      .gqa_fp8_sp1
    cmp     dword [rsp + 12], 16
    jae     .gqa_fp8_sp3
    cmp     dword [rsp + 8], 512
    ja      .gqa_fp8_sp3
    mov     r13d, 6
    jmp     .gqa_fp8_ns_ok
.gqa_fp8_sp3:
    mov     r13d, 3
    jmp     .gqa_fp8_ns_ok
%endif
.gqa_fp8_sp1:
    mov     r13d, 1
.gqa_fp8_ns_ok:
%ifdef CB_S7
    ; The equal-split control narrows M only after the sizing decision.
    cmp     dword [cb_s7_pass], 1
    jne     .s7_size_ready
    mov     rax, [cb_s7_dec]
    mov     [rsp + 8], rax
.s7_size_ready:
%endif
%ifdef CB_S4
    mov     dword [cb_s4_active], 0
%endif
%ifdef CB_S3
    mov     dword [cb_s3_part], 0
    cmp     dword [cb_s3_plan + 4], 0
    je      .s3_default
    mov     rdx, [rsp + 24]
    cmp     dword [rdx + MuseLayer.is_full_attn], 0
    je      .s3_default
    ; The body, CK64 edges, CK64 control and merge all use this split count.
    ; M includes decode rows. With 256 <= M <= 4096, M*S <= 8192.
    mov     r13d, 16
    cmp     dword [rsp + 8], 512
    jbe     .s3_sized
    mov     r13d, 8
    cmp     dword [rsp + 8], 1024
    jbe     .s3_sized
    mov     r13d, 4
    cmp     dword [rsp + 8], 2048
    jbe     .s3_sized
    mov     r13d, 2
.s3_sized:
    cmp     dword [cb_s3_mode], 1
    jne     .s3_default
    mov     dword [cb_s3_part], 1
    mov     esi, CK_S3
    jmp     .s3_select
.s3_default:
%endif
%ifdef MS_SPX_TP4
    call    cb_pick_swa_kid
%else
    mov     esi, CK_GQA_MIXED_SPLITKV_FP8
%endif
%ifdef CB_S4
    mov     dword [cb_s4_active], 0
    mov     rdx, [rsp + 24]
    cmp     dword [rdx + MuseLayer.is_full_attn], 1
    jne     .s4_selected
    call    cb_select_s4
.s4_selected:
%endif
%ifdef MS_SPX_TP4
    ; Opt-in v21 full-attn kernels (ONLY when S4 did NOT claim the layer; S4 OPT=3 always keeps priority!)
    ; and opt-in 28af64e P7S-SWA on 1-tile SWA decode (default 0; PLASM_CB_P7S_SWA=1 to enable).
    mov     rdx, [rsp + 24]
    cmp     dword [rdx + MuseLayer.is_full_attn], 0
    je      .gqa_v21_chk_p7s_swa
%ifdef CB_S4
    cmp     dword [cb_s4_active], 0
    jne     .gqa_v21_kid_done
%endif
    ; 1) Opt-in K64 LS2 extend (PLASM_V21_K64_EXTEND=1): single-request full-attn prefill M>=256, n_tiles>=4
    cmp     dword [cb_v21_k64_extend_en], 0
    je      .gqa_v21_chk_p7s
%ifdef CB_S7
    cmp     dword [cb_s7_pass], 0
    jne     .gqa_v21_chk_p7s
%endif
    cmp     dword [cb_all_same_req], 0
    je      .gqa_v21_chk_p7s
    cmp     dword [rsp + 8], 256
    jb      .gqa_v21_chk_p7s
    cmp     dword [rsp + 12], 4
    jb      .gqa_v21_chk_p7s
    mov     esi, CK_GQA_EXTEND_FP8
    jmp     .gqa_v21_kid_done
.gqa_v21_chk_p7s_swa:
    ; Opt-in P7S-SWA (28af64e): shared-LDS P7S-BAL on 1-tile SWA decode steps (seq_pos>=1536, cap n_splits<=8, PLASM_CB_P7S_SWA=1 to enable; default 0)
    cmp     dword [cb_p7s_swa_on], 0
    je      .gqa_v21_kid_done
    cmp     dword [rsp + 12], 1
    jne     .gqa_v21_kid_done
    cmp     r13d, 2
    jb      .gqa_v21_kid_done
    mov     rdx, [rsp + 40]
    cmp     dword [rdx + CB_SM_ATTN_TILES + 4], 1536
    jb      .gqa_v21_kid_done
    cmp     r13d, 8
    jbe     .gqa_v21_p7s_swa_go
    mov     r13d, 8
.gqa_v21_p7s_swa_go:
    mov     esi, CK_GQA_DECODE_SHKV_FP8
    jmp     .gqa_v21_kid_done
.gqa_v21_chk_p7s:
    ; 2) Opt-in P7S-BAL (PLASM_V21_P7S_BAL=1): full-attn seq_pos>=4096, n_splits>=2 (only when S4 inactive!)
    cmp     dword [cb_v21_p7s_bal_en], 0
    je      .gqa_v21_kid_done
    cmp     r13d, 1
    je      .gqa_v21_kid_done
    mov     rdx, [rsp + 40]
%ifdef CB_S7
    cmp     dword [cb_s7_pass], 2
    jne     .gqa_v21_p7s_t0
    cmp     dword [rdx + CB_SM_S7_TILES + 4], 4096
    jb      .gqa_v21_kid_done
    jmp     .gqa_v21_p7s_set
.gqa_v21_p7s_t0:
%endif
    cmp     dword [rdx + CB_SM_ATTN_TILES + 4], 4096
    jb      .gqa_v21_kid_done
.gqa_v21_p7s_set:
    mov     esi, CK_GQA_DECODE_SHKV_FP8
.gqa_v21_kid_done:
%endif
.s3_select:
%ifdef MS_SPX_TP4
    mov     [cb_gqa_kid], esi       ; save exact chosen GQA kernel ID
%endif
    mov     edi, ebx
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
%ifdef MS_SPX_TP4
    cmp     dword [cb_gqa_kid], CK_GQA_EXTEND_FP8
    je      .gqa_fp8_ka_split       ; K64 extend always writes O_part + ml_part (even for n_splits == 1!)
%endif
    cmp     r13d, 1
    je      .gqa_fp8_ka_fused
.gqa_fp8_ka_split:
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx       ; O_part (+0)
    add     rdx, CB_SK_ML_OFF
    mov     [rax + 0x20], rdx       ; ml_part
    mov     [rax + 0x44], r13d      ; n_splits (>= 2)
    jmp     .gqa_fp8_ka_rest
.gqa_fp8_ka_fused:
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
%ifdef CB_S7
    CB_S7_OFFSET 12
%endif
    mov     [rax + 0x00], rdx       ; direct out_bf16
    mov     rdx, [rbp + CbGpuWs.attn_gate]
%ifdef CB_S7
    CB_S7_OFFSET 13
%endif
    mov     [rax + 0x20], rdx       ; attn_gate (for fused RMSNorm + sigmoid + BF16!)
    mov     dword [rax + 0x44], 0   ; n_splits == 0 -> fused single-split epilogue!
.gqa_fp8_ka_rest:
    mov     rdx, [rbp + CbGpuWs.q_rot]
%ifdef CB_S7
    CB_S7_OFFSET 13
%endif
    mov     [rax + 0x08], rdx
    lea     r10, [cb_kv_fp8_k_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x10], r9        ; k_pool (FP8)
    lea     r10, [cb_kv_fp8_v_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x18], r9        ; v_pool (FP8)
    mov     edx, [rsp + 20]
    mov     [rax + 0x28], edx       ; max_pages_req
    mov     edx, [rsp + 12]
    mov     [rax + 0x2C], edx       ; n_tiles
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    mov     [rax + 0x30], ecx       ; is_full_attn
    mov     dword [rax + 0x34], MS_Q_PER_GPU
    mov     dword [rax + 0x38], MS_KV_PER_GPU
    mov     dword [rax + 0x3C], 0xFFFFFFFF
    mov     edx, [rsp + 8]
    mov     [rax + 0x40], edx       ; M_total
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
    mov     r10, [cb_meta_swa + rbx*8]
    test    ecx, ecx
    jz      .gqa_fp8_bt_ok
    mov     r10, [cb_meta_full + rbx*8]
%elifdef MS_SPX_TP4
    mov     rdx, [rsp + 40]
    mov     r10, [cb_cur_bt_swa]
    test    ecx, ecx
    jz      .gqa_fp8_bt_ok
    mov     r10, [cb_cur_bt_full]
%else
    mov     rdx, [rsp + 40]
    lea     r10, [rdx + CB_SM_BT_SWA]
    test    ecx, ecx
    jz      .gqa_fp8_bt_ok
    lea     r10, [rdx + CB_SM_BT_FULL]
%endif
.gqa_fp8_bt_ok:
    mov     [rax + 0x48], r10
    lea     r10, [rdx + CB_SM_ATTN_TILES]
%ifdef CB_S7
    cmp     dword [cb_s7_pass], 2
    jne     .s7_tiles_ready
    lea     r10, [rdx + CB_SM_S7_TILES]
.s7_tiles_ready:
%endif
    mov     [rax + 0x50], r10
    lea     r10, [cb_kv_fp8_sc_k_off]
    mov     r9, [cb_kv_scale_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x58], r9        ; k_scale_pool
    lea     r10, [cb_kv_fp8_sc_v_off]
    mov     r9, [cb_kv_scale_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x60], r9        ; v_scale_pool
    mov     qword [rax + 0x68], 0

%ifdef MS_SPX_TP4
    cmp     dword [cb_gqa_kid], CK_GQA_EXTEND_FP8
    jne     .gqa_v21_chk_enq_p7s
    ; K64 LS2 extend: ceil(n_tiles / 4) * MS_KV_PER_GPU * n_splits * 256, block_x=256, LDS=135296
    mov     ecx, [rsp + 12]
    add     ecx, 3
    shr     ecx, 2
    imul    ecx, r13d
    imul    ecx, ecx, (MS_KV_PER_GPU * 256)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 135296
    call    kfd_mgpu_enqueue
    jmp     .gqa_splitkv_merge
.gqa_v21_chk_enq_p7s:
    cmp     dword [cb_gqa_kid], CK_GQA_DECODE_SHKV_FP8
    jne     .gqa_v21_enq_std
    ; P7S-BAL: n_tiles * n_splits * MS_KV_PER_GPU * 128, block_x=128, LDS=27680
    mov     ecx, [rsp + 12]
    imul    ecx, r13d
    imul    ecx, ecx, (MS_KV_PER_GPU * 128)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 27680
    call    kfd_mgpu_enqueue
    jmp     .gqa_splitkv_merge
.gqa_v21_enq_std:
%endif
%ifdef CB_S3
    mov     ecx, [rsp + 12]
    mov     r8d, 256
    mov     r9d, 17408
%ifdef CB_S3
    cmp     dword [cb_s3_part], 0
    je      .s3_issue
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
%else
    mov     rdx, [rsp + 40]
%endif
    cmp     dword [cb_s3_part], 1
    jne     .s3_edge
    mov     ecx, [cb_s3_plan + 4]
    add     rdx, CB_SM_S3_BODY
    mov     r8d, 512
    mov     r9d, 9728
    jmp     .s3_args
.s3_edge:
    mov     ecx, [cb_s3_plan]
    add     rdx, CB_SM_S3_EDGE
.s3_args:
    mov     [rax + 0x2C], ecx
    mov     [rax + 0x50], rdx
.s3_issue:
%endif
    imul    ecx, r13d
    imul    ecx, MS_KV_PER_GPU
    imul    ecx, r8d
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
%ifdef CB_S4
    cmp     dword [cb_s4_active], 0
    je      .s4_lds_ready
    mov     r9d, 33792
.s4_lds_ready:
%endif
    call    kfd_mgpu_enqueue
%ifdef CB_S3
    cmp     dword [cb_s3_part], 1
    jne     .s3_merge
    cmp     dword [cb_s3_plan], 0
    je      .s3_merge
    ; Same Q, KV and partial buffers. Fresh kernargs and a disjoint row list.
    mov     dword [cb_s3_part], 2
%ifdef MS_SPX_TP4
    call    cb_pick_swa_kid
%else
    mov     esi, CK_GQA_MIXED_SPLITKV_FP8
%endif
    jmp     .s3_select
.s3_merge:
%endif
%else
    mov     ecx, [rsp + 12]
    imul    ecx, r13d
    imul    ecx, ecx, (MS_KV_PER_GPU * 256)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 17408
%ifdef CB_S4
    cmp     dword [cb_s4_active], 0
    je      .s4_lds_ready
    mov     r9d, 33792
.s4_lds_ready:
%endif
    call    kfd_mgpu_enqueue
%endif
    cmp     r13d, 1
    je      .gqa_done               ; fused single-split already wrote attn_out_bf16!
    jmp     .gqa_splitkv_merge

.gqa_use_nosplit:
    mov     edi, ebx
    mov     esi, CK_GQA_MIXED
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.q_rot]
    mov     [rax + 0x08], rdx
    lea     r10, [cb_kv_bf16_k_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x10], r9        ; k_pool
    lea     r10, [cb_kv_bf16_v_off]
    mov     r9, [cb_kv_base + rbx*8]
    add     r9, [r10 + r14*8]
    mov     [rax + 0x18], r9        ; v_pool
    mov     rdx, [rbp + CbGpuWs.attn_gate]
    mov     [rax + 0x20], rdx
    mov     edx, [rsp + 20]
    mov     [rax + 0x28], edx       ; max_pages_req
    mov     edx, [rsp + 12]
    mov     [rax + 0x2C], edx       ; n_tiles
    mov     ecx, [r8 + MuseLayer.is_full_attn]
    mov     [rax + 0x30], ecx       ; is_full_attn
    mov     dword [rax + 0x34], MS_Q_PER_GPU
    mov     dword [rax + 0x38], MS_KV_PER_GPU
    mov     dword [rax + 0x3C], 0xFFFFFFFF
    mov     qword [rax + 0x40], 0
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
    mov     r10, [cb_meta_swa + rbx*8]
    test    ecx, ecx
    jz      .gqa_ns_bt_ok
    mov     r10, [cb_meta_full + rbx*8]
%elifdef MS_SPX_TP4
    mov     rdx, [rsp + 40]
    mov     r10, [cb_cur_bt_swa]
    test    ecx, ecx
    jz      .gqa_ns_bt_ok
    mov     r10, [cb_cur_bt_full]
%else
    mov     rdx, [rsp + 40]
    lea     r10, [rdx + CB_SM_BT_SWA]
    test    ecx, ecx
    jz      .gqa_ns_bt_ok
    lea     r10, [rdx + CB_SM_BT_FULL]
%endif
.gqa_ns_bt_ok:
    mov     [rax + 0x48], r10
    lea     r10, [rdx + CB_SM_ATTN_TILES]
    mov     [rax + 0x50], r10
    mov     qword [rax + 0x58], 0

    mov     ecx, [rsp + 12]
    imul    ecx, ecx, (MS_KV_PER_GPU * 256)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 18432
    call    kfd_mgpu_enqueue

.gqa_done:
%ifdef CB_S7
    ; Both fused writers and merges reach this point. The next writer has
    ; an AQL barrier and reuses the completed pass's split scratch.
    cmp     dword [cb_s7_pass], 0
    je      .s7_finished
    cmp     dword [cb_s7_pass], 2
    je      .s7_restore
    mov     dword [cb_s7_pass], 2
    mov     rax, [cb_s7_pf]
    mov     [rsp + 8], rax
    cmp     dword [cb_s7_mode], 2
    je      .gqa_fp8_ns_ok          ; retain r13d from the decode pass
    mov     ecx, 1                  ; full attention
    mov     eax, [cb_s7_pf_end]
    jmp     .sp4_len_ok             ; use the ordinary TP4 selector
.s7_restore:
    mov     rax, [cb_s7_whole]
    mov     [rsp + 8], rax
    mov     dword [cb_s7_pass], 0
.s7_finished:
%endif
    CB_PROF_SUB 2
    ; A5. o_proj: [M, Q_DIM] x [8192, Q_DIM]^T
%ifdef MS_SPX_TP4
    cmp     dword [rsp + 8], 32
    jbe     .a5_tp4_m16_bcast
    mov     eax, 193
    cmp     dword [cb_v21_main_highm_en], 0
    je      .a5_rs_thr_ok
    mov     eax, 128
.a5_rs_thr_ok:
    cmp     dword [rsp + 8], eax
%else
    cmp     dword [rsp + 8], 48
%endif
    jb      .a5_std
    mov     edi, ebx
%ifdef MS_SPX_TP4
    cmp     dword [cb_v21_main_highm_en], 0
    je      .a5_rs_use_m64
    cmp     dword [rsp + 8], 512
    jb      .a5_rs_use_m64
    mov     esi, CK_GEMM_BF16_BIG_AB_RS
    jmp     .a5_rs_got_kid
.a5_rs_use_m64:
%endif
    mov     esi, CK_GEMM_BF16_M64_AB_RS
.a5_rs_got_kid:
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x00], rdx       ; local C_out
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x08], rdx       ; A
    mov     rdx, [r8 + MuseLayer.o_proj]
    mov     [rax + 0x10], rdx       ; B
    mov     ecx, [rsp + 8]
    mov     [rax + 0x18], ecx       ; M
    mov     dword [rax + 0x1C], MS_HIDDEN
    mov     dword [rax + 0x20], MS_Q_DIM_PER_GPU
    mov     dword [rax + 0x24], 1   ; split_k = 1
    mov     dword [rax + 0x28], 2   ; flags = 2 (LDS-staged B128_SYS RS push!)
    mov     dword [rax + 0x2C], 0
    xor     edx, edx
.a5_cp_rs:
    mov     r9, [cb_lamp_rs + rdx*8]
    mov     [rax + 0x30 + rdx*8], r9
    inc     edx
    cmp     edx, 8
    jl      .a5_cp_rs
    mov     [rax + 0x70], ebx       ; my_rank
    mov     edx, [rsp + 36]
    mov     [rax + 0x74], edx       ; rs_slot_off
    mov     qword [rax + 0x78], 0

%ifdef MS_SPX_TP4
    cmp     dword [cb_v21_main_highm_en], 0
    je      .a5_rs_m64_enq
    cmp     dword [rsp + 8], 512
    jb      .a5_rs_m64_enq
    ; BIG_AB_RS: grid_x = ((M + 127) >> 7) * (8192 / 128) * 128 = m_tiles << 13, block_x=128, LDS=110592
    add     ecx, 127
    shr     ecx, 7
    shl     ecx, 13
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 110592
    call    kfd_mgpu_enqueue
    jmp     .a5_done
.a5_rs_m64_enq:
%endif
    ; grid_x = ((M + 63) >> 6) * (8192 / 64) * 32 = m_tiles * 128 WGs * 32 threads = m_tiles << 12
    add     ecx, 63
    shr     ecx, 6
    shl     ecx, 12
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    mov     r9d, 55296
    call    kfd_mgpu_enqueue
    jmp     .a5_done

%ifdef MS_SPX_TP4
.a5_tp4_m16_bcast:
    ; v14 A1 unified producer: d3_o_push_n64 (128 N64 WGs x 512t, 118784B LDS, direct B128_SYS push + local_out)
    cmp     dword [cb_v14_a1_act], 0
    je      .a5_tp4_m16_legacy
    mov     edi, ebx
    mov     esi, CK_V14_D3_O_PUSH_N64
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     edx, edx
.a5_v14_cp:
    mov     rcx, [cb_lamp_rs + rdx*8]
    mov     [rax + rdx*8], rcx
    inc     edx
    cmp     edx, 4
    jl      .a5_v14_cp
    mov     r8, [rsp + 24]
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x20], rdx       ; local_out
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x28], rdx       ; A
    mov     rdx, [r8 + MuseLayer.o_proj]
    mov     [rax + 0x30], rdx       ; B
    mov     ecx, [rsp + 8]
    mov     [rax + 0x38], ecx       ; M (1..8)
    mov     dword [rax + 0x3C], MS_HIDDEN
    mov     dword [rax + 0x40], MS_Q_DIM_PER_GPU
    mov     dword [rax + 0x44], 4   ; split_k = 4
    mov     [rax + 0x48], ebx       ; my_rank
    mov     edx, [rsp + 36]
    mov     [rax + 0x4C], edx       ; rs_slot_off (exact slot rotated once at :5900!)
    mov     dword [rax + 0x50], 0   ; flags = 0
    mov     dword [rax + 0x54], 0
    mov     qword [rax + 0x58], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, (128 * 512)        ; 128 N64 WGs x 512t
    mov     r8d, 512
    mov     r9d, 118784
    call    kfd_mgpu_enqueue
    jmp     .a5_done

.a5_tp4_m16_legacy:
    ; M <= 32 (c=1..4): M16_N64_AB (sk=4 for M<=16, sk=2 for 17..32 -> 512 WGs!)
    ; + Fused k_cb_reduce_splitk_bcast8k_bf16 (eliminates separate reduce_sk + bcast8k!)
    mov     r13d, 4
    cmp     dword [rsp + 8], 16
    jbe     .a5_sk_ok
    mov     r13d, 2
.a5_sk_ok:
    mov     edi, ebx
    mov     esi, CK_GEMM_BF16_M16_AB
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.o_proj]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x18], ecx       ; M
    mov     dword [rax + 0x1C], MS_HIDDEN
    mov     dword [rax + 0x20], MS_Q_DIM_PER_GPU
    mov     [rax + 0x24], r13d      ; split_k (4 or 2)
    mov     qword [rax + 0x28], 0   ; flags = 0 (F32 partials)

    ; grid_x = ((M+15)>>4) * 128 * sk * 32 = 512 * 32 = 16384
    add     ecx, 15
    shr     ecx, 4
    shl     ecx, 7
    imul    ecx, r13d
    shl     ecx, 5
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    mov     r9d, 34560
%ifdef CB_D3
    test    dword [cb_d3_mode], 4
    jz      .d3_skip_O
    cmp     dword [rsp + 8], 8
    ja      .d3_skip_O
    cmp     r13d, 4
    jne     .d3_skip_O
    D3_SET  CK_D3_O, 8192, 4, 27648
.d3_skip_O:
%endif
    call    kfd_mgpu_enqueue

    ; When PLASM_CB_4WG=1 (default), skip reduce_sk_bcast8k — fused into 4-WG/token attn tail
    cmp     dword [cb_4wg_enabled], 0
    jne     .a5_done

    ; Fused Split-K reduce + local cb_p2p_a write + 3-peer B128_SYS 8K broadcast!
    mov     edi, ebx
    mov     esi, CK_REDUCE_SK_BCAST8K
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    xor     edx, edx
.a5_cp_bc:
    mov     r9, [cb_lamp_rs + rdx*8]
    mov     [rax + rdx*8], r9
    inc     edx
    cmp     edx, 8
    jl      .a5_cp_bc
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x48], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x50], ecx       ; M
    mov     [rax + 0x54], r13d      ; split_k
    mov     [rax + 0x58], ebx       ; my_rank
    mov     edx, [rsp + 36]
    mov     [rax + 0x5C], edx       ; rs_slot_off
    mov     qword [rax + 0x60], 0
    mov     qword [rax + 0x68], 0

    shl     ecx, 10                 ; M * 16 * 64
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_norel
    jmp     .a5_done
%endif

.a5_std:
    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], MS_Q_DIM_PER_GPU
    mov     dword [rsp + 8], 1      ; out_bf16 = 1 (BF16)
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     rcx, [r8 + MuseLayer.o_proj]
    mov     r8d, [rsp + 16 + 8]
    mov     r9d, MS_HIDDEN
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.a5_done:
    CB_PROF_SUB 3

    inc     ebx
    jmp     .attn_g

.attn_ar:
    CB_PROF_MARK 0
    ; A6. Fused 8K BF16 RS+AG + post_attn_norm + res_gate_attn + pre_ffn_norm -> x_bf16!
    ; When M >= 48, push_rs ALREADY fused into o_proj (flags=2 B128_SYS)!
    mov     edi, [rsp + 8]
    mov     esi, r14d
%ifdef MS_SPX_TP4
    cmp     edi, 32
    jbe     .a6_tp4_1hop_nopush
    mov     eax, 193
    cmp     dword [cb_v21_main_highm_en], 0
    je      .a6_rs_thr_ok
    mov     eax, 128
.a6_rs_thr_ok:
    cmp     edi, eax
%else
    cmp     edi, 48
%endif
    jb      .a6_std
    mov     edx, [rsp + 36]
    call    cb_ar_attn_tail_bf16_nopush
    jmp     .a6_done
%ifdef MS_SPX_TP4
.a6_tp4_1hop_nopush:
    mov     edx, [rsp + 36]
    cmp     dword [cb_v14_a1_act], 0
    je      .a6_tp4_v13
    call    cb_ar_attn_tail_v14_recv
    jmp     .a6_done
.a6_tp4_v13:
    cmp     dword [cb_4wg_enabled], 0
    je      .a6_tp4_1wg
    call    cb_ar_attn_tail_4wg_tp4
    jmp     .a6_done
.a6_tp4_1wg:
    call    cb_ar_attn_tail_1hop_nopush
    jmp     .a6_done
%endif
.a6_std:
    call    cb_ar_attn_tail_bf16
.a6_done:
    CB_PROF_MARK 1

    ; --- Stage B: Router/PreExp + Fused Split+PushAG(BF16) + Router + Parallel Bucket ---
    call    cb_next_ag_slot
    mov     [rsp + 36], eax         ; save ag_slot_off for fused push_ag + ag_preexp_norm_q4
    xor     ebx, ebx
.ffn_pre_g:
    cmp     ebx, [g_n_gpus]
    jge     .preexp_ag

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    ; B4. router_preexp_proj: [M, 8192] x [768, 8192]^T -> rtr_preexp_out (M32/M64 TDM)
    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], MS_HIDDEN
%ifdef MS_SPX_TP4
    ; Opt-in v21 (PLASM_V21_MAIN_HIGHM=1): M >= 64 -> raw F32 partials fused into B5+B6!
    xor     eax, eax
    cmp     dword [cb_v21_main_highm_en], 0
    je      .b4_ob_ok
    cmp     dword [rsp + 16 + 8], 64
    jb      .b4_ob_ok
    mov     eax, 2
.b4_ob_ok:
    mov     [rsp + 8], eax
%else
    mov     dword [rsp + 8], 0      ; out_bf16 = 0 (F32)
%endif
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.rtr_preexp_out]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [r8 + MuseLayer.router_preexp_proj]
    mov     r8d, [rsp + 16 + 8]
    mov     r9d, (256 + MS_PRE_EXP_PER_GPU)
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
%ifdef MS_SPX_TP4
    mov     [cb_rtr_sk], eax
    ; When cb_4wg_enabled!=0 and M<=16, skip B5+B6 here and run fused (B5+B8) || (B6+B7) in .preexp_ag
    cmp     dword [rsp + 8], 16
    ja      .b5_run_legacy
    cmp     dword [cb_4wg_enabled], 0
    jne     .b5_next_g
.b5_run_legacy:
%endif

    ; B5+B6+PushAG MEGA-FUSED: Waves 0..1 pack+push AG || Wave 2 runs Top-8 Router + EP8 Remap!
    ; Eliminates standalone B6 (k_moe_router_muse_remap, -62 dispatches/step & -124 MiB HBM4/step)
    ; and lets B7 (bucket) + B8 (ag_preexp_norm_q4) launch IMMEDIATELY!
    mov     edi, ebx
    mov     esi, CK_SPLIT_RTR_ROUTER_AG
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 144
    call    cb_alloc_ka
    xor     ecx, ecx
.b5_cp:
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .b5_cp
    mov     r8, [rsp + 24]
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx       ; preexp_bf16
    mov     rdx, [rbp + CbGpuWs.rtr_preexp_out]
%ifdef MS_SPX_TP4
    cmp     dword [cb_rtr_sk], 1
    jle     .b5_rp_ok
    mov     rdx, [rbp + CbGpuWs.sk_partials]
.b5_rp_ok:
%endif
    mov     [rax + 0x48], rdx       ; rp_in
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [rax + 0x50], rdx       ; local_ids_out
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x58], rdx       ; local_w_out
    mov     rdx, [r8 + MuseLayer.router_bias]
    mov     [rax + 0x60], rdx       ; router_bias
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_ep + rbx*8]
%else
    mov     rdx, [cb_ep_remap_gpu]
%endif
    test    rdx, rdx
    jz      .b5_nrm
    mov     ecx, r14d
    shl     ecx, 8
    add     rdx, rcx
.b5_nrm:
    mov     [rax + 0x68], rdx       ; ep_remap_layer
    mov     [rax + 0x70], ebx       ; my_rank
    mov     ecx, [rsp + 8]
    mov     [rax + 0x74], ecx       ; M
    mov     edx, [rsp + 36]
    mov     [rax + 0x78], edx       ; ag_slot_off
    mov     dword [rax + 0x7C], MS_OUT_MULT_F32
    mov     dword [rax + 0x80], MS_EXPERTS_PER_GPU
%ifdef MS_SPX_TP4
    xor     edx, edx
    cmp     dword [cb_v21_main_highm_en], 0
    je      .b5_sk_ka_set
    mov     edx, [cb_rtr_sk]
.b5_sk_ka_set:
    mov     [rax + 0x84], edx       ; split_k (fused Split-K reduction when MAIN_HIGHM=1; 0 when OFF)
%else
    mov     dword [rax + 0x84], 0
%endif
    mov     qword [rax + 0x88], 0

    imul    ecx, ecx, 96            ; M * 96 (3 Wave32s/WG)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 96
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

.b5_next_g:
    inc     ebx
    jmp     .ffn_pre_g

.preexp_ag:
    CB_PROF_MARK 2
    ; Decide M_TILE=32 for MXFP4 layers when M >= 128 (saves ~34% HBM4 weight reads!)
    mov     dword [rsp + 48], 0
    cmp     dword [rsp + 8], 128
    jb      .m32_dec_done
    mov     edi, 0
    mov     esi, r14d
    call    st_get_layer
    cmp     dword [rax + MuseLayer.quant_type], MS_QUANT_BF16
    je      .m32_dec_done
    mov     dword [rsp + 48], 1
.m32_dec_done:
%ifdef MS_SPX_TP4
    ; TP4 M<=16 fused Stage B: (B5+B8 split_ag_preexp_norm_q4, bar=1) || (B6+B7 router_bucket_fused, nobar)
    cmp     dword [rsp + 8], 16
    ja      .stage_b_legacy
    cmp     dword [cb_4wg_enabled], 0
    je      .stage_b_legacy
    xor     ebx, ebx
.stage_b_fus_g:
    cmp     ebx, [g_n_gpus]
    jge     .preexp_ag_done

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    ; 1. Fused B5+B8: k_cb_split_ag_preexp_norm_q4_tp4 (bar=1 -> waits for B4)
    mov     edi, ebx
    mov     esi, CK_SPLIT_AG_PREEXP_Q4
%ifdef MS_SPX_TP4
    cmp     dword [cb_ck82_min_en], 0
    je      .sbf_k_ok
    mov     esi, CK_SPLIT_AG_PREEXP_Q4_MIN
.sbf_k_ok:
%endif
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    xor     ecx, ecx
.sbf_ag_cp:
    mov     rdx, [cb_lamp_ag + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .sbf_ag_cp
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.rtr_preexp_out]
    mov     [rax + 0x40], rdx
    cmp     dword [r8 + MuseLayer.quant_type], MS_QUANT_BF16
    je      .sbf_is_bf16
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + 0x48], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + 0x50], rdx
    mov     dword [rax + 0x68], 0
    jmp     .sbf_mode_ok
.sbf_is_bf16:
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x48], rdx
    mov     qword [rax + 0x50], 0
    mov     dword [rax + 0x68], 1
.sbf_mode_ok:
    mov     rdx, [r8 + MuseLayer.pre_expert_norm]
    mov     [rax + 0x58], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x60], ecx
    mov     dword [rax + 0x64], MS_RMS_EPS_F32
    mov     [rax + 0x6C], ebx
    mov     edx, [rsp + 36]
    mov     [rax + 0x70], edx
    mov     dword [rax + 0x74], 0
    mov     qword [rax + 0x78], 0

    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; 2. Fused B6+B7: k_cb_router_bucket_{ring1_m8,fused}_tp4 (nobar -> overlaps with B5+B8)
    ;    v19 EP Ring-1 M<=8 router (grid_x=256, block_x=256, lds=12288) ONLY when:
    ;      cb_v19_ep_ring_act == 1 (implies mode==1, ready==1, TP4, pure decode 1<=M<=8, 4wg, contig EP)
    ;      && 1 <= layer <= 60 && quant_type == MS_QUANT_MXFP4 && ring_layer_mask bit set.
    mov     r8, [rsp + 24]
    mov     esi, CK_ROUTER_BUCKET_FUSED
    mov     dword [rsp + 52], 4096
    cmp     dword [cb_v19_ep_ring_act], 1
    jne     .sbf_rtr_fb
    cmp     r14d, 1
    jl      .sbf_rtr_fb
    cmp     r14d, 60
    jg      .sbf_rtr_fb
    cmp     dword [r8 + MuseLayer.quant_type], MS_QUANT_MXFP4
    jne     .sbf_rtr_fb
    mov     rcx, [cb_v19_ep_ring_layer_mask]
    bt      rcx, r14
    jnc     .sbf_rtr_fb
    mov     esi, CK_V19_ROUTER_BUCKET_RING1_M8
    mov     dword [rsp + 52], 12288
    test    ebx, ebx
    jnz     .sbf_rtr_getk
    inc     qword [cb_v19_stat_ring_router_disps]
    jmp     .sbf_rtr_getk
.sbf_rtr_fb:
    test    ebx, ebx
    jnz     .sbf_rtr_getk
    cmp     dword [cb_v19_ep_ring_mode], 1
    jne     .sbf_rtr_getk
    cmp     r14d, 1
    jl      .sbf_rtr_getk
    cmp     r14d, 60
    jg      .sbf_rtr_getk
    inc     qword [cb_v19_stat_ring_fallbacks]
.sbf_rtr_getk:
    mov     edi, ebx
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.rtr_preexp_out]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.router_bias]
    mov     [rax + 0x18], rdx
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_ep + rbx*8]
%else
    mov     rdx, [cb_ep_remap_gpu]
%endif
    test    rdx, rdx
    jz      .sbf_nrm
    mov     ecx, r14d
    shl     ecx, 8
    add     rdx, rcx
.sbf_nrm:
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x30], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x38], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x40], rdx
    mov     [rax + 0x48], ebx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x4C], ecx
    mov     dword [rax + 0x50], MS_OUT_MULT_F32
    mov     dword [rax + 0x54], MS_EXPERTS_PER_GPU
    mov     ecx, [rsp + 16]
    mov     [rax + 0x58], ecx
    xor     ecx, ecx
    cmp     dword [r8 + MuseLayer.quant_type], MS_QUANT_BF16
    jne     .sbf_pv_one
    cmp     dword [cb_v14_d4_act], 1
    jne     .sbf_pv_ok
.sbf_pv_one:
    mov     ecx, 1
.sbf_pv_ok:
    mov     [rax + 0x5C], ecx
    mov     qword [rax + 0x60], 0
    mov     qword [rax + 0x68], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, 256                ; 1 WG x 256 threads
    mov     r8d, 256
    mov     r9d, [rsp + 52]         ; coupled LDS: 12288 (ring1) or 4096 (baseline)
    call    kfd_mgpu_enqueue_nobar

    inc     ebx
    jmp     .stage_b_fus_g
.stage_b_legacy:
    ; Track v19 fallback on L1..60 when EP Ring-1 was requested (mode==1) but step took legacy Stage B
    cmp     dword [cb_v19_ep_ring_mode], 1
    jne     .sbl_v19_done
    cmp     r14d, 1
    jl      .sbl_v19_done
    cmp     r14d, 60
    jg      .sbl_v19_done
    inc     qword [cb_v19_stat_ring_fallbacks]
.sbl_v19_done:
%endif
    ; B6-B8: push_ag ALREADY fused into B5! Run router (bar=1), then bucket (1 CU, bar=1) || ag_preexp_norm_q4 (95 CUs, nobar)!

    xor     ebx, ebx
.rtr_bkt_ag_g:
    cmp     ebx, [g_n_gpus]
    jge     .preexp_ag_done

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    ; B6 already MEGA-FUSED into B5! Launch B7 (bucket, bar=1) || B8 (ag_preexp_norm_q4, nobar) IMMEDIATELY!
    ; B7. k_cb_moe_bucket_m32 / fast (bar=1, 32 WGs) || B8. ag_preexp_norm_q4 (nobar!)
    mov     edi, ebx
    mov     esi, CK_MOE_BUCKET_FAST
    cmp     dword [rsp + 48], 0
    je      .b7_kid_ok
    mov     esi, CK_MOE_BUCKET_M32
.b7_kid_ok:
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.topk_ids]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x20], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x28], ecx
    mov     ecx, [rsp + 16]
    mov     [rax + 0x2C], ecx
    ; Pack valid_rows (e | (valid<<8)) for MXFP4 M16 layers, and BF16 L0/L61 ONLY when v14 D4 fused (mode 1) is active!
    xor     ecx, ecx
    cmp     dword [rsp + 48], 0
    jne     .b7_pv_ok
    mov     r8, [rsp + 24]
    cmp     dword [r8 + MuseLayer.quant_type], MS_QUANT_BF16
    jne     .b7_pv_one
%ifdef MS_SPX_TP4
    cmp     dword [cb_v14_d4_act], 1
    je      .b7_pv_one
%endif
    jmp     .b7_pv_ok
.b7_pv_one:
    mov     ecx, 1
.b7_pv_ok:
    mov     [rax + 0x30], ecx
    mov     dword [rax + 0x34], 0
    mov     qword [rax + 0x38], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
%ifdef MS_SPX_TP4
    mov     ecx, (64 * 256)
    mov     r8d, 256
    mov     r9d, 2048
%else
    mov     ecx, 256
    cmp     dword [rsp + 48], 0
    je      .b7_grid_ok
    mov     ecx, (32 * 256)
.b7_grid_ok:
    mov     r8d, 256
    mov     r9d, 1024
%endif
    call    kfd_mgpu_enqueue

    ; B8. k_cb_lamp_ag_preexp_norm_q4 (nobar: overlaps with B7!)
    mov     edi, ebx
    mov     esi, CK_LAMP_AG_PREEXP_Q4
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [cb_lamp_ag + rbx*8]
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x08], rdx
    cmp     dword [r8 + MuseLayer.quant_type], MS_QUANT_BF16
    je      .b8_is_bf16
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x30], 0
    jmp     .b8_mode_ok
.b8_is_bf16:
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x10], rdx
    mov     qword [rax + 0x18], 0
    mov     dword [rax + 0x30], 1
.b8_mode_ok:
    mov     rdx, [r8 + MuseLayer.pre_expert_norm]
    mov     [rax + 0x20], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x28], ecx
    mov     dword [rax + 0x2C], MS_RMS_EPS_F32
    mov     [rax + 0x34], ebx
    mov     edx, [rsp + 36]
    mov     [rax + 0x38], edx
    mov     dword [rax + 0x3C], 0

    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue_nobar

    inc     ebx
    jmp     .rtr_bkt_ag_g

.preexp_ag_done:
    CB_PROF_MARK 3

    ; --- Stage C: Gather + Grouped TDM MoE + Fused Post-Expert Norm+Scatter+PushRS ---
    call    cb_next_rs_slot
    mov     [rsp + 36], eax         ; save rs_slot_off for fused norm_scatter_push_rs + moe_ar
    xor     ebx, ebx
.moe_g:
    cmp     ebx, [g_n_gpus]
    jge     .moe_ar

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    cmp     dword [rax + MuseLayer.quant_type], MS_QUANT_BF16
    je      .moe_bf16

    ; MXFP4 Path (L1..60): pre_expert_norm + quant_mxfp4 already fused into B8!
    CB_PROF_SUB_START
%ifdef MS_SPX_TP4
    ; Direct indirect-gather inside k_cb_moe_gu_mxfp4_persist skips k_cb_moe_gather_persist
    ; for M_TILE=16 & M<=256 (eliminates 60 launches + 60 barriers/step)
    cmp     dword [cb_4wg_enabled], 0
    je      .moe_run_gath
    cmp     dword [rsp + 48], 0
    jne     .moe_run_gath
    cmp     dword [rsp + 8], 256
    ja      .moe_run_gath
    CB_PROF_SUB 4
    jmp     .moe_gu_start
.moe_run_gath:
%endif
    ; k_cb_moe_gather_persist (mode=0, tile_shift = 5 if M_TILE=32 else 4)
    mov     edi, ebx
    mov     esi, CK_MOE_GATHER_PERSIST
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.tile_a_q4]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_a_sc]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x28], rdx
    mov     dword [rax + 0x30], 0
    mov     ecx, 4
    cmp     dword [rsp + 48], 0
    je      .gath_sh_ok
    mov     ecx, 5
.gath_sh_ok:
    mov     [rax + 0x34], ecx
    mov     qword [rax + 0x38], 0

%ifdef MS_SPX_TP4
    ; Dynamic grid_wgs avoids 1024-WG barrier drain at small M
    mov     ecx, 64
    cmp     dword [rsp + 8], 16
    jbe     .gath_gw_ok
    mov     ecx, 128
    cmp     dword [rsp + 8], 64
    jbe     .gath_gw_ok
    mov     ecx, 1024
.gath_gw_ok:
    mov     [rax + 0x38], ecx       ; grid_wgs stride
    shl     ecx, 6                  ; grid_wgs * 64
%else
    mov     ecx, (384 * 64)
%endif
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    CB_PROF_SUB 4

.moe_gu_start:
    ; k_cb_moe_gu_mxfp4_{m32_,}persist (M_TILE=32 when M>=128, else M_TILE=16!)
    mov     edi, ebx
    mov     esi, CK_MOE_GU_PERSIST
    cmp     dword [rsp + 48], 0
    jne     .gu_kid_m32
%ifdef MS_SPX_TP4
    call    cb_pick_v14_e1_gu_kid
%endif
    jmp     .gu_kid_ok
.gu_kid_m32:
    mov     esi, CK_MOE_GU_M32_PERSIST
.gu_kid_ok:
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_mid_q4]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_sc]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.tile_a_q4]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.tile_a_sc]
    mov     [rax + 0x18], rdx
    mov     qword [rax + 0x68], 0
%ifdef MS_SPX_TP4
    cmp     dword [cb_4wg_enabled], 0
    je      .gu_a_ok
    cmp     dword [rsp + 48], 0
    jne     .gu_a_ok
    cmp     dword [rsp + 8], 256
    ja      .gu_a_ok
    mov     rdx, [rbp + CbGpuWs.moe_pre_q4]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_sc]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x68], rdx
.gu_a_ok:
%endif
    mov     rdx, [r8 + MuseLayer.exp_gate_w]
    mov     [rax + 0x20], rdx
    mov     rdx, [r8 + MuseLayer.exp_gate_s]
    mov     [rax + 0x28], rdx
    mov     rdx, [r8 + MuseLayer.exp_up_w]
    mov     [rax + 0x30], rdx
    mov     rdx, [r8 + MuseLayer.exp_up_s]
    mov     [rax + 0x38], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x40], rdx
    mov     ecx, 16
    cmp     dword [rsp + 48], 0
    je      .gu_mt_ok
    mov     ecx, 32
.gu_mt_ok:
    mov     [rax + 0x48], ecx
    mov     dword [rax + 0x4C], MS_MOE_INTER
    mov     dword [rax + 0x50], MS_MOE_HIDDEN
    mov     dword [rax + 0x54], (MS_MOE_INTER * (MS_MOE_HIDDEN / 2))
    mov     dword [rax + 0x58], (MS_MOE_INTER * (MS_MOE_HIDDEN / 32))
    mov     dword [rax + 0x5C], 0
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x60], rdx       ; meta_ptr -> meta[0] = active_tiles

%ifdef MS_SPX_TP4
    cmp     dword [rsp + 48], 0
    jne     .gu_tp4_m32
    mov     ecx, (2560 * 32)
    mov     r8d, 32
    mov     r9d, 26624
    cmp     dword [cb_v14_e1_gu_act], 0
    jne     .gu_lds_34k
    cmp     dword [cb_moe_tk512_mode], 1
    jne     .gu_enq
.gu_lds_34k:
    mov     r9d, 34816
    jmp     .gu_enq
.gu_tp4_m32:
    mov     ecx, (1536 * 64)
    mov     r8d, 64
    mov     r9d, 53248
.gu_enq:
%else
    mov     ecx, (576 * 64)
    mov     r8d, 64
    mov     r9d, 53248
%endif
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    call    kfd_mgpu_enqueue
    CB_PROF_SUB 5

    ; k_cb_moe_dn_mxfp4_{m32_,}persist (M_TILE=32 when M>=128, else M_TILE=16!)
    mov     edi, ebx
    mov     esi, CK_MOE_DN_PERSIST
    cmp     dword [rsp + 48], 0
    jne     .dn_kid_m32
%ifdef MS_SPX_TP4
    call    cb_pick_v14_e1_dn_kid
%endif
    jmp     .dn_kid_ok
.dn_kid_m32:
    mov     esi, CK_MOE_DN_M32_PERSIST
.dn_kid_ok:
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_q4]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_sc]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.exp_dn_w]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + MuseLayer.exp_dn_s]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x28], rdx
    mov     ecx, 16
    mov     edx, (16 * (MS_MOE_INTER / 2))
    mov     r9d, (16 * (MS_MOE_INTER / 32))
    cmp     dword [rsp + 48], 0
    je      .dn_mt_ok
    mov     ecx, 32
    mov     edx, (32 * (MS_MOE_INTER / 2))
    mov     r9d, (32 * (MS_MOE_INTER / 32))
.dn_mt_ok:
    mov     [rax + 0x30], ecx
    mov     dword [rax + 0x34], MS_MOE_HIDDEN
    mov     dword [rax + 0x38], MS_MOE_INTER
    mov     [rax + 0x3C], edx
    mov     [rax + 0x40], r9d
    mov     dword [rax + 0x44], (MS_MOE_HIDDEN * (MS_MOE_INTER / 2))
    mov     dword [rax + 0x48], (MS_MOE_HIDDEN * (MS_MOE_INTER / 32))
    mov     dword [rax + 0x4C], 0
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x50], rdx       ; meta_ptr -> meta[0] = active_tiles

%ifdef MS_SPX_TP4
    cmp     dword [rsp + 48], 0
    jne     .dn_tp4_m32
    call    cb_pick_v14_e1_dn_wgs_lds
    jmp     .dn_enq
.dn_tp4_m32:
    mov     ecx, (1024 * 128)
    mov     r8d, 128
    mov     r9d, 73728
.dn_enq:
%else
    mov     ecx, (384 * 128)
    mov     r8d, 128
    mov     r9d, 73728
%endif
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    call    kfd_mgpu_enqueue
%ifdef MS_SPX_TP4
    test    ebx, ebx
    jnz     .dn_v18_stat_done
    cmp     dword [rsp + 48], 0
    jne     .dn_v18_stat_done
    cmp     dword [cb_v14_e1_dn_act], 3
    jne     .dn_v18_stat_done
    cmp     dword [cb_v18_dn_grid_act], 1152
    jne     .dn_v18_stat_done
    inc     qword [cb_v18_stat_dn1152_disps]
.dn_v18_stat_done:
%endif
    CB_PROF_SUB 6
    jmp     .moe_post_exp

.moe_bf16:
    ; BF16 Path (L0, L61): pre_expert_norm -> moe_pre_bf16 already fused into B8!
%ifdef MS_SPX_TP4
    ; v14 D4 mode 1 (d4_fused): skip gather completely (indirect tile_tok_ids + pack_valid=1)!
    cmp     dword [cb_v14_d4_act], 1
    je      .moe_bf16_d4
%endif
    ; k_cb_moe_gather_persist (mode=1, Active-Only 384 WGs + true B128 stores!)
    mov     edi, ebx
    mov     esi, CK_MOE_GATHER_PERSIST
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.tile_a_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x10], rdx
    mov     qword [rax + 0x18], 0
    mov     rdx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x28], rdx
    mov     dword [rax + 0x30], 1
    mov     dword [rax + 0x34], 0
    mov     qword [rax + 0x38], 0

%ifdef MS_SPX_TP4
    mov     ecx, 64
    cmp     dword [rsp + 8], 16
    jbe     .gath_bf16_gw_ok
    mov     ecx, 128
    cmp     dword [rsp + 8], 64
    jbe     .gath_bf16_gw_ok
    mov     ecx, 1024
.gath_bf16_gw_ok:
    mov     [rax + 0x38], ecx       ; grid_wgs stride
    shl     ecx, 6                  ; grid_wgs * 64
%else
    mov     ecx, (384 * 64)
%endif
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

%ifdef MS_SPX_TP4
    ; v14 D4 mode 2 (d4_dropin): keep gather, dispatch D4 GU (tile_tok_ids=0) + D4 DN
    cmp     dword [cb_v14_d4_act], 0
    jne     .moe_bf16_d4
%endif

    ; k_prefill_moe_gu_bf16
    mov     edi, ebx
    mov     esi, CK_MOE_GU_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_mid_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_a_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.exp_gate_w]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.exp_up_w]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x20], rdx
    mov     dword [rax + 0x28], 16
    mov     dword [rax + 0x2C], MS_MOE_INTER
    mov     dword [rax + 0x30], MS_MOE_HIDDEN
    mov     dword [rax + 0x34], (16 * MS_MOE_HIDDEN * 2)
    mov     dword [rax + 0x38], (MS_MOE_INTER * MS_MOE_HIDDEN * 2)
    mov     dword [rax + 0x3C], 0

    mov     ecx, [rsp + 16]
    shl     ecx, 12
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 73728
    call    kfd_mgpu_enqueue

    ; k_prefill_moe_dn_bf16
    mov     edi, ebx
    mov     esi, CK_MOE_DN_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.tile_mid_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.exp_dn_w]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], 16
    mov     dword [rax + 0x24], MS_MOE_HIDDEN
    mov     dword [rax + 0x28], MS_MOE_INTER
    mov     dword [rax + 0x2C], (16 * MS_MOE_INTER * 2)
    mov     dword [rax + 0x30], (MS_MOE_HIDDEN * MS_MOE_INTER * 2)
    mov     dword [rax + 0x34], 0
    mov     qword [rax + 0x38], 0

    mov     ecx, [rsp + 16]
    shl     ecx, 12
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue
%ifdef MS_SPX_TP4
    jmp     .moe_post_exp

.moe_bf16_d4:
    ; v14 D4 BF16 MoE (L0 + L61, pure decode M<=8):
    ;   mode 1 (d4_fused):  A_base = moe_pre_bf16, tile_tok_ids = ws.tile_tok_ids (gather skipped, pack_valid=1)
    ;   mode 2 (d4_dropin): A_base = tile_a_bf16,  tile_tok_ids = 0               (gather kept,    pack_valid=0)
    mov     edi, ebx
    mov     esi, CK_V14_D4_GU_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_mid_bf16]
    mov     [rax + 0x00], rdx       ; out_bf16
    mov     rdx, [rbp + CbGpuWs.tile_a_bf16]
    mov     qword [rax + 0x48], 0   ; tile_tok_ids = NULL (mode 2 contiguous)
    cmp     dword [cb_v14_d4_act], 1
    jne     .d4_gu_a_ok
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     rcx, [rbp + CbGpuWs.tile_tok_ids]
    mov     [rax + 0x48], rcx       ; tile_tok_ids != 0 (mode 1 indirect!)
.d4_gu_a_ok:
    mov     [rax + 0x08], rdx       ; A_base
    mov     rdx, [r8 + MuseLayer.exp_gate_w]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + MuseLayer.exp_up_w]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x20], rdx
    mov     dword [rax + 0x28], 16
    mov     dword [rax + 0x2C], MS_MOE_INTER
    mov     dword [rax + 0x30], MS_MOE_HIDDEN
    mov     dword [rax + 0x34], (16 * MS_MOE_HIDDEN * 2)
    mov     dword [rax + 0x38], (MS_MOE_INTER * MS_MOE_HIDDEN * 2)
    mov     dword [rax + 0x3C], 0   ; w_table_off
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x40], rdx       ; meta_ptr -> meta[0] = active_slots

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, (2304 * 32)        ; PERSIST_WGS=2304, block_x=32 (1 Wave32/WG)
    mov     r8d, 32
    mov     r9d, 34816
    call    kfd_mgpu_enqueue

    mov     edi, ebx
    mov     esi, CK_V14_D4_DN_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x00], rdx       ; C_base
    mov     rdx, [rbp + CbGpuWs.tile_mid_bf16]
    mov     [rax + 0x08], rdx       ; A_base
    mov     rdx, [r8 + MuseLayer.exp_dn_w]
    mov     [rax + 0x10], rdx       ; W_base
    mov     rdx, [rbp + CbGpuWs.tile_local_e]
    mov     [rax + 0x18], rdx       ; local_ids
    mov     dword [rax + 0x20], 16
    mov     dword [rax + 0x24], MS_MOE_HIDDEN
    mov     dword [rax + 0x28], MS_MOE_INTER
    mov     dword [rax + 0x2C], (16 * MS_MOE_INTER * 2)
    mov     dword [rax + 0x30], (MS_MOE_HIDDEN * MS_MOE_INTER * 2)
    mov     dword [rax + 0x34], 0   ; flags_w_off (F32 out, no wtab)
    mov     rdx, [rbp + CbGpuWs.meta]
    mov     [rax + 0x38], rdx       ; meta_ptr -> meta[0] = active_slots

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, (2304 * 32)        ; PERSIST_WGS=2304, block_x=32 (1 Wave32/WG)
    mov     r8d, 32
    mov     r9d, 26112
    call    kfd_mgpu_enqueue
%endif

.moe_post_exp:
%ifdef MS_SPX_TP4
    ; When cb_4wg_enabled!=0 and M<=64 (or M<=256 when PLASM_V21_MAIN_HIGHM=1), defer fused Norm+Scatter+1Hop AR4K to .moe_ar
    mov     eax, 64
    cmp     dword [cb_v21_main_highm_en], 0
    je      .c6_ar_thr_v21
    mov     eax, 256
.c6_ar_thr_v21:
    call    cb_v22_ck80_thr                 ; eax = max(v21 rule, v22 opt-in), clamped for co-residency
.c6_ar_thr_ok:
    cmp     dword [rsp + 8], eax
    ja      .c6_run_in_moe_g
    cmp     dword [cb_4wg_enabled], 0
    jne     .moe_g_next
.c6_run_in_moe_g:
%endif
    ; C6+C7+PushRS FUSED: k_cb_moe_norm_scatter_push_rs_bf16 (1-pass Norm + Scatter + Direct 7-Peer RS Push!)
    mov     edi, ebx
    mov     esi, CK_MOE_NORM_SCAT_PUSH_RS
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    xor     ecx, ecx
.c6_cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .c6_cp
    mov     r8, [rsp + 24]
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x48], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x50], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x58], rdx
    mov     rdx, [r8 + MuseLayer.post_expert_norm]
    mov     [rax + 0x60], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x68], ecx
    mov     dword [rax + 0x6C], MS_POST_NORM_EPS_F32
    mov     [rax + 0x70], ebx
    mov     edx, [rsp + 36]
    mov     [rax + 0x74], edx
    mov     qword [rax + 0x78], 0

    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 256
    call    kfd_mgpu_enqueue
    CB_PROF_SUB 7

.moe_g_next:
    inc     ebx
    jmp     .moe_g

.moe_ar:
    CB_PROF_MARK 4
    ; C8. TP4 M<=64 (or M<=256 when PLASM_V21_MAIN_HIGHM=1) (cb_4wg_enabled!=0): single-dispatch fused Norm+Scatter+1Hop AR4K -> moe_pre_bf16;
    ;     else 2-hop RS+AG!
%ifdef MS_SPX_TP4
    mov     eax, 64
    cmp     dword [cb_v21_main_highm_en], 0
    je      .moe_ar_thr_v21
    mov     eax, 256
.moe_ar_thr_v21:
    mov     ecx, eax                        ; ecx = v21 rule (for the v22 stat)
    call    cb_v22_ck80_thr                 ; must equal the .moe_post_exp rule above (same helper)
.moe_ar_thr_ok:
    cmp     dword [rsp + 8], eax
    ja      .moe_ar_2hop
    cmp     dword [cb_4wg_enabled], 0
    je      .moe_ar_2hop
    cmp     dword [rsp + 8], ecx
    jbe     .moe_ar_no_hi_stat
    inc     qword [cb_v22_stat_ck80_hi]
.moe_ar_no_hi_stat:
    xor     ebx, ebx
.moe_ar_fus_lp:
    cmp     ebx, [g_n_gpus]
    jge     .moe_ar_done
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax
    mov     edi, ebx
    mov     esi, CK_MOE_NORM_SCAT_AR1HOP_4K
%ifdef MS_SPX_TP4
    cmp     dword [cb_ck80_min_en], 0
    je      .moe_ar_k_ok
    mov     esi, CK_MOE_NORM_SCAT_AR1HOP_4K_MIN
    cmp     dword [cb_v16_ck80_combo_en], 0
    je      .moe_ar_k_ok
    cmp     dword [rsp + 8], 64             ; v22: COMBO was only validated at M <= 64
    ja      .moe_ar_k_ok
    mov     esi, CK_V16_CK80_COMBO
    test    ebx, ebx
    jnz     .moe_ar_k_ok
    inc     qword [cb_v16_stat_ck80_disps]
.moe_ar_k_ok:
%endif
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 128
    call    cb_alloc_ka
    xor     ecx, ecx
.moe_fus_cp:
    mov     rdx, [cb_lamp_rs + rcx*8]
    mov     [rax + rcx*8], rdx
    inc     ecx
    cmp     ecx, 8
    jl      .moe_fus_cp
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x40], rdx       ; dst_out directly to ws.moe_pre_bf16
    mov     rdx, [rbp + CbGpuWs.tile_dn_f32]
    mov     [rax + 0x48], rdx
    mov     rdx, [rbp + CbGpuWs.tok_tile_slot]
    mov     [rax + 0x50], rdx
    mov     rdx, [rbp + CbGpuWs.topk_weights]
    mov     [rax + 0x58], rdx
    mov     rdx, [r8 + MuseLayer.post_expert_norm]
    mov     [rax + 0x60], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x68], ecx
    mov     dword [rax + 0x6C], MS_POST_NORM_EPS_F32
    mov     [rax + 0x70], ebx
    mov     edx, [rsp + 36]
    mov     [rax + 0x74], edx
    mov     qword [rax + 0x78], 0

    shl     ecx, 8                  ; M * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 256
    call    kfd_mgpu_enqueue
    inc     ebx
    jmp     .moe_ar_fus_lp
.moe_ar_2hop:
%endif
    mov     edi, [rsp + 8]
    mov     esi, [rsp + 36]
    call    cb_ar_moe_bf16_nopush
.moe_ar_done:
    CB_PROF_MARK 5

    ; --- Stage D: post_expert_proj (BF16) + Fused Split-K PushAG -> Fused AG + post_ffn_norm + res_gate + next inorm ---
%ifndef MS_SPX_TP4
    cmp     dword [rsp + 8], 48
    jb      .d_no_ag_slot
%endif
    call    cb_next_ag_slot
    mov     [rsp + 36], eax         ; ag_slot_off for fused D2 k_cb_reduce_splitk_push_ag_bf16!
.d_no_ag_slot:
    xor     ebx, ebx
.post_exp_g:
    cmp     ebx, [g_n_gpus]
    jge     .post_exp_ag

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    st_get_layer
    mov     [rsp + 24], rax

    ; D2. post_expert_proj: [M, 4096] x [POST_EXP_PER_GPU, 4096]^T + fused B128_SYS push_ag!
%ifdef MS_SPX_TP4
    cmp     dword [rsp + 8], 64
    jbe     .d2_tp4_m16
    cmp     dword [cb_v21_main_highm_en], 0
    je      .d2_tp4_m64
    cmp     dword [rsp + 8], 512
    jae     .d2_tp4_big
.d2_tp4_m64:
    ; M = 65..511 (or >=65 when MAIN_HIGHM=0): Triple-buffered TDM A+B M64_N64_AB (n_tiles=32) + sk=8 (M=65..256) / sk=1 (M>=257)
    mov     r13d, 1
    cmp     dword [rsp + 8], 256
    ja      .d2_tp4_sk_ok
    mov     r13d, 8
.d2_tp4_sk_ok:
    mov     edi, ebx
    mov     esi, CK_GEMM_BF16_M64_AB
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.post_expert_proj]
    mov     [rax + 0x10], rdx
    mov     edx, [rsp + 8]
    mov     [rax + 0x18], edx
    mov     dword [rax + 0x1C], MS_POST_EXP_PER_GPU
    mov     dword [rax + 0x20], MS_MOE_HIDDEN
    mov     [rax + 0x24], r13d
    mov     qword [rax + 0x28], 0

    mov     ecx, [rsp + 8]
    add     ecx, 63
    shr     ecx, 6
    shl     ecx, 5
    imul    ecx, r13d
    shl     ecx, 5                  ; base_wgs * sk * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    mov     r9d, 55296
    call    kfd_mgpu_enqueue
    jmp     .d2_reduce_push_ag

.d2_tp4_big:
    ; Opt-in v21 (PLASM_V21_MAIN_HIGHM=1), M >= 512: 128x128 4-wave BIG_AB (sk=4: 512..767, sk=2: 768..1919, sk=1: >=1920)
    mov     r13d, 4
    cmp     dword [rsp + 8], 768
    jb      .d2_tp4_big_sk_ok
    mov     r13d, 2
    cmp     dword [rsp + 8], 1920
    jb      .d2_tp4_big_sk_ok
    mov     r13d, 1
.d2_tp4_big_sk_ok:
    mov     edi, ebx
    mov     esi, CK_GEMM_BF16_BIG_AB
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.post_expert_proj]
    mov     [rax + 0x10], rdx
    mov     edx, [rsp + 8]
    mov     [rax + 0x18], edx
    mov     dword [rax + 0x1C], MS_POST_EXP_PER_GPU
    mov     dword [rax + 0x20], MS_MOE_HIDDEN
    mov     [rax + 0x24], r13d
    mov     qword [rax + 0x28], 0

    mov     ecx, [rsp + 8]
    add     ecx, 127
    shr     ecx, 7
    shl     ecx, 4                  ; m_tiles * (2048 / 128) = m_tiles * 16
    imul    ecx, r13d
    shl     ecx, 7                  ; base_wgs * sk * 128
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 147456   ; main 16fce6a NSTAGE=4 big_ab
    call    kfd_mgpu_enqueue
    jmp     .d2_reduce_push_ag

.d2_tp4_m16:
    ; v14 A2 mode 2 unified producer: d3_post_push_n64 (32 N64 WGs x 512t, 110592B LDS, direct B128_SYS push + local_out)
    cmp     dword [cb_v14_a2_act], 2
    jne     .d2_tp4_m16_legacy
    mov     edi, ebx
    mov     esi, CK_V14_D3_POST_PUSH_N64
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    xor     edx, edx
.d2_v14_cp:
    mov     rcx, [cb_lamp_ag + rdx*8]
    mov     [rax + rdx*8], rcx
    inc     edx
    cmp     edx, 4
    jl      .d2_v14_cp
    mov     r8, [rsp + 24]
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x20], rdx       ; local_out
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x28], rdx       ; A
    mov     rdx, [r8 + MuseLayer.post_expert_proj]
    mov     [rax + 0x30], rdx       ; B
    mov     ecx, [rsp + 8]
    mov     [rax + 0x38], ecx       ; M (1..8)
    mov     dword [rax + 0x3C], MS_POST_EXP_PER_GPU
    mov     dword [rax + 0x40], MS_MOE_HIDDEN
    mov     dword [rax + 0x44], 8   ; split_k = 8
    mov     [rax + 0x48], ebx       ; my_rank
    mov     edx, [rsp + 36]
    mov     [rax + 0x4C], edx       ; ag_slot_off (exact slot rotated once at :7892!)
    mov     dword [rax + 0x50], 0   ; flags = 0
    mov     dword [rax + 0x54], 0
    mov     qword [rax + 0x58], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     ecx, (32 * 512)         ; 32 N64 WGs x 512t
    mov     r8d, 512
    mov     r9d, 110592
    call    kfd_mgpu_enqueue
    jmp     .d2_done

.d2_tp4_m16_legacy:
    ; M <= 64: M16_N64_AB (n_tiles=32, sk=8 -> 256..1024 WGs, 3.1-4.3us GEMM) -> fused CK_REDUCE_SK_PUSH_AG
    mov     r13d, 8
    mov     edi, ebx
    mov     esi, CK_GEMM_BF16_M16_AB
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.post_expert_proj]
    mov     [rax + 0x10], rdx
    mov     edx, [rsp + 8]
    mov     [rax + 0x18], edx
    mov     dword [rax + 0x1C], MS_POST_EXP_PER_GPU
    mov     dword [rax + 0x20], MS_MOE_HIDDEN
    mov     [rax + 0x24], r13d
    mov     qword [rax + 0x28], 0

    mov     ecx, [rsp + 8]
    add     ecx, 15
    shr     ecx, 4
    shl     ecx, 13                 ; m_tiles * 32 n_tiles * 8 sk * 32 threads = m_tiles << 13
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    mov     r9d, 34560
%ifdef CB_D3
    test    dword [cb_d3_mode], 8
    jz      .d3_skip_POST
    cmp     dword [rsp + 8], 8
    ja      .d3_skip_POST
    cmp     r13d, 8
    jne     .d3_skip_POST
    cmp     dword [cb_d3_post_kg8_en], 0
    je      .d3_use_post_base
    D3_SET_KG CK_D3_POST_KG8, 2048, 8, 8, 6912
    jmp     .d3_skip_POST
.d3_use_post_base:
    D3_SET  CK_D3_POST, 2048, 8, 55296
.d3_skip_POST:
%endif
    call    kfd_mgpu_enqueue
    cmp     dword [cb_4wg_enabled], 0
    jne     .d2_done                ; fused into 4-WG/token post_ffn tail
    jmp     .d2_reduce_push_ag
%else
    cmp     dword [rsp + 8], 48
    jb      .d2_std
    mov     ecx, [rsp + 8]
    add     ecx, 63
    shr     ecx, 6
    shl     ecx, 4                  ; base_wgs = m_tiles * 16
    mov     r13d, 2                 ; M >= 512 -> base_wgs >= 128 -> sk=2 (256+ WGs, 2x less partials!)
    cmp     ecx, 64
    ja      .d2_sk_ok
    mov     r13d, 4
    cmp     ecx, 32
    ja      .d2_sk_ok               ; M=256 -> base_wgs=64 -> sk=4 (256 WGs)
    mov     r13d, 8                 ; M<=128 -> base_wgs<=32 -> sk=8 (128..256 WGs)
.d2_sk_ok:
    mov     edi, ebx
    mov     esi, CK_GEMM_BF16_M64_AB
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     [rax + 0x08], rdx
    mov     rdx, [r8 + MuseLayer.post_expert_proj]
    mov     [rax + 0x10], rdx
    mov     edx, [rsp + 8]
    mov     [rax + 0x18], edx
    mov     dword [rax + 0x1C], MS_POST_EXP_PER_GPU
    mov     dword [rax + 0x20], MS_MOE_HIDDEN
    mov     [rax + 0x24], r13d      ; split_k
    mov     qword [rax + 0x28], 0   ; flags = 0 (F32 partials)

    mov     ecx, [rsp + 8]
    add     ecx, 63
    shr     ecx, 6
    shl     ecx, 4
    imul    ecx, r13d
    shl     ecx, 5                  ; base_wgs * sk * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    mov     r9d, 55296
    call    kfd_mgpu_enqueue
%endif

.d2_reduce_push_ag:
    ; Fused Split-K reduce + local BF16 + B128_SYS AG push!
    mov     edi, ebx
    mov     esi, CK_REDUCE_SK_PUSH_AG
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 112
    call    cb_alloc_ka
    xor     edx, edx
.d2_cp_ag:
    mov     r9, [cb_lamp_ag + rdx*8]
    mov     [rax + rdx*8], r9
    inc     edx
    cmp     edx, 8
    jl      .d2_cp_ag
    mov     rdx, [cb_p2p_a + rbx*8]
    mov     [rax + 0x40], rdx
    mov     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [rax + 0x48], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x50], ecx       ; M
    mov     [rax + 0x54], r13d      ; split_k
    mov     [rax + 0x58], ebx       ; my_rank
    mov     edx, [rsp + 36]
    mov     [rax + 0x5C], edx       ; ag_slot_off
    mov     qword [rax + 0x60], 0
    mov     qword [rax + 0x68], 0

%ifdef MS_SPX_TP4
    shl     ecx, 8                  ; (M << 2) * 64 (4 chunks of 512 BF16 = 2048/GPU)
%else
    shl     ecx, 7                  ; (M << 1) * 64
%endif
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue
    jmp     .d2_done

.d2_std:
    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], MS_MOE_HIDDEN
    mov     dword [rsp + 8], 1      ; out_bf16 = 1 (BF16)
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    mov     rdx, [rbp + CbGpuWs.moe_pre_bf16]
    mov     rcx, [r8 + MuseLayer.post_expert_proj]
    mov     r8d, [rsp + 16 + 8]
    mov     r9d, MS_POST_EXP_PER_GPU
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.d2_done:

    inc     ebx
    jmp     .post_exp_g

.post_exp_ag:
    CB_PROF_MARK 6
    ; D3. Fused 8K BF16 AG + post_ffn_norm + ffn_res_gate + next layer input_layernorm!
    ; Under MS_SPX_TP4 push_ag is ALWAYS fused into D2 k_cb_reduce_splitk_push_ag_bf16!
%ifdef MS_SPX_TP4
    mov     dword [cb_v17_ck79_tap_used], 0
%endif
    mov     edi, [rsp + 8]
    mov     esi, r14d
%ifdef MS_SPX_TP4
    cmp     edi, 64
    ja      .d3_tp4_1wg
    cmp     dword [cb_4wg_enabled], 0
    je      .d3_tp4_1wg
    mov     edx, [rsp + 36]         ; preserve caller [rsp+36] ag_slot_off!
    mov     eax, [cb_v14_a2_act]
    cmp     eax, 1
    je      .d3_v14_nossq
    cmp     eax, 2
    je      .d3_v14_recv
    ; Compute ecx = tap_idx (-1 or 0..4) for v17 Pair #1 without clobbering [rsp+36]!
    mov     ecx, -1
    cmp     dword [rsp + 32], 0
    je      .d3_tap_idx_ok
    cmp     r14d, DF_TAP_0
    je      .d3_ti0
    cmp     r14d, DF_TAP_1
    je      .d3_ti1
    cmp     r14d, DF_TAP_2
    je      .d3_ti2
    cmp     r14d, DF_TAP_3
    je      .d3_ti3
    cmp     r14d, DF_TAP_4
    jne     .d3_tap_idx_ok
    mov     ecx, 4
    jmp     .d3_tap_idx_ok
.d3_ti0:
    xor     ecx, ecx
    jmp     .d3_tap_idx_ok
.d3_ti1:
    mov     ecx, 1
    jmp     .d3_tap_idx_ok
.d3_ti2:
    mov     ecx, 2
    jmp     .d3_tap_idx_ok
.d3_ti3:
    mov     ecx, 3
.d3_tap_idx_ok:
    call    cb_ag_postffn_tail_4wg_tp4
    jmp     .d3_done
.d3_v14_nossq:
    call    cb_ag_postffn_tail_v14_nossq
    jmp     .d3_done
.d3_v14_recv:
    call    cb_ag_postffn_tail_v14_recv
    jmp     .d3_done
.d3_tp4_1wg:
%else
    cmp     edi, 48
    jb      .d3_std
%endif
    mov     edx, [rsp + 36]
    call    cb_ag_postffn_tail_bf16_nopush
    jmp     .d3_done
.d3_std:
    call    cb_ag_postffn_tail_bf16
.d3_done:
    CB_PROF_MARK 7

    ; D4. Optional DFlash2 tap capture (ONLY on 5 tap layers {1, 16, 30, 44, 59}!)
    ; Skip CK15 (k_cb_df_taps_pack) ONLY when Pair #1 actually ran fused tap capture in D3!
%ifdef MS_SPX_TP4
    cmp     dword [cb_v17_ck79_tap_used], 0
    jne     .layer_next
%endif
    mov     dword [rsp + 36], -1
    cmp     dword [rsp + 32], 0
    je      .layer_next
    cmp     r14d, DF_TAP_0
    jne     .t1
    mov     dword [rsp + 36], 0
    jmp     .tap_do
.t1:
    cmp     r14d, DF_TAP_1
    jne     .t2
    mov     dword [rsp + 36], 1
    jmp     .tap_do
.t2:
    cmp     r14d, DF_TAP_2
    jne     .t3
    mov     dword [rsp + 36], 2
    jmp     .tap_do
.t3:
    cmp     r14d, DF_TAP_3
    jne     .t4
    mov     dword [rsp + 36], 3
    jmp     .tap_do
.t4:
    cmp     r14d, DF_TAP_4
    jne     .layer_next
    mov     dword [rsp + 36], 4
.tap_do:
    xor     ebx, ebx
.ffn_end_g:
    cmp     ebx, [g_n_gpus]
    jge     .layer_next

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, CK_DF_TAPS_PACK
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 40
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.taps_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x08], rdx
    mov     qword [rax + 0x10], 0
    mov     ecx, [rsp + 8]
    mov     [rax + 0x18], ecx       ; count = M
    mov     edx, [rsp + 36]
    mov     [rax + 0x1C], edx       ; tap_idx
    mov     dword [rax + 0x20], 0   ; mode = 0
    mov     dword [rax + 0x24], 0

    shl     ecx, 10                 ; M * 16 * 64
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .ffn_end_g

.layer_next:
    CB_PROF_MARK 8
%ifdef CB_PROFILE
    cmp     r14d, 2
    jne     .prof_no_dmp
    call    cb_prof_sub_dump
    call    cb_prof_dump
.prof_no_dmp:
%endif
    ; Kick GPUs periodically every 8 layers to overlap host enqueue with GPU execution
    ; (also after layer 0, so the GPUs start ~1 layer into the host enqueue instead of 8)
    mov     eax, r14d
    and     eax, 7
    cmp     eax, 7
    je      .do_kick
    test    r14d, r14d
    jnz     .no_kick
.do_kick:
    call    kfd_mgpu_kick_all
.no_kick:
    inc     r14d
    jmp     .layer_lp

    ; --- Stage 2: Final Norm + LM Head + Softcap Argmax (optional if out_preds != 0) ---
.final_stage:
%ifdef MS_SPX_TP4
    ; v16b: Enqueue 1-Wave32 HBM4 -> Coherent-GTT 16L status+counter verifier BEFORE .sync_only / LM split!
    call    cb_v16_enqueue_gtt_check
%endif
    PROF_PHASE PROF_PH_CB_LM
%ifdef CB_PROFILE
    cmp     dword [rsp + 8], 6
    jb      .pf_no1
    cmp     dword [cb_prof_fwd_seen], 8
    jae     .pf_no1
    call    kfd_mgpu_sync_all
    call    cb_prof_now_ns
    mov     [cb_prof_lm_t0], rax
.pf_no1:
%endif
    mov     r12, [rsp + 0]
    cmp     qword [r12 + CbFwdArgs.out_preds], 0
    je      .sync_only

    ; Support selective compact LM rows (lm_row_idx != 0 -> n_lm rows via SRC_ROW_MAP)
    cmp     qword [r12 + CbFwdArgs.lm_row_idx], 0
    je      .lm_contig_cnt
    xor     r13d, r13d
    mov     r14d, [r12 + CbFwdArgs.n_lm]
    jmp     .lm_cnt_ok
.lm_contig_cnt:
    mov     r13d, [r12 + CbFwdArgs.lm_start_tok]
    mov     r14d, [rsp + 8]
    sub     r14d, r13d              ; n_lm = M - lm_start_tok
.lm_cnt_ok:
    test    r14d, r14d
    jle     .sync_only

    xor     ebx, ebx
.lm_g:
    cmp     ebx, [g_n_gpus]
    jge     .lm_sync

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    ; final_norm: x_hidden[lm_row_idx[j] or lm_start_tok+j] -> x_bf16[0..n_lm-1]
    mov     edi, ebx
    mov     esi, CK_RMSNORM_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     r8, [rsp + 0]
    cmp     qword [r8 + CbFwdArgs.lm_row_idx], 0
    je      .lm_norm_contig
%ifdef CB_META_VRAM
    mov     rdx, [cb_meta_sm + rbx*8]
%else
    mov     rdx, [rsp + 40]
%endif
    add     rdx, CB_SM_LM_ROWS
    mov     [rax + 0x08], rdx       ; y_f32 slot = src_row_idx ptr (flags & 8)
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x28], (MS_NORM_ZERO_CENTER | 8)
    jmp     .lm_norm_rest
.lm_norm_contig:
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     rcx, r13
    shl     rcx, 15                 ; lm_start_tok * 8192 * 4
    add     rdx, rcx
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x28], MS_NORM_ZERO_CENTER
.lm_norm_rest:
    mov     rdx, [g_final_norm + rbx*8]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], MS_RMS_EPS_F32
    mov     dword [rax + 0x2C], 0

    mov     ecx, r14d
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; Target LM Head: Screened FP8 WMMA (M_TILE=64) + Exact BF16 Top-16 Rescore when FP8 cache ready!
    mov     edi, ebx
    call    df_get_lm_fp8
    test    rax, rax
    jz      .lm_bf16_fb
    mov     r12, rax                ; r12 = lm_head_fp8[g]
    mov     edi, ebx
    call    df_get_lm_sc
    test    rax, rax
    jz      .lm_bf16_fb
    mov     [rsp + 24], rax         ; [rsp+24] = lm_head_sc[g]
    mov     edi, ebx
    call    df_get_fp8_quant_kern
    test    rax, rax
    jz      .lm_bf16_fb
    mov     r15, rax                ; r15 = bf16_to_fp8 quant kern

    ; 1. Dynamic per-row FP8 quant of x_bf16[n_lm, 8192] -> x_norm (FP8) + x_norm+16MiB (scale_A)
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x00], rdx
    add     rdx, 0x01000000
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x10], rdx
    mov     [rax + 0x18], r14d      ; M = n_lm
    mov     dword [rax + 0x1C], MS_HIDDEN
    mov     ecx, r14d
    shl     ecx, 8                  ; n_lm * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; 2. FP8 WMMA M64 N128 TDM (sk=1): [n_lm, 8192] x [vocab_pg, 8192]^T -> ws.logits
    mov     edi, ebx
    mov     esi, CK_GEMM_FP8_M64
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x00], rdx       ; C_out
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x08], rdx       ; A_fp8
    mov     [rax + 0x10], r12       ; B_fp8
    mov     [rax + 0x18], r14d      ; M = n_lm
    mov     ecx, [g_vocab_per_gpu]
    mov     [rax + 0x1C], ecx       ; N = vocab_pg
    mov     dword [rax + 0x20], MS_HIDDEN
    mov     dword [rax + 0x24], 1   ; split_k = 1
    mov     qword [rax + 0x28], 0
    mov     rdx, [rsp + 24]
    mov     [rax + 0x30], rdx       ; scale_B
    mov     qword [rax + 0x38], 0   ; scale_A = NULL (argmax invariant)

    ; grid_x = ((n_lm + 63) >> 6) * ((vocab_pg + 127) >> 7) * 128
    mov     edx, r14d
    add     edx, 63
    shr     edx, 6
    add     ecx, 127
    shr     ecx, 7
    imul    ecx, edx
    shl     ecx, 7
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue

    ; 3. k_cb_lmhead_screen_rescore_argmax: Top-16 FP8 screen + Exact BF16 rescore + Softcap!
    mov     edi, ebx
    mov     esi, CK_LMHEAD_SCREEN_RESCORE
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rcx, rbx
    shl     rcx, 13                 ; g * 2048 * 4
    mov     rdx, [cb_argmax_vals]
    add     rdx, rcx
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_argmax_ids]
    add     rdx, rcx
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x18], rdx
    mov     rdx, [g_lm_head + rbx*8]
    mov     [rax + 0x20], rdx
    mov     ecx, [g_vocab_per_gpu]
    mov     [rax + 0x28], ecx
    imul    ecx, ebx
    mov     [rax + 0x2C], ecx       ; vocab_offset
    mov     [rax + 0x30], r14d      ; B = n_lm
    mov     dword [rax + 0x34], 0
    mov     qword [rax + 0x38], 0

    mov     ecx, r14d
    shl     ecx, 8                  ; n_lm * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 256
    call    kfd_mgpu_enqueue
    jmp     .lm_next_g

.lm_bf16_fb:
    ; Fallback lm_head: [n_lm, 8192] x [vocab_pg, 8192]^T -> logits (M64 TDM)
    sub     rsp, 16
    mov     dword [rsp + 0], MS_HIDDEN
    mov     dword [rsp + 8], 0      ; out_bf16 = 0 (F32)
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.logits]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [g_lm_head + rbx*8]
    mov     r8d, r14d
    mov     r9d, [g_vocab_per_gpu]
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16

    ; k_lmhead_softcap_argmax (B = n_lm)
    mov     edi, ebx
    mov     esi, CK_LMHEAD_ARGMAX
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 40
    call    cb_alloc_ka
    mov     rcx, rbx
    shl     rcx, 13                 ; g * 2048 * 4
    mov     rdx, [cb_argmax_vals]
    add     rdx, rcx
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_argmax_ids]
    add     rdx, rcx
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x10], rdx
    mov     ecx, [g_vocab_per_gpu]
    mov     [rax + 0x18], ecx
    imul    ecx, ebx
    mov     [rax + 0x1C], ecx       ; vocab_offset
    mov     [rax + 0x20], r14d      ; B = n_lm
    mov     dword [rax + 0x24], 0   ; write_capped = 0

    mov     ecx, r14d
    shl     ecx, 5                  ; n_lm * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

.lm_next_g:
    inc     ebx
    jmp     .lm_g

.lm_sync:
    cmp     qword [cb_trace_ptr], 0
    je      .lm_sync_go
    xor     edi, edi                ; offset 0 = fwd_submit_ns
    call    cb_trace_stamp_off
.lm_sync_go:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret
%ifdef MS_SPX_TP4
    mov     ecx, [cb_v14_a1_act]
    or      ecx, [cb_v14_a2_act]
    test    ecx, ecx
    jz      .lm_v14_ok
    mov     rcx, [cb_v14_health]
    test    rcx, rcx
    jz      .lm_v14_ok
    lfence
    cmp     dword [rcx], 0
    jne     .err_v14_timeout
.lm_v14_ok:
    call    cb_v16_check_atom_status
    test    eax, eax
    js      .err_v14_timeout
%endif
    cmp     qword [cb_trace_ptr], 0
    je      .lm_sync_done
    mov     edi, 8                  ; offset 8 = fwd_complete_ns
    call    cb_trace_stamp_off
.lm_sync_done:
%ifdef CB_PROFILE
    cmp     dword [rsp + 8], 6
    jb      .pf_no2
    cmp     dword [cb_prof_fwd_seen], 8
    jae     .pf_no2
    inc     dword [cb_prof_fwd_seen]
    call    cb_prof_now_ns
    mov     r12, rax
    lea     rdi, [m_prof_fwd]
    call    muse_print_str
    mov     edi, [rsp + 8]
    call    muse_print_dec
    lea     rdi, [m_prof_lm]
    call    muse_print_str
    mov     rax, r12
    sub     rax, [cb_prof_lm_t0]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    muse_print_dec
    lea     rdi, [m_prof_tot]
    call    muse_print_str
    mov     rax, r12
    sub     rax, [cb_prof_step_t0]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
.pf_no2:
%endif
    mov     r12, [rsp + 0]
    mov     rdi, [r12 + CbFwdArgs.out_preds]
    mov     esi, r14d
    mov     rdx, [r12 + CbFwdArgs.lm_row_idx]
    call    cb_reduce_argmax_host
    xor     eax, eax
    jmp     .ret

.sync_only:
    cmp     qword [cb_trace_ptr], 0
    je      .sync_only_go
    xor     edi, edi                ; offset 0 = fwd_submit_ns
    call    cb_trace_stamp_off
.sync_only_go:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret
%ifdef MS_SPX_TP4
    mov     ecx, [cb_v14_a1_act]
    or      ecx, [cb_v14_a2_act]
    test    ecx, ecx
    jz      .sync_v14_ok
    mov     rcx, [cb_v14_health]
    test    rcx, rcx
    jz      .sync_v14_ok
    lfence
    cmp     dword [rcx], 0
    jne     .err_v14_timeout
.sync_v14_ok:
    call    cb_v16_check_atom_status
    test    eax, eax
    js      .err_v14_timeout
%endif
    cmp     qword [cb_trace_ptr], 0
    je      .ret
    mov     edi, 8                  ; offset 8 = fwd_complete_ns
    call    cb_trace_stamp_off
    jmp     .ret

%ifdef MS_SPX_TP4
.err_v14_oom:
    mov     eax, -12
    jmp     .ret
.err_v14_timeout:
    mov     eax, -110               ; -ETIMEDOUT: sticky A1/A2 health abort observed!
    jmp     .ret
%endif
.err_inval:
    mov     eax, -22
.ret:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; i32 muse_cb_dflash2_step(rdi = const CbDfArgs *args) -> eax = 0 or < 0
; Phase A (n_ctx > 0): Batched Context KV Commit into per-request K/V rings
; Phase B (c_draft > 0): Batched 5-Layer DFlash2 Draft for c_draft * 8 tokens
; ============================================================================
%macro CB_DF_PHASE_B_BASE 0
    mov     rdx, [rsp + 32]
%ifdef CB_META_VRAM
    cmp     dword [rsp + 20], 1
    jne     %%chk_desc
    mov     rdx, [cb_meta_mem + rbx*8]
    jmp     %%gtt
%%chk_desc:
    cmp     dword [cb_df_desc_vram_act], 1
    jne     %%gtt
    mov     rdx, [cb_desc_vram + rbx*8]
%%gtt:
%elifdef MS_SPX_TP4
    cmp     dword [cb_df_desc_vram_act], 1
    jne     %%gtt
    mov     rdx, [cb_desc_vram + rbx*8]
%%gtt:
%endif
%endmacro
%macro CB_DF_FULL_BASE 0
    mov     rdx, [rsp + 32]
%ifdef CB_META_VRAM
    cmp     dword [cb_df_meta_full_act], 1
    jne     %%chk_desc
    mov     rdx, [cb_meta_mem + rbx*8]
    jmp     %%gtt
%%chk_desc:
    cmp     dword [cb_df_desc_vram_act], 1
    jne     %%gtt
    mov     rdx, [cb_desc_vram + rbx*8]
%%gtt:
%elifdef MS_SPX_TP4
    cmp     dword [cb_df_desc_vram_act], 1
    jne     %%gtt
    mov     rdx, [cb_desc_vram + rbx*8]
%%gtt:
%endif
%endmacro
muse_cb_dflash2_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    ; Stack locals:
    ; [rsp+0] = CbDfArgs*
    ; [rsp+8] = n_ctx
    ; [rsp+12] = c_draft
    ; [rsp+16] = M_df (c_draft * 8)
    ; [rsp+24] = DFlashLayer*
    ; [rsp+32] = sm_base (cb_shared_meta)
    ; [rsp+20] = phase B mirrors ready for THIS call (dword, CB_META_VRAM)
    mov     [rsp + 0], rdi

%ifdef MS_SPX_TP4
    mov     dword [cb_v15_qkv_wide_act], 0
    mov     dword [cb_v15_d1_act], 0
    mov     dword [cb_v15_sg_act], 0
    mov     dword [cb_v16_atom_full_act], 0
    mov     dword [cb_v17_qkv_fuse_act], 0
    mov     dword [cb_v17_ck79_tap_act], 0
    mov     dword [cb_v17_ck79_tap_used], 0
    mov     dword [cb_v18_qkv_v2_act], 0
    mov     dword [cb_v18_dn_grid_act], 0
    mov     dword [cb_v19_ep_ring_act], 0
    mov     dword [cb_df_desc_vram_act], 0
%endif

    call    muse_cb_init
    test    eax, eax
    js      .ret

    mov     r12, [rsp + 0]
    mov     eax, [r12 + CbDfArgs.n_ctx]
    cmp     eax, CB_MAX_M
    ja      .df_err_inval
    mov     [rsp + 8], eax
    mov     ecx, [r12 + CbDfArgs.c_draft]
    cmp     ecx, CB_MAX_REQS
    ja      .df_err_inval
    mov     [rsp + 12], ecx
    shl     ecx, 3
    mov     [rsp + 16], ecx         ; M_df = c_draft * 8
    PROF_PHASE PROF_PH_CB_DRAFT

    mov     r13, [cb_shared_meta]
    mov     [rsp + 32], r13

    ; Nothing to do?
    mov     eax, [rsp + 8]
    or      eax, [rsp + 12]
    jz      .ok_ret

%ifdef CB_META_VRAM
%if CB_SM_DF_CTX_IDX + CB_MAX_M * 4 > CB_SM_DF_CTX_META || CB_SM_DF_CTX_META + CB_MAX_M * 8 > CB_SM_DF_TOK_IDS || CB_SM_DF_TOK_IDS + CB_MAX_REQS * 32 > CB_SM_DF_SLOTS || CB_SM_DF_SLOTS + CB_MAX_REQS * 8 > CB_SM_DF_BASEPOS || CB_SM_DF_BASEPOS + CB_MAX_REQS * 8 > CB_SM_LM_ROWS || CB_SM_LM_ROWS + CB_MAX_REQS * 28 > META_S7_RESV
    %error "draft full metadata overlap"
%endif
    mov     dword [rsp + 20], 0
    mov     dword [cb_df_meta_full_act], 0
    cmp     dword [cb_meta_vram], 1
    jne     .df_mirrors_done
    cmp     dword [cb_meta_nomem], 0
    jne     .df_mirrors_done
    cmp     dword [g_n_gpus], 4
    jne     .df_mirrors_done
    xor     r8d, r8d
.df_meta_check:
    mov     r9, [cb_meta_mem + r8*8]
    test    r9, r9
    jz      .df_mirrors_done
    cmp     r9, [cb_meta_sm + r8*8]
    jne     .df_mirrors_done
    inc     r8d
    cmp     r8d, 4
    jb      .df_meta_check
    cmp     dword [cb_df_meta_vram], 1
    jne     .df_chk_full
    cmp     dword [rsp + 12], 0
    je      .df_chk_full
    mov     dword [rsp + 20], 1
.df_chk_full:
    cmp     dword [cb_df_meta_full], 1
    jne     .df_mirrors_done
    mov     dword [cb_df_meta_full_act], 1
.df_mirrors_done:
%endif

    ; Upload Phase A metadata if n_ctx > 0
    cmp     dword [rsp + 8], 0
    jle     .up_b
    lea     rdi, [r13 + CB_SM_DF_CTX_IDX]
    mov     rsi, [r12 + CbDfArgs.ctx_src_idx]
    mov     ecx, [rsp + 8]
    rep     movsd

    lea     rdi, [r13 + CB_SM_DF_CTX_META]
    mov     rsi, [r12 + CbDfArgs.ctx_tok_meta]
    mov     ecx, [rsp + 8]
    rep     movsq

%ifdef CB_META_VRAM
    cmp     dword [cb_df_meta_full_act], 1
    jne     .up_b
    xor     r8d, r8d
.df_a_vram_lp:
    mov     r9, [cb_meta_mem + r8*8]
    lea     rdi, [r9 + CB_SM_DF_CTX_IDX]
    mov     rsi, [r12 + CbDfArgs.ctx_src_idx]
    mov     ecx, [rsp + 8]
    rep     movsd
    lea     rdi, [r9 + CB_SM_DF_CTX_META]
    mov     rsi, [r12 + CbDfArgs.ctx_tok_meta]
    mov     ecx, [rsp + 8]
    rep     movsq
    inc     r8d
    cmp     r8d, 4
    jb      .df_a_vram_lp
%endif

.up_b:
    ; Upload Phase B metadata if c_draft > 0
    cmp     dword [rsp + 12], 0
    jle     .up_fence

    lea     rdi, [r13 + CB_SM_DF_SLOTS]
    mov     rsi, [r12 + CbDfArgs.req_slots]
    mov     ecx, [rsp + 12]
%ifdef MS_SPX_TP4
    rep     movsq
%else
    rep     movsd
%endif

    lea     rdi, [r13 + CB_SM_DF_BASEPOS]
    mov     rsi, [r12 + CbDfArgs.req_base_pos]
    mov     ecx, [rsp + 12]
%ifdef MS_SPX_TP4
    rep     movsq
%else
    rep     movsd
%endif

    ; Build df_tok_ids[c_draft * 8] + lm_rows[c_draft * 7] (skip row 0 of each 8-tok draft!)
%ifdef CB_META_VRAM
    lea     rdi, [cb_df_tok_ids_buf]
    lea     r8,  [cb_df_lm_rows_buf]
%else
    lea     rdi, [r13 + CB_SM_DF_TOK_IDS]
    lea     r8,  [r13 + CB_SM_LM_ROWS]
%endif
    mov     rsi, [r12 + CbDfArgs.cur_toks]
    xor     ecx, ecx
.mk_ids:
    cmp     ecx, [rsp + 12]
    jge     .mk_ids_done
    mov     eax, [rsi + rcx*4]
    mov     [rdi + 0], eax
    mov     dword [rdi + 4],  DF_MASK_TOKEN_ID
    mov     dword [rdi + 8],  DF_MASK_TOKEN_ID
    mov     dword [rdi + 12], DF_MASK_TOKEN_ID
    mov     dword [rdi + 16], DF_MASK_TOKEN_ID
    mov     dword [rdi + 20], DF_MASK_TOKEN_ID
    mov     dword [rdi + 24], DF_MASK_TOKEN_ID
    mov     dword [rdi + 28], DF_MASK_TOKEN_ID
    lea     edx, [ecx * 8]
    lea     eax, [edx + 1]
    mov     [r8 + 0],  eax
    lea     eax, [edx + 2]
    mov     [r8 + 4],  eax
    lea     eax, [edx + 3]
    mov     [r8 + 8],  eax
    lea     eax, [edx + 4]
    mov     [r8 + 12], eax
    lea     eax, [edx + 5]
    mov     [r8 + 16], eax
    lea     eax, [edx + 6]
    mov     [r8 + 20], eax
    lea     eax, [edx + 7]
    mov     [r8 + 24], eax
    add     rdi, 32
    add     r8,  28
    inc     ecx
    jmp     .mk_ids
.mk_ids_done:
%ifdef CB_META_VRAM
    lea     rdi, [r13 + CB_SM_DF_TOK_IDS]
    lea     rsi, [cb_df_tok_ids_buf]
    mov     ecx, [rsp + 16]
    rep     movsd
    lea     rdi, [r13 + CB_SM_LM_ROWS]
    lea     rsi, [cb_df_lm_rows_buf]
    imul    ecx, [rsp + 12], 7
    rep     movsd
    cmp     dword [rsp + 20], 1
    jne     .df_b_full_chk
    xor     r8d, r8d
.df_meta_copy:
    mov     r9, [cb_meta_mem + r8*8]
    lea     rdi, [r9 + CB_SM_DF_SLOTS]
    mov     rsi, [r12 + CbDfArgs.req_slots]
    mov     ecx, [rsp + 12]
    rep     movsq
    lea     rdi, [r9 + CB_SM_DF_BASEPOS]
    mov     rsi, [r12 + CbDfArgs.req_base_pos]
    mov     ecx, [rsp + 12]
    rep     movsq
    inc     r8d
    cmp     r8d, 4
    jb      .df_meta_copy
.df_b_full_chk:
    cmp     dword [cb_df_meta_full_act], 1
    jne     .up_fence
    xor     r8d, r8d
.df_ids_vram_lp:
    mov     r9, [cb_meta_mem + r8*8]
    lea     rdi, [r9 + CB_SM_DF_TOK_IDS]
    lea     rsi, [cb_df_tok_ids_buf]
    mov     ecx, [rsp + 16]
    rep     movsd
    lea     rdi, [r9 + CB_SM_LM_ROWS]
    lea     rsi, [cb_df_lm_rows_buf]
    imul    ecx, [rsp + 12], 7
    rep     movsd
    inc     r8d
    cmp     r8d, 4
    jb      .df_ids_vram_lp
%endif

.up_fence:
%ifdef MS_SPX_TP4
    ; Mirror active DFlash2 descriptors into per-GPU BAR VRAM ONLY when PLASM_CB_DESC_VRAM=1 and PLASM_META_VRAM=0
    cmp     dword [cb_desc_vram_on], 0
    je      .desc_df_done
%ifdef CB_META_VRAM
    cmp     dword [cb_meta_vram], 0
    jne     .desc_df_done
%endif
    xor     ebx, ebx
.desc_df_chk:
    cmp     ebx, [g_n_gpus]
    jge     .desc_df_run
    cmp     qword [cb_desc_vram + rbx*8], 0
    je      .desc_df_done
    inc     ebx
    jmp     .desc_df_chk
.desc_df_run:
    mov     dword [cb_df_desc_vram_act], 1
    xor     ebx, ebx
.desc_df_g:
    cmp     ebx, [g_n_gpus]
    jge     .desc_df_done
    mov     r14, [cb_desc_vram + rbx*8]
    cmp     dword [rsp + 8], 0
    jle     .desc_df_b
    lea     rdi, [r14 + CB_SM_DF_CTX_IDX]
    lea     rsi, [r13 + CB_SM_DF_CTX_IDX]
    mov     ecx, [rsp + 8]
    rep     movsd
    lea     rdi, [r14 + CB_SM_DF_CTX_META]
    lea     rsi, [r13 + CB_SM_DF_CTX_META]
    mov     ecx, [rsp + 8]
    rep     movsq
.desc_df_b:
    cmp     dword [rsp + 12], 0
    jle     .desc_df_next
    lea     rdi, [r14 + CB_SM_DF_SLOTS]
    lea     rsi, [r13 + CB_SM_DF_SLOTS]
    mov     ecx, [rsp + 12]
    rep     movsq
    lea     rdi, [r14 + CB_SM_DF_BASEPOS]
    lea     rsi, [r13 + CB_SM_DF_BASEPOS]
    mov     ecx, [rsp + 12]
    rep     movsq
    lea     rdi, [r14 + CB_SM_DF_TOK_IDS]
    lea     rsi, [r13 + CB_SM_DF_TOK_IDS]
    mov     ecx, [rsp + 16]
    rep     movsd
    lea     rdi, [r14 + CB_SM_LM_ROWS]
    lea     rsi, [r13 + CB_SM_LM_ROWS]
    imul    ecx, [rsp + 12], 7
    rep     movsd
.desc_df_next:
    inc     ebx
    jmp     .desc_df_g
.desc_df_done:
%endif
    sfence
    call    cb_reset_ka
%ifdef CB_PROFILE
    cmp     dword [rsp + 16], 6
    jb      .pdf_no0
    cmp     dword [cb_prof_df_seen], 8
    jae     .pdf_no0
    call    cb_prof_now_ns
    mov     [cb_prof_step_t0], rax
.pdf_no0:
%endif

    ; ========================================================================
    ; PHASE A: Batched Context KV Commit (n_ctx > 0)
    ; ========================================================================
    cmp     dword [rsp + 8], 0
    jle     .phase_b

    ; A1. Gather TP8 5120-BF16 tap slice + fc GEMM -> cb_p2p_a[g]
    xor     ebx, ebx
.fc_g:
    cmp     ebx, [g_n_gpus]
    jge     .fc_ar

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    ; k_cb_df_taps_pack (mode=2, tap_idx=g) -> ws.df_ctx_taps[n_ctx, 5120]
    mov     edi, ebx
    mov     esi, CK_DF_TAPS_PACK
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 40
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.taps_bf16]
    mov     [rax + 0x08], rdx
    CB_DF_FULL_BASE
    add     rdx, CB_SM_DF_CTX_IDX
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x18], ecx       ; count = n_ctx
    mov     [rax + 0x1C], ebx       ; tp_rank = g
    mov     dword [rax + 0x20], 2   ; mode = 2 (5120-BF16 TP8 slice)
    mov     dword [rax + 0x24], 0

%ifdef MS_SPX_TP4
    imul    ecx, ecx, 1280          ; n_ctx * 20 * 64 (10240-BF16 TP4 slice)
%else
    imul    ecx, ecx, 640           ; n_ctx * 10 * 64
%endif
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys

    ; fc GEMM: [n_ctx, 5120] x [8192, 5120]^T -> BF16 cb_p2p_a[g] (Native FP8 M64 TDM when ready!)
    mov     edi, ebx
    call    df_get_fc_fp8
    test    rax, rax
    jz      .fc_bf16_fb
    mov     r12, rax
    mov     edi, ebx
    call    df_get_fc_sc
    test    rax, rax
    jz      .fc_bf16_fb
    mov     r15, rax
    mov     edi, ebx
    call    df_get_fp8_quant_kern
    test    rax, rax
    jz      .fc_bf16_fb

    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.x_norm]
%ifdef MS_SPX_TP4
    lea     rdx, [rsi + 0x04000000]
%else
    lea     rdx, [rsi + 0x01000000]
%endif
    mov     rcx, [rbp + CbGpuWs.df_ctx_taps]
    mov     r8d, [rsp + 8]
    mov     r9d, (DF_FC_IN / DF_TP_SIZE)
    call    cb_disp_quant_bf16_to_fp8

    sub     rsp, 32
    mov     dword [rsp + 0], (DF_FC_IN / DF_TP_SIZE)
    mov     dword [rsp + 8], 1              ; out_bf16 = 1
    mov     [rsp + 16], r15                 ; scale_B
    mov     rax, [rbp + CbGpuWs.x_norm]
%ifdef MS_SPX_TP4
    add     rax, 0x04000000
%else
    add     rax, 0x01000000
%endif
    mov     [rsp + 24], rax                 ; scale_A
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     rcx, r12
    mov     r8d, [rsp + 32 + 8]
    mov     r9d, DF_HIDDEN
    call    cb_disp_gemm_fp8_opt
    add     rsp, 32
    jmp     .fc_done

.fc_bf16_fb:
    sub     rsp, 16
    mov     dword [rsp + 0], (DF_FC_IN / DF_TP_SIZE) ; 10240 TP4 / 5120 TP8
    mov     dword [rsp + 8], 1              ; out_bf16 = 1 (BF16)
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     rcx, [g_df_fc + rbx*8]
    mov     r8d, [rsp + 16 + 8]
    mov     r9d, DF_HIDDEN
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.fc_done:

    inc     ebx
    jmp     .fc_g

.fc_ar:
    call    kfd_mgpu_kick_all       ; early doorbell: GPUs start A1 while the host enqueues the rest
    ; A2. ZERO-BARRIER Lamport 8K BF16 RS+AG -> ws.x_norm[n_ctx, 8192] (F32)
    mov     edi, [rsp + 8]
    mov     esi, CbGpuWs.x_norm
    call    cb_ar_8k_bf16_to_f32

    ; A3. hidden_norm -> direct FP8 (ws.df_ctx_taps, scale at +CB_DFP8_ACT_SC_OFF/16MiB) when qkv_fp8 ready,
    ;     else BF16 (ws.x_bf16), then 5-layer ctx KV projection (reusing tail of qkv_fp8) + scatter
    xor     ebx, ebx
.ctx_kv_g:
    cmp     ebx, [g_n_gpus]
    jge     .phase_b

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    ; Check if FP8 qkv_proj weights are loaded for this GPU -> FP8 hidden_norm + 5x FP8 kv_proj
    xor     r13d, r13d
    mov     edi, ebx
    xor     esi, esi
    mov     edx, 1
    call    df_get_l_fp8
    test    rax, rax
    jz      .ctx_hn_bf16
    mov     edi, ebx
    xor     esi, esi
    mov     edx, 1
    call    df_get_l_sc
    test    rax, rax
    jz      .ctx_hn_bf16
    mov     r13d, 1

    ; Fused Mode 2: hidden_norm(x_norm) -> direct FP8 (df_ctx_taps, scale at +40 MiB TP4 / +16 MiB TP8)
    mov     edi, ebx
%ifdef MS_SPX_TP4
    call    cb_pick_ck56_kid
%else
    mov     esi, CK_DF_CONV_NORM_FP8
%endif
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
%ifdef MS_SPX_TP4
    add     rdx, CB_DFP8_ACT_SC_OFF
%else
    add     rdx, 0x01000000
%endif
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x10], rdx
    mov     qword [rax + 0x18], 0
    mov     qword [rax + 0x20], 0
    mov     qword [rax + 0x28], 0
    mov     qword [rax + 0x30], 0
    mov     rdx, [g_df_hidden_norm + rbx*8]
    mov     [rax + 0x38], rdx
    mov     dword [rax + 0x40], 2   ; mode = 2 (standard RMSNorm -> FP8)
    mov     ecx, [rsp + 8]
    mov     [rax + 0x44], ecx
    mov     dword [rax + 0x48], DF_RMS_EPS_F32
    mov     dword [rax + 0x4C], 0

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    jmp     .ctx_hn_done

.ctx_hn_bf16:
    mov     edi, ebx
    mov     esi, CK_RMSNORM_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x10], rdx
    mov     rdx, [g_df_hidden_norm + rbx*8]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], DF_HIDDEN
    mov     dword [rax + 0x24], DF_RMS_EPS_F32
    mov     dword [rax + 0x28], 0   ; standard RMSNorm (NOT zero-center!)
    mov     dword [rax + 0x2C], 0

    mov     ecx, [rsp + 8]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
.ctx_hn_done:

%ifdef MS_SPX_TP4
%if DF_N_LAYER != 5 || DF_KV_PER_GPU != 2 || DF_KV_DIM_PER_GPU != 256 || DF_HIDDEN != 8192 || CB_DF_RING_STRIDE != 0x00100000 || DF_SLIDING_WINDOW != 2048
    %error "D1 batched ctx KV requires TP4 5L, N_KV=2, N=512, K=8192, ring_len=2048, ring_stride=1MiB"
%endif
    ; D1 batched 5-layer Draft Context KV (PLASM_V15_D1=1, default OFF):
    ; Strictly gated on TP4 (g_n_gpus == 4), pure decode (cb_v14_pure_dec == 1),
    ; 1 <= n_ctx <= 8, FP8 hidden_norm active (r13d != 0), cb_df_kv_base[g] != 0,
    ; and ALL 5 layers having non-NULL FP8 weights & scales (else clean fallback to baseline).
    cmp     dword [cb_v15_d1_mode], 1
    jne     .ctx_l_serial
    cmp     dword [g_n_gpus], 4
    jne     .ctx_l_serial
    cmp     dword [cb_v14_pure_dec], 1
    jne     .ctx_l_serial
    test    r13d, r13d
    jz      .ctx_l_serial
    mov     eax, [rsp + 8]          ; n_ctx
    dec     eax
    cmp     eax, 7                  ; 1 <= n_ctx <= 8
    ja      .ctx_l_serial
    cmp     qword [cb_df_kv_base + rbx*8], 0
    je      .ctx_l_serial

    xor     r14d, r14d
.d1_chk_l:
    cmp     r14d, DF_N_LAYER
    jge     .d1_go
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    df_get_l_fp8
    test    rax, rax
    jz      .ctx_l_serial
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    df_get_l_sc
    test    rax, rax
    jz      .ctx_l_serial
    inc     r14d
    jmp     .d1_chk_l

.d1_go:
    mov     dword [cb_v15_d1_act], 1

    ; 1. Build 640 B (5 x 128 B) Ck77BatchedTable and enqueue d1_ck77_batched (320x32, LDS=34560)
    mov     edi, ebx
    mov     esi, 640
    call    cb_alloc_ka
    mov     r12, rax
    mov     rdi, r12
    xor     eax, eax
    mov     ecx, 80
    rep     stosq

    xor     r14d, r14d
.d1_ck77_fill:
    cmp     r14d, DF_N_LAYER
    jge     .d1_ck77_enq
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    df_get_l_fp8
    lea     r15, [rax + (DF_Q_DIM_PER_GPU * DF_HIDDEN)]
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    df_get_l_sc
    lea     rcx, [rax + (DF_Q_DIM_PER_GPU * 4)]

    mov     r8, r14
    shl     r8, 7                   ; il * 128
    add     r8, r12

    mov     rdx, r14
    shl     rdx, 14                 ; il * 16384 (C_PITCH = 8 * 512 * 4)
    add     rdx, [rbp + CbGpuWs.df_qkv_out]
    mov     [r8 + 0x00], rdx        ; C_out[il]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [r8 + 0x08], rdx        ; A
    mov     [r8 + 0x10], r15        ; B[il]
    mov     edx, [rsp + 8]
    mov     [r8 + 0x18], edx        ; M = n_ctx (1..8)
    mov     dword [r8 + 0x1C], (2 * DF_KV_DIM_PER_GPU) ; N = 512
    mov     dword [r8 + 0x20], DF_HIDDEN               ; K = 8192
    mov     dword [r8 + 0x24], 8                       ; split_k = 8
    ; +0x28 flags = 0 (F32 out), +0x2C pad = 0
    mov     [r8 + 0x30], rcx        ; scale_B[il]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    add     rdx, CB_DFP8_ACT_SC_OFF
    mov     [r8 + 0x38], rdx        ; scale_A
    mov     rdx, r14
    shl     rdx, 17                 ; il * 131072 (SK_PITCH = 8 * 8 * 512 * 4)
    add     rdx, [rbp + CbGpuWs.sk_partials]
    mov     [r8 + 0x40], rdx        ; sk_partials[il]
    mov     rdx, r14
    shl     rdx, 6                  ; il * 64 (TD_PITCH = 64 B, 8 u32 self-resetting)
    add     rdx, [rbp + CbGpuWs.sk_tile_done]
    mov     [r8 + 0x48], rdx        ; tile_done[il]

    inc     r14d
    jmp     .d1_ck77_fill

.d1_ck77_enq:
    mov     edi, ebx
    mov     esi, CK_V15_D1_CK77_BATCHED
    call    cb_get_kern
    mov     edi, ebx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, (320 * 32)         ; 320 WGs x 32 threads
    mov     r8d, 32
    mov     r9d, 34560              ; LDS = 34560 B
    call    kfd_mgpu_enqueue

    ; 2. Build 640 B (5 x 128 B) DfRopeBatchedTable and enqueue d1_df_rope_ring_batched (160x32, LDS=0)
    mov     edi, ebx
    mov     esi, 640
    call    cb_alloc_ka
    mov     r12, rax
    mov     rdi, r12
    xor     eax, eax
    mov     ecx, 80
    rep     stosq

    xor     r14d, r14d
.d1_rope_fill:
    cmp     r14d, DF_N_LAYER
    jge     .d1_rope_enq
    mov     edi, ebx
    mov     esi, r14d
    call    df_st_get_layer
    mov     r15, rax

    mov     r8, r14
    shl     r8, 7                   ; il * 128
    add     r8, r12

    ; +0x00 out_q = 0
    mov     r9, [cb_df_kv_base + rbx*8]
    imul    r10, r14, CB_DF_LAYER_BYTES
    add     r9, r10
    mov     [r8 + 0x08], r9         ; out_k[il]
    add     r9, CB_DF_HALF_BYTES
    mov     [r8 + 0x10], r9         ; out_v[il]
    mov     rdx, r14
    shl     rdx, 14                 ; il * 16384 (matches C_out[il])
    add     rdx, [rbp + CbGpuWs.df_qkv_out]
    mov     [r8 + 0x18], rdx        ; qkv_in[il]
    ; +0x20 q_norm = 0
    mov     rdx, [r15 + DFlashLayer.k_norm]
    mov     [r8 + 0x28], rdx        ; k_norm[il]
    CB_DF_FULL_BASE
    add     rdx, CB_SM_DF_CTX_META
    mov     [r8 + 0x30], rdx        ; meta_ptr
    mov     ecx, [rsp + 8]
    mov     [r8 + 0x38], ecx        ; M = n_ctx
    ; +0x3C n_q = 0 (mode 0)
    mov     dword [r8 + 0x40], DF_KV_PER_GPU
    mov     dword [r8 + 0x44], CB_DF_RING_STRIDE
    ; +0x48..+0x7F = 0

    inc     r14d
    jmp     .d1_rope_fill

.d1_rope_enq:
    mov     edi, ebx
    mov     esi, CK_V15_D1_ROPE_BATCHED
    call    cb_get_kern
    mov     edi, ebx
    mov     rsi, rax
    mov     rdx, r12
    mov     ecx, (160 * 32)         ; 160 WGs x 32 threads
    mov     r8d, 32
    xor     r9d, r9d                ; LDS = 0
    call    kfd_mgpu_enqueue
    jmp     .ctx_kv_next_g

.ctx_l_serial:
%endif

    ; For each DFlash2 layer il = 0..4: kv_proj + k_cb_df_qkv_rope_ring (mode=0)
    xor     r14d, r14d
.ctx_l:
    cmp     r14d, DF_N_LAYER
    jge     .ctx_kv_next_g

    mov     edi, ebx
    mov     esi, r14d
    call    df_st_get_layer
    mov     [rsp + 24], rax

    test    r13d, r13d
    jz      .ctx_kv_bf16
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    df_get_l_fp8
    test    rax, rax
    jz      .ctx_kv_bf16
    lea     r12, [rax + (DF_Q_DIM_PER_GPU * DF_HIDDEN)] ; kv_fp8 = qkv_fp8 tail
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    df_get_l_sc
    test    rax, rax
    jz      .ctx_kv_bf16
    lea     r15, [rax + (DF_Q_DIM_PER_GPU * 4)]         ; kv_sc = qkv_sc tail

    sub     rsp, 32
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0              ; out_bf16 = 0 (F32)
    mov     [rsp + 16], r15                 ; scale_B
    mov     rax, [rbp + CbGpuWs.df_ctx_taps]
%ifdef MS_SPX_TP4
    add     rax, CB_DFP8_ACT_SC_OFF
%else
    add     rax, 0x01000000
%endif
    mov     [rsp + 24], rax                 ; scale_A
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_qkv_out]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     rcx, r12
    mov     r8d, [rsp + 32 + 8]
    mov     r9d, (2 * DF_KV_DIM_PER_GPU)
    call    cb_disp_gemm_fp8_opt
    add     rsp, 32
    jmp     .ctx_kv_done

.ctx_kv_bf16:
    ; kv_proj: [n_ctx, 8192] x [256, 8192]^T -> ws.df_qkv_out (M64 TDM + Split-K)
    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0              ; out_bf16 = 0 (F32)
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_qkv_out]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [r8 + DFlashLayer.kv_proj]
    mov     r8d, [rsp + 16 + 8]
    mov     r9d, (2 * DF_KV_DIM_PER_GPU) ; 256
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.ctx_kv_done:

    ; k_cb_df_qkv_rope_ring (mode 0: n_q=0, n_kv=1) -> cb_df_kv_base[g][il]
    mov     edi, ebx
    mov     esi, CK_DF_QKV_ROPE_RING
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     qword [rax + 0x00], 0   ; out_q = NULL
    mov     r9, [cb_df_kv_base + rbx*8]
    imul    r10, r14, CB_DF_LAYER_BYTES
    add     r9, r10
    mov     [rax + 0x08], r9        ; K_rings_base
    add     r9, CB_DF_HALF_BYTES
    mov     [rax + 0x10], r9        ; V_rings_base
    mov     rdx, [rbp + CbGpuWs.df_qkv_out]
    mov     [rax + 0x18], rdx
    mov     qword [rax + 0x20], 0   ; q_norm = NULL
    mov     rdx, [r8 + DFlashLayer.k_norm]
    mov     [rax + 0x28], rdx
    CB_DF_FULL_BASE
    add     rdx, CB_SM_DF_CTX_META
    mov     [rax + 0x30], rdx
    mov     ecx, [rsp + 8]
    mov     [rax + 0x38], ecx       ; M = n_ctx
    mov     dword [rax + 0x3C], 0   ; n_q = 0 (mode 0)
    mov     dword [rax + 0x40], DF_KV_PER_GPU
    mov     dword [rax + 0x44], CB_DF_RING_STRIDE
    mov     qword [rax + 0x48], 0

    imul    ecx, ecx, (2 * DF_KV_PER_GPU * 32) ; n_ctx * 2 * n_kv * 32
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     r14d
    jmp     .ctx_l

.ctx_kv_next_g:
    inc     ebx
    jmp     .ctx_kv_g

    ; ========================================================================
    ; PHASE B: Batched 5-Layer DFlash2 Draft (c_draft > 0, M_df = c_draft * 8)
    ; ========================================================================
.phase_b:
%ifdef CB_PROFILE
    cmp     dword [rsp + 16], 6
    jb      .pdf_na1
    cmp     dword [cb_prof_df_seen], 8
    jae     .pdf_na1
    call    kfd_mgpu_sync_all
    call    cb_prof_now_ns
    mov     [cb_prof_df_t1], rax
.pdf_na1:
%endif
    cmp     dword [rsp + 12], 0
    jle     .sync_only

    ; Step B.0: Embed lookup [cur_tok, MASK x7] -> ws.x_hidden[M_df, 8192] (NO embed_norm!)
    xor     ebx, ebx
.df_emb_g:
    cmp     ebx, [g_n_gpus]
    jge     .df_layers
    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    mov     edi, ebx
    mov     esi, CK_EMBED
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     rdx, [g_df_embed_tokens + rbx*8]
    test    rdx, rdx
    jnz     .df_emb_ok
    mov     rdx, [g_embed_tokens_vram + rbx*8]
.df_emb_ok:
    mov     [rax + 0x08], rdx
    CB_DF_FULL_BASE
    add     rdx, CB_SM_DF_TOK_IDS
    mov     [rax + 0x10], rdx
    mov     dword [rax + 0x18], DF_HIDDEN
    mov     ecx, [rsp + 16]
    mov     [rax + 0x1C], ecx

    shl     ecx, 10                 ; M_df * 16 * 64
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue_sys

    inc     ebx
    jmp     .df_emb_g

    ; B1. 5 DFlash2 Layers (ZERO host syncs!)
.df_layers:
    call    kfd_mgpu_kick_all       ; early doorbell (also covers n_ctx == 0, where phase A is skipped)
    xor     r14d, r14d              ; il = 0..4
.df_l_lp:
    cmp     r14d, DF_N_LAYER
    jge     .df_final

    ; --- Attention Sub-Block ---
    xor     ebx, ebx
.df_att_g:
    cmp     ebx, [g_n_gpus]
    jge     .df_att_ar

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    df_st_get_layer
    mov     [rsp + 24], rax

    ; attn_conv_proj (idx 0): [M_df, 8192] x [2048, 8192]^T -> df_conv_dyn (FP8 M64 TDM!)
    ; If FP8 enabled:
    ; - il == 0: fused Mode 2 (input_layernorm -> logits+32MiB + direct FP8 df_ctx_taps!)
    ; - il > 0: ALREADY computed at end of layer il-1 (Mode 1 fused mlp_conv+res+input_layernorm+FP8)!
    mov     edi, ebx
    mov     esi, r14d
    xor     edx, edx
    call    df_get_l_fp8
    test    rax, rax
    jz      .df_ac_bf16
    mov     r12, rax
    mov     edi, ebx
    mov     esi, r14d
    xor     edx, edx
    call    df_get_l_sc
    mov     r15, rax

    test    r14d, r14d
    jnz     .df_ac_fp8_gemm

    ; il == 0: Mode 2 fused input_layernorm -> out_norm_f32 (logits+32MiB) + FP8 (df_ctx_taps)
    mov     edi, ebx
%ifdef MS_SPX_TP4
    call    cb_pick_ck56_kid
%else
    mov     esi, CK_DF_CONV_NORM_FP8
%endif
    call    cb_get_kern
    mov     [rsp + 40], rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    add     rdx, 0x00800000
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     qword [rax + 0x18], 0
    mov     qword [rax + 0x20], 0
    mov     qword [rax + 0x28], 0
    mov     rdx, [rbp + CbGpuWs.logits]
    add     rdx, 0x02000000
    mov     [rax + 0x30], rdx       ; out_norm_f32 = logits + 32 MiB
    mov     rdx, [r8 + DFlashLayer.input_layernorm]
    mov     [rax + 0x38], rdx
    mov     dword [rax + 0x40], 2   ; mode = 2 (rmsnorm -> FP8)
    mov     ecx, [rsp + 16]
    mov     [rax + 0x44], ecx
    mov     dword [rax + 0x48], DF_RMS_EPS_F32
    mov     dword [rax + 0x4C], 0

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, [rsp + 40]
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

.df_ac_fp8_gemm:
    sub     rsp, 32
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     [rsp + 16], r15
    mov     rax, [rbp + CbGpuWs.df_ctx_taps]
    add     rax, 0x00800000
    mov     [rsp + 24], rax
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_conv_dyn]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     rcx, r12
    mov     r8d, [rsp + 32 + 16]
    mov     r9d, DF_CONV_PROJ_OUT
    call    cb_disp_gemm_fp8_opt
    add     rsp, 32
    jmp     .df_ac_done

.df_ac_bf16:
    ; BF16 fallback: input_layernorm -> x_bf16 + x_norm (flags=0)
    mov     edi, ebx
    mov     esi, CK_RMSNORM_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + DFlashLayer.input_layernorm]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], DF_HIDDEN
    mov     dword [rax + 0x24], DF_RMS_EPS_F32
    mov     dword [rax + 0x28], 0
    mov     dword [rax + 0x2C], 0

    mov     ecx, [rsp + 16]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_conv_dyn]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [r8 + DFlashLayer.attn_conv_proj]
    mov     r8d, [rsp + 16 + 16]
    mov     r9d, DF_CONV_PROJ_OUT
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.df_ac_done:

    ; qkv_proj (idx 1): Fused attn_conv(side=0) -> direct FP8 + FP8 M64 TDM!
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    df_get_l_fp8
    test    rax, rax
    jz      .df_qkv_bf16
    mov     r12, rax
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 1
    call    df_get_l_sc
    mov     r15, rax

    ; Fused Mode 0: attn_conv(side=0) on logits+32MiB -> direct FP8 (df_ctx_taps)
    mov     edi, ebx
%ifdef MS_SPX_TP4
    call    cb_pick_ck56_kid
%else
    mov     esi, CK_DF_CONV_NORM_FP8
%endif
    call    cb_get_kern
    mov     [rsp + 40], rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    add     rdx, 0x00800000
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.logits]
    add     rdx, 0x02000000
    mov     [rax + 0x10], rdx       ; x_in = norm output (logits + 32 MiB)
    mov     rdx, [rbp + CbGpuWs.df_conv_dyn]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + DFlashLayer.attn_conv_base]
    mov     [rax + 0x20], rdx
    mov     qword [rax + 0x28], 0
    mov     qword [rax + 0x30], 0
    mov     qword [rax + 0x38], 0
    mov     dword [rax + 0x40], 0   ; mode = 0 (side=0 -> FP8)
    mov     ecx, [rsp + 16]
    mov     [rax + 0x44], ecx
    mov     dword [rax + 0x48], DF_RMS_EPS_F32
    mov     dword [rax + 0x4C], 0

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, [rsp + 40]
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    sub     rsp, 32
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     [rsp + 16], r15
    mov     rax, [rbp + CbGpuWs.df_ctx_taps]
    add     rax, 0x00800000
    mov     [rsp + 24], rax
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_qkv_out]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     rcx, r12
    mov     r8d, [rsp + 32 + 16]
    mov     r9d, (DF_Q_DIM_PER_GPU + 2 * DF_KV_DIM_PER_GPU)
    call    cb_disp_gemm_fp8_opt
    add     rsp, 32
    jmp     .df_qkv_done

.df_qkv_bf16:
    ; BF16 fallback: k_cb_df_dyn_conv (side=0, out_bf16=1): x_norm -> x_bf16
    mov     edi, ebx
    mov     esi, CK_DF_DYN_CONV
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.df_conv_dyn]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + DFlashLayer.attn_conv_base]
    mov     [rax + 0x18], rdx
    mov     qword [rax + 0x20], 0
    mov     dword [rax + 0x28], 2
    mov     ecx, [rsp + 16]
    mov     [rax + 0x2C], ecx

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_qkv_out]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [r8 + DFlashLayer.qkv_proj]
    mov     r8d, [rsp + 16 + 16]
    mov     r9d, (DF_Q_DIM_PER_GPU + 2 * DF_KV_DIM_PER_GPU)
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.df_qkv_done:

    ; k_cb_df_qkv_rope_ring (mode=1: n_q=8, n_kv=1) -> df_q, df_k_blk, df_v_blk
    mov     edi, ebx
    mov     esi, CK_DF_QKV_ROPE_RING
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.df_q]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.df_k_blk]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.df_v_blk]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.df_qkv_out]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + DFlashLayer.q_norm]
    mov     [rax + 0x20], rdx
    mov     rdx, [r8 + DFlashLayer.k_norm]
    mov     [rax + 0x28], rdx
    CB_DF_PHASE_B_BASE
    add     rdx, CB_SM_DF_BASEPOS
    mov     [rax + 0x30], rdx
    mov     ecx, [rsp + 16]
    mov     [rax + 0x38], ecx       ; M = M_df
    mov     dword [rax + 0x3C], DF_Q_PER_GPU
    mov     dword [rax + 0x40], DF_KV_PER_GPU
    mov     dword [rax + 0x44], CB_DF_RING_STRIDE
    mov     qword [rax + 0x48], 0

    imul    ecx, ecx, ((DF_Q_PER_GPU + 2 * DF_KV_PER_GPU) * 32)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; Split-KV WMMA DFlash2 GQA + Fused Merge->FP8!
%ifdef MS_SPX_TP4
    ; Under TP4: WMMA Split-KV n_splits=8 for c<=16, 4 for c=17..64
    mov     r12d, 4
    cmp     dword [rsp + 12], 16
    ja      .df_sp_ok
    mov     r12d, 8
    cmp     dword [rsp + 12], 4
    ja      .df_sp_ok
%ifdef CB_DECODE_KNOBS
    cmp     dword [cb_v21_main_highm_en], 0
    je      .df_sp_knob_chk
    mov     r12d, 16                ; Opt-in v21 (MAIN_HIGHM=1): c_draft<=4 default 16 splits
.df_sp_knob_chk:
%endif
    mov     eax, [cb_df_splits]
    test    eax, eax
    jz      .df_sp_ok
    mov     r12d, eax
%else
    cmp     dword [rsp + 12], 4
    jb      .df_gqa_small
    mov     r12d, 4
    cmp     dword [rsp + 12], 33
    jb      .df_sp_ok
    mov     r12d, 3
%endif
.df_sp_ok:
    mov     edi, ebx
%ifdef MS_SPX_TP4
    call    cb_pick_ck57_kid
%else
    mov     esi, CK_DF_GQA_WMMA_SPLITKV
%endif
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 96
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x00], rdx       ; O_part = ws.logits
    mov     rdx, [rbp + CbGpuWs.df_q]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.df_k_blk]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.df_v_blk]
    mov     [rax + 0x18], rdx
    mov     r9, [cb_df_kv_base + rbx*8]
    imul    r10, r14, CB_DF_LAYER_BYTES
    add     r9, r10
    mov     [rax + 0x20], r9
    add     r9, CB_DF_HALF_BYTES
    mov     [rax + 0x28], r9
    CB_DF_PHASE_B_BASE
    lea     r10, [rdx + CB_SM_DF_SLOTS]
    mov     [rax + 0x30], r10
    lea     r10, [rdx + CB_SM_DF_BASEPOS]
    mov     [rax + 0x38], r10
    mov     ecx, [rsp + 12]
    mov     [rax + 0x40], ecx
    mov     dword [rax + 0x44], DF_Q_PER_GPU
    mov     dword [rax + 0x48], CB_DF_RING_STRIDE
    mov     [rax + 0x4C], r12d      ; n_splits
    mov     rdx, [rbp + CbGpuWs.logits]
%ifdef MS_SPX_TP4
    add     rdx, 0x01400000
    mov     [rax + 0x50], rdx       ; ml_part = ws.logits + 20 MiB (above 16 MiB O_part!)
%else
    add     rdx, 0x01000000
    mov     [rax + 0x50], rdx       ; ml_part = ws.logits + 16 MiB
%endif
    mov     qword [rax + 0x58], 0

    imul    ecx, r12d
    imul    ecx, ecx, (DF_KV_PER_GPU * 256) ; c_draft * n_kv * n_splits * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 12800
    call    kfd_mgpu_enqueue

    ; Check if o_proj (idx 2) is FP8 -> Merge directly to FP8 (df_ctx_taps) or BF16!
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 2
    call    df_get_l_fp8
    mov     [rsp + 40], rax         ; save o_proj_fp8

    mov     edi, ebx
    mov     esi, CK_DF_GQA_MERGE_FP8
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    cmp     qword [rsp + 40], 0
    je      .df_mrg_bf16
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    add     rdx, 0x00800000
    mov     [rax + 0x08], rdx
    jmp     .df_mrg_out_ok
.df_mrg_bf16:
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx
    mov     qword [rax + 0x08], 0
.df_mrg_out_ok:
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x10], rdx
%ifdef MS_SPX_TP4
    add     rdx, 0x01400000
%else
    add     rdx, 0x01000000
%endif
    mov     [rax + 0x18], rdx
    mov     ecx, [rsp + 16]
    mov     [rax + 0x20], ecx
    mov     [rax + 0x24], r12d
    mov     qword [rax + 0x28], 0

%ifdef MS_SPX_TP4
    shl     ecx, 9                  ; M_df * 512 (16 waves = 16 Q heads in TP4)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 512
    mov     r9d, 64
%else
    shl     ecx, 8                  ; M_df * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
%endif
    call    kfd_mgpu_enqueue

    ; o_proj (idx 2): FP8 already quantized by merge!
    mov     r12, [rsp + 40]
    test    r12, r12
    jz      .df_o_bf16
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 2
    call    df_get_l_sc
    mov     r15, rax
    jmp     .df_o_fp8_gemm

.df_gqa_small:
    mov     edi, ebx
    mov     esi, CK_DF_GQA_128
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.df_q]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.df_k_blk]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.df_v_blk]
    mov     [rax + 0x18], rdx
    mov     r9, [cb_df_kv_base + rbx*8]
    imul    r10, r14, CB_DF_LAYER_BYTES
    add     r9, r10
    mov     [rax + 0x20], r9
    add     r9, CB_DF_HALF_BYTES
    mov     [rax + 0x28], r9
    CB_DF_PHASE_B_BASE
    lea     r10, [rdx + CB_SM_DF_SLOTS]
    mov     [rax + 0x30], r10
    lea     r10, [rdx + CB_SM_DF_BASEPOS]
    mov     [rax + 0x38], r10
    mov     ecx, [rsp + 12]
    mov     [rax + 0x40], ecx
    mov     dword [rax + 0x44], DF_Q_PER_GPU
    mov     dword [rax + 0x48], CB_DF_RING_STRIDE
    mov     dword [rax + 0x4C], 0

%ifdef MS_SPX_TP4
    shl     ecx, 12                 ; c_draft * 8 * 16 * 32
%else
    shl     ecx, 11
%endif
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; o_proj (idx 2): small c path quantizes attn_out_bf16 -> FP8
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 2
    call    df_get_l_fp8
    test    rax, rax
    jz      .df_o_bf16
    mov     r12, rax
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 2
    call    df_get_l_sc
    mov     r15, rax

    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_ctx_taps]
    lea     rdx, [rsi + 0x00800000]
    mov     rcx, [rbp + CbGpuWs.attn_out_bf16]
    mov     r8d, [rsp + 16]
    mov     r9d, DF_Q_DIM_PER_GPU
    call    cb_disp_quant_bf16_to_fp8

.df_o_fp8_gemm:
    sub     rsp, 32
    mov     dword [rsp + 0], DF_Q_DIM_PER_GPU
    mov     dword [rsp + 8], 1
    mov     [rsp + 16], r15
    mov     rax, [rbp + CbGpuWs.df_ctx_taps]
    add     rax, 0x00800000
    mov     [rsp + 24], rax
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     rcx, r12
    mov     r8d, [rsp + 32 + 16]
    mov     r9d, DF_HIDDEN
    call    cb_disp_gemm_fp8_opt
    add     rsp, 32
    jmp     .df_o_done

.df_o_bf16:
    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], DF_Q_DIM_PER_GPU
    mov     dword [rsp + 8], 1              ; out_bf16 = 1 (BF16)
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    mov     rdx, [rbp + CbGpuWs.attn_out_bf16]
    mov     rcx, [r8 + DFlashLayer.o_proj]
    mov     r8d, [rsp + 16 + 16]
    mov     r9d, DF_HIDDEN
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.df_o_done:

    inc     ebx
    jmp     .df_att_g

.df_att_ar:
    mov     edi, [rsp + 16]
    mov     esi, CbGpuWs.x_norm
    call    cb_ar_8k_bf16_to_f32

    ; --- MLP Sub-Block ---
    xor     ebx, ebx
.df_mlp_g:
    cmp     ebx, [g_n_gpus]
    jge     .df_mlp_ar

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    df_st_get_layer
    mov     [rsp + 24], rax

    ; Fused Mode 1: attn_conv(side=1) + res(x_hidden) + post_attn_layernorm -> logits+32MiB + FP8!
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 3
    call    df_get_l_fp8
    test    rax, rax
    jz      .df_mc_bf16
    mov     r12, rax
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 3
    call    df_get_l_sc
    mov     r15, rax

    mov     edi, ebx
%ifdef MS_SPX_TP4
    call    cb_pick_ck56_kid
%else
    mov     esi, CK_DF_CONV_NORM_FP8
%endif
    call    cb_get_kern
    mov     [rsp + 40], rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    add     rdx, 0x00800000
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x10], rdx       ; x_in = AR output (x_norm)
    mov     rdx, [rbp + CbGpuWs.df_conv_dyn]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + DFlashLayer.attn_conv_base]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x28], rdx       ; residual in/out = x_hidden
    mov     rdx, [rbp + CbGpuWs.logits]
    add     rdx, 0x02000000
    mov     [rax + 0x30], rdx       ; out_norm_f32 = logits + 32 MiB (race-free!)
    mov     rdx, [r8 + DFlashLayer.post_attn_layernorm]
    mov     [rax + 0x38], rdx
    mov     dword [rax + 0x40], 1   ; mode = 1 (side=1 + res + rmsnorm -> FP8)
    mov     ecx, [rsp + 16]
    mov     [rax + 0x44], ecx
    mov     dword [rax + 0x48], DF_RMS_EPS_F32
    mov     dword [rax + 0x4C], 0

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, [rsp + 40]
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    sub     rsp, 32
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     [rsp + 16], r15
    mov     rax, [rbp + CbGpuWs.df_ctx_taps]
    add     rax, 0x00800000
    mov     [rsp + 24], rax
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_conv_dyn]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     rcx, r12
    mov     r8d, [rsp + 32 + 16]
    mov     r9d, DF_CONV_PROJ_OUT
    call    cb_disp_gemm_fp8_opt
    add     rsp, 32
    jmp     .df_mc_done

.df_mc_bf16:
    ; BF16 fallback: attn_conv side=1 + residual -> x_hidden + post_attn_layernorm -> x_bf16/x_norm
    mov     edi, ebx
    mov     esi, CK_DF_DYN_CONV
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.df_conv_dyn]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + DFlashLayer.attn_conv_base]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x20], rdx
    mov     dword [rax + 0x28], 1
    mov     ecx, [rsp + 16]
    mov     [rax + 0x2C], ecx

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    mov     edi, ebx
    mov     esi, CK_RMSNORM_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + DFlashLayer.post_attn_layernorm]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], DF_HIDDEN
    mov     dword [rax + 0x24], DF_RMS_EPS_F32
    mov     dword [rax + 0x28], 0
    mov     dword [rax + 0x2C], 0

    mov     ecx, [rsp + 16]
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_conv_dyn]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [r8 + DFlashLayer.mlp_conv_proj]
    mov     r8d, [rsp + 16 + 16]
    mov     r9d, DF_CONV_PROJ_OUT
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.df_mc_done:

    ; Fused Mode 0: mlp_conv(side=0) -> direct FP8 + gate_up_proj + SwiGLU_FP8 + down_proj!
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 4
    call    df_get_l_fp8
    test    rax, rax
    jz      .df_mlp_bf16_conv
    mov     r12, rax
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 5
    call    df_get_l_fp8
    test    rax, rax
    jz      .df_mlp_bf16_conv
    mov     [rsp + 40], rax         ; save down_fp8
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 4
    call    df_get_l_sc
    mov     r15, rax

    ; 1. Fused Mode 0: mlp_conv(side=0) on logits+32MiB -> direct FP8 (df_ctx_taps)
    mov     edi, ebx
%ifdef MS_SPX_TP4
    call    cb_pick_ck56_kid
%else
    mov     esi, CK_DF_CONV_NORM_FP8
%endif
    call    cb_get_kern
    push    rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 8 + 24]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    add     rdx, 0x00800000
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.logits]
    add     rdx, 0x02000000
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.df_conv_dyn]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + DFlashLayer.mlp_conv_base]
    mov     [rax + 0x20], rdx
    mov     qword [rax + 0x28], 0
    mov     qword [rax + 0x30], 0
    mov     qword [rax + 0x38], 0
    mov     dword [rax + 0x40], 0   ; mode = 0 (side=0 -> FP8)
    mov     ecx, [rsp + 8 + 16]
    mov     [rax + 0x44], ecx
    mov     dword [rax + 0x48], DF_RMS_EPS_F32
    mov     dword [rax + 0x4C], 0

    shl     ecx, 8
    mov     edi, ebx
    pop     rsi
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; 2. Fused gate_up_proj: [M_df, 8192] x [7168, 8192]^T -> ws.logits (14 MiB!)
    sub     rsp, 32
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     [rsp + 16], r15
    mov     rax, [rbp + CbGpuWs.df_ctx_taps]
    add     rax, 0x00800000
    mov     [rsp + 24], rax
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.logits]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     rcx, r12
    mov     r8d, [rsp + 32 + 16]
    mov     r9d, (2 * DF_INTER_PER_GPU)
    call    cb_disp_gemm_fp8_opt
    add     rsp, 32

    ; 3. Fused SwiGLU + FP8 Quant: ws.logits[M_df, 7168] -> df_ctx_taps[M_df, 3584] + +8MiB (scale_A)
    mov     edi, ebx
    mov     esi, CK_DF_SWIGLU_FP8
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 40
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    add     rdx, 0x00800000
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 16]
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], DF_INTER_PER_GPU
    mov     qword [rax + 0x20], 0

%ifdef MS_SPX_TP4
    shl     ecx, 9                  ; M_df * 512 (16 waves = 7168 inter dims in TP4)
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 512
    mov     r9d, 64
%else
    shl     ecx, 8                  ; M_df * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
%endif
    call    kfd_mgpu_enqueue

    ; 4. FP8 down_proj (idx 5): [M_df, 3584] x [8192, 3584]^T -> BF16 cb_p2p_a[g]
    mov     edi, ebx
    mov     esi, r14d
    mov     edx, 5
    call    df_get_l_sc
    mov     r15, rax

    sub     rsp, 32
    mov     dword [rsp + 0], DF_INTER_PER_GPU
    mov     dword [rsp + 8], 1              ; out_bf16 = 1
    mov     [rsp + 16], r15
    mov     rax, [rbp + CbGpuWs.df_ctx_taps]
    add     rax, 0x00800000
    mov     [rsp + 24], rax
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     rcx, [rsp + 32 + 40]            ; down_fp8
    mov     r8d, [rsp + 32 + 16]
    mov     r9d, DF_HIDDEN
    call    cb_disp_gemm_fp8_opt
    add     rsp, 32
    jmp     .df_mlp_done

.df_mlp_bf16_conv:
    mov     edi, ebx
    mov     esi, CK_DF_DYN_CONV
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.df_conv_dyn]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + DFlashLayer.mlp_conv_base]
    mov     [rax + 0x18], rdx
    mov     qword [rax + 0x20], 0
    mov     dword [rax + 0x28], 2
    mov     ecx, [rsp + 16]
    mov     [rax + 0x2C], ecx

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

.df_mlp_bf16:
    ; gate_proj & up_proj: [M_df, 8192] x [3584, 8192]^T (M64 TDM)
    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_gate]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [r8 + DFlashLayer.gate_proj]
    mov     r8d, [rsp + 16 + 16]
    mov     r9d, DF_INTER_PER_GPU
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16

    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.df_up]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     rcx, [r8 + DFlashLayer.up_proj]
    mov     r8d, [rsp + 16 + 16]
    mov     r9d, DF_INTER_PER_GPU
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16

    ; k_swiglu_muse (N = M_df * 3584) -> df_gate
    mov     edi, ebx
    mov     esi, CK_SWIGLU
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.df_gate]
    mov     [rax + 0x00], rdx
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.df_up]
    mov     [rax + 0x10], rdx
    mov     ecx, [rsp + 16]
    imul    ecx, ecx, DF_INTER_PER_GPU
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], 0

    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; k_f32_to_bf16 (N = M_df * 3584) -> df_swiglu_bf16
    mov     edi, ebx
    mov     esi, CK_F32_TO_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.df_swiglu_bf16]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.df_gate]
    mov     [rax + 0x08], rdx
    mov     ecx, [rsp + 16]
    imul    ecx, ecx, DF_INTER_PER_GPU
    mov     [rax + 0x10], ecx
    mov     dword [rax + 0x14], 0
    mov     qword [rax + 0x18], 0

    shr     ecx, 1
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 64
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    ; down_proj: [M_df, 3584] x [8192, 3584]^T -> BF16 cb_p2p_a[g] (M64 TDM + direct BF16!)
    mov     r8, [rsp + 24]
    sub     rsp, 16
    mov     dword [rsp + 0], DF_INTER_PER_GPU
    mov     dword [rsp + 8], 1              ; out_bf16 = 1 (BF16)
    mov     edi, ebx
    mov     rsi, [cb_p2p_a + rbx*8]
    mov     rdx, [rbp + CbGpuWs.df_swiglu_bf16]
    mov     rcx, [r8 + DFlashLayer.down_proj]
    mov     r8d, [rsp + 16 + 16]
    mov     r9d, DF_HIDDEN
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
.df_mlp_done:

    inc     ebx
    jmp     .df_mlp_g

.df_mlp_ar:
    mov     edi, [rsp + 16]
    mov     esi, CbGpuWs.x_norm
    call    cb_ar_8k_bf16_to_f32

    ; mlp_conv side=1 + residual -> x_hidden (+ next layer input_layernorm -> FP8 if il < 4 & FP8!)
    xor     ebx, ebx
.df_res_g:
    cmp     ebx, [g_n_gpus]
    jge     .df_l_next

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax
    mov     edi, ebx
    mov     esi, r14d
    call    df_st_get_layer
    mov     [rsp + 24], rax

    lea     eax, [r14d + 1]
    cmp     eax, DF_N_LAYER
    jge     .df_res_only
    mov     edi, ebx
    mov     esi, eax
    xor     edx, edx
    call    df_get_l_fp8
    test    rax, rax
    jz      .df_res_only

    ; Fused Mode 1: mlp_conv(side=1) + res(x_hidden) + next layer input_layernorm -> logits+32MiB + FP8!
    mov     edi, ebx
    lea     esi, [r14d + 1]
    call    df_st_get_layer
    mov     r12, [rax + DFlashLayer.input_layernorm]

    mov     edi, ebx
%ifdef MS_SPX_TP4
    call    cb_pick_ck56_kid
%else
    mov     esi, CK_DF_CONV_NORM_FP8
%endif
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 80
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.df_ctx_taps]
    mov     [rax + 0x00], rdx
    add     rdx, 0x00800000
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x10], rdx
    mov     rdx, [rbp + CbGpuWs.df_conv_dyn]
    mov     [rax + 0x18], rdx
    mov     rdx, [r8 + DFlashLayer.mlp_conv_base]
    mov     [rax + 0x20], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x28], rdx
    mov     rdx, [rbp + CbGpuWs.logits]
    add     rdx, 0x02000000
    mov     [rax + 0x30], rdx
    mov     [rax + 0x38], r12
    mov     dword [rax + 0x40], 1
    mov     ecx, [rsp + 16]
    mov     [rax + 0x44], ecx
    mov     dword [rax + 0x48], DF_RMS_EPS_F32
    mov     dword [rax + 0x4C], 0

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue
    jmp     .df_res_next

.df_res_only:
    mov     edi, ebx
    mov     esi, CK_DF_DYN_CONV
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     r8, [rsp + 24]
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.df_conv_dyn]
    mov     [rax + 0x10], rdx
    mov     rdx, [r8 + DFlashLayer.mlp_conv_base]
    mov     [rax + 0x18], rdx
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x20], rdx
    mov     dword [rax + 0x28], 1   ; side=1, out_bf16=0
    mov     ecx, [rsp + 16]
    mov     [rax + 0x2C], ecx

    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

.df_res_next:
    inc     ebx
    jmp     .df_res_g

.df_l_next:
    inc     r14d
    jmp     .df_l_lp

    ; B2. Final Norm + Shared LM Head + Softcap Argmax
.df_final:
%ifdef CB_PROFILE
    cmp     dword [rsp + 16], 6
    jb      .pdf_na2
    cmp     dword [cb_prof_df_seen], 8
    jae     .pdf_na2
    call    kfd_mgpu_sync_all
    call    cb_prof_now_ns
    mov     [cb_prof_df_t2], rax
.pdf_na2:
%endif
    xor     ebx, ebx
.df_lm_g:
    cmp     ebx, [g_n_gpus]
    jge     .df_sync

    mov     edi, ebx
    call    cb_get_ws
    mov     rbp, rax

    ; final_norm (flags=8 SRC_ROW_MAP -> compact c_draft * 7 rows, skipping unused row 0!) -> x_bf16
    mov     edi, ebx
    mov     esi, CK_RMSNORM_BF16
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 48
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x00], rdx
    CB_DF_FULL_BASE
    add     rdx, CB_SM_LM_ROWS
    mov     [rax + 0x08], rdx       ; src_row_idx ptr (flags & 8)
    mov     rdx, [rbp + CbGpuWs.x_hidden]
    mov     [rax + 0x10], rdx
    mov     rdx, [g_df_final_norm + rbx*8]
    mov     [rax + 0x18], rdx
    mov     dword [rax + 0x20], DF_HIDDEN
    mov     dword [rax + 0x24], DF_RMS_EPS_F32
    mov     dword [rax + 0x28], 8   ; SRC_ROW_MAP (standard RMSNorm, no y_f32)
    mov     dword [rax + 0x2C], 0

    imul    ecx, [rsp + 12], 7      ; n_df_lm = c_draft * 7
    shl     ecx, 8
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; DFlash2 lm_head: Native FP8 WMMA M64 (2x faster!) when FP8 cache ready, else M64 BF16!
    mov     edi, ebx
    call    df_get_lm_fp8
    test    rax, rax
    jz      .df_lm_bf16_fb
    mov     r12, rax
    mov     edi, ebx
    call    df_get_lm_sc
    test    rax, rax
    jz      .df_lm_bf16_fb
    mov     [rsp + 24], rax
    mov     edi, ebx
    call    df_get_fp8_quant_kern
    test    rax, rax
    jz      .df_lm_bf16_fb
    mov     r15, rax

    ; 1. Dynamic per-row FP8 quant of x_bf16[n_df_lm, 8192] -> x_norm (FP8) + x_norm+16MiB (scale_A)
    mov     edi, ebx
    mov     esi, 32
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x00], rdx
    add     rdx, 0x01000000
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    mov     [rax + 0x10], rdx
    imul    ecx, [rsp + 12], 7      ; M = c_draft * 7
    mov     [rax + 0x18], ecx
    mov     dword [rax + 0x1C], DF_HIDDEN
    shl     ecx, 8                  ; n_df_lm * 256
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 256
    mov     r9d, 32
    call    kfd_mgpu_enqueue

    ; 2. Fused FP8 WMMA M64 N128 TDM Top-1 (sk=1): [n_df_lm, 8192] x [vocab_pg, 8192]^T -> (score,key) pairs
    mov     edi, ebx
    mov     esi, CK_DF_TOP1_FP8
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 64
    call    cb_alloc_ka
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x00], rdx
    mov     rdx, [rbp + CbGpuWs.x_norm]
    mov     [rax + 0x08], rdx
    mov     [rax + 0x10], r12
    imul    edx, [rsp + 12], 7      ; M = c_draft * 7
    mov     [rax + 0x18], edx
    mov     ecx, [g_vocab_per_gpu]
    mov     [rax + 0x1C], ecx       ; N = vocab_pg
    mov     dword [rax + 0x20], DF_HIDDEN
    mov     dword [rax + 0x24], 1
    mov     qword [rax + 0x28], 0
    mov     r8, [rsp + 24]
    mov     [rax + 0x30], r8        ; scale_B
    mov     qword [rax + 0x38], 0   ; scale_A = NULL

    add     edx, 63
    shr     edx, 6
    add     ecx, 127
    shr     ecx, 7
    imul    ecx, edx
    shl     ecx, 7
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 128
    mov     r9d, 55296
    call    kfd_mgpu_enqueue
    mov     esi, CK_DF_TOP1_REDUCE
    jmp     .df_lm_argmax

.df_lm_bf16_fb:
    ; Fallback lm_head: [n_df_lm, 8192] x [vocab_pg, 8192]^T -> logits (M64 TDM)
    mov     rcx, [g_df_lm_head + rbx*8]
    test    rcx, rcx
    jnz     .df_lm_w_ok
    mov     rcx, [g_lm_head + rbx*8]
.df_lm_w_ok:
    sub     rsp, 16
    mov     dword [rsp + 0], DF_HIDDEN
    mov     dword [rsp + 8], 0
    mov     edi, ebx
    mov     rsi, [rbp + CbGpuWs.logits]
    mov     rdx, [rbp + CbGpuWs.x_bf16]
    imul    r8d, [rsp + 16 + 12], 7
    mov     r9d, [g_vocab_per_gpu]
    call    cb_disp_gemm_bf16_opt
    add     rsp, 16
    mov     esi, CK_LMHEAD_ARGMAX

.df_lm_argmax:
    ; Both reducers share the same kernarg ABI and launch geometry.
    mov     edi, ebx
    call    cb_get_kern
    mov     r15, rax

    mov     edi, ebx
    mov     esi, 40
    call    cb_alloc_ka
    mov     rcx, rbx
    shl     rcx, 13                 ; g * 2048 * 4
    mov     rdx, [cb_argmax_vals]
    add     rdx, rcx
    mov     [rax + 0x00], rdx
    mov     rdx, [cb_argmax_ids]
    add     rdx, rcx
    mov     [rax + 0x08], rdx
    mov     rdx, [rbp + CbGpuWs.logits]
    mov     [rax + 0x10], rdx
    mov     ecx, [g_vocab_per_gpu]
    mov     [rax + 0x18], ecx
    imul    ecx, ebx
    mov     [rax + 0x1C], ecx
    imul    ecx, [rsp + 12], 7      ; B = c_draft * 7
    mov     [rax + 0x20], ecx
    mov     dword [rax + 0x24], 2   ; write_capped=2: raw un-clamped argmax (PLASM_CB_DF_TOP1_RAW=1 default, main 16fce6a)
    cmp     dword [cb_df_top1_raw], 0
    jne     .df_lm_wc_ok
    mov     dword [rax + 0x24], 0   ; PLASM_CB_DF_TOP1_RAW=0: softcapped score compare
.df_lm_wc_ok:

    shl     ecx, 5
    mov     edi, ebx
    mov     rsi, r15
    mov     rdx, rax
    mov     r8d, 32
    xor     r9d, r9d
    call    kfd_mgpu_enqueue

    inc     ebx
    jmp     .df_lm_g

.df_sync:
    cmp     qword [cb_trace_ptr], 0
    je      .df_sync_ovl
    mov     edi, 16                 ; offset 16 = df_submit_ns
    call    cb_trace_stamp_off
.df_sync_ovl:
    ; Optional host work overlapped with the draft (serve: deferred SSE writes), after kicking it.
    mov     rax, [cb_df_overlap_fn]
    test    rax, rax
    jz      .df_sync_now
    call    kfd_mgpu_kick_all
    call    [cb_df_overlap_fn]
.df_sync_now:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret
    cmp     qword [cb_trace_ptr], 0
    je      .df_sync_done
    mov     edi, 24                 ; offset 24 = df_complete_ns
    call    cb_trace_stamp_off
.df_sync_done:
%ifdef CB_PROFILE
    cmp     dword [rsp + 16], 6
    jb      .pdf_no1
    cmp     dword [cb_prof_df_seen], 8
    jae     .pdf_no1
    inc     dword [cb_prof_df_seen]
    call    cb_prof_now_ns
    mov     r12, rax
    lea     rdi, [m_prof_df]
    call    muse_print_str
    mov     edi, [rsp + 16]
    call    muse_print_dec
    lea     rdi, [m_prof_dfa]
    call    muse_print_str
    mov     rax, [cb_prof_df_t1]
    sub     rax, [cb_prof_step_t0]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    muse_print_dec
    lea     rdi, [m_prof_df5]
    call    muse_print_str
    mov     rax, [cb_prof_df_t2]
    sub     rax, [cb_prof_df_t1]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    muse_print_dec
    lea     rdi, [m_prof_dflm]
    call    muse_print_str
    mov     rax, r12
    sub     rax, [cb_prof_df_t2]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    muse_print_dec
    lea     rdi, [m_prof_tot]
    call    muse_print_str
    mov     rax, r12
    sub     rax, [cb_prof_step_t0]
    xor     edx, edx
    mov     ecx, 1000
    div     rcx
    mov     rdi, rax
    call    muse_print_dec
    lea     rdi, [m_cb_nl]
    call    muse_print_str
.pdf_no1:
%endif

    mov     r12, [rsp + 0]
    mov     rdi, [r12 + CbDfArgs.out_draft_ids]
    imul    esi, [rsp + 12], 7      ; n_df_lm = c_draft * 7
    mov     rdx, [rsp + 32]
    add     rdx, CB_SM_LM_ROWS      ; scatter to out_draft_ids[r*8 + 1..7]!
    call    cb_reduce_argmax_host

    ; Overwrite slot 0 of each request r with cur_toks[r]
    mov     r12, [rsp + 0]
    mov     rdi, [r12 + CbDfArgs.out_draft_ids]
    mov     rsi, [r12 + CbDfArgs.cur_toks]
    xor     ecx, ecx
.fix_s0:
    cmp     ecx, [rsp + 12]
    jge     .ok_ret
    mov     eax, [rsi + rcx*4]
    mov     edx, ecx
    shl     edx, 3                  ; r * 8
    mov     [rdi + rdx*4], eax
    inc     ecx
    jmp     .fix_s0

.sync_only:
    cmp     qword [cb_trace_ptr], 0
    je      .df_sync_only_go
    mov     edi, 16                 ; offset 16 = df_submit_ns
    call    cb_trace_stamp_off
.df_sync_only_go:
    call    kfd_mgpu_sync_all
    test    rax, rax
    js      .ret
    cmp     qword [cb_trace_ptr], 0
    je      .ret
    mov     edi, 24                 ; offset 24 = df_complete_ns
    call    cb_trace_stamp_off
    jmp     .ret

.df_err_inval:
    mov     eax, -22
    jmp     .ret

.ok_ret:
    xor     eax, eax
.ret:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .data
align 8
cb_df_overlap_fn:   dq 0                ; void (*)(void), called by muse_cb_dflash2_step after its kick
cb_trace_ptr:       dq 0                ; host trace timestamp array [4 x u64] (0 when trace OFF)
align 4
cb_vram_contig_cfg: dd 1
cb_swadirect_en:    dd 0
cb_ck78_burst_en:   dd 0
cb_moe_tk512_mode:  dd 0
cb_d3_post_kg8_en:  dd 0
cb_s4_opt_en:       dd 0
cb_fast_radix_cfg:  dd 1
cb_ck79_min_en:     dd 0
cb_ck80_min_en:     dd 0
cb_ck82_min_en:     dd 0
cb_ck57_df9_en:     dd 1
cb_ck56_dyn9_en:    dd 1
cb_moe_gu_v11_mode: dd 1
cb_moe_dn_v11_mode: dd 3
cb_ck77_gem9_mode:  dd 0
cb_v14_a1_mode:     dd 0
cb_v14_a2_mode:     dd 0
cb_v14_e1_gu_mode:  dd 0
cb_v14_e1_dn_mode:  dd 0
cb_v14_d4_mode:     dd 0
cb_v15_d1_mode:     dd 0
cb_v15_qkv_wide_mode: dd 0
cb_v15_sg_mode:     dd 0
cb_v16_ck80_combo_en: dd 0
cb_v16_atom_full_en:  dd 0
cb_v16_atom_min_kv:   dd 0
cb_v16_atom_max_batch: dd 1
cb_v16_atom_kv_pages: dd 8192
cb_v16_check_mode:    dd 1
cb_v16_timing_en:     dd 0
cb_v16_atom_swa_en:   dd 0
cb_v16_atom_swa_max_batch: dd 1
cb_v17_qkv_fuse_mode: dd 0
cb_v17_ck79_tap_en:   dd 0
cb_v18_qkv_v2_mode:   dd 0
cb_v18_dn_grid_mode:  dd 0
cb_v19_ep_ring_mode:  dd 0
cb_swa_radix_commit_first_cfg: dd 0
cb_desc_vram_on:        dd 0
cb_p7s_swa_on:          dd 0
cb_df_top1_raw:         dd 1       ; main 16fce6a: 1 (default) = raw un-clamped drafter top-1 (PLASM_CB_DF_TOP1_RAW=0 -> softcapped)
cb_v21_main_highm_en:   dd 0
cb_v21_p7s_bal_en:      dd 0
cb_v21_p7m_merge_en:    dd 0
cb_v21_k64_extend_en:   dd 0
cb_v21_swa_thresh768_en: dd 0
section .note.GNU-stack noalloc noexec nowrite progbits
