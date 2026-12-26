; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; kernels/lamp_dbg.inc : debug knobs shared by the Lamport collective kernels (compiled out of release builds)
;   -DLAMP_DBG : poll bound LAMP_SPIN_BOUND drops from 0x04000000 (minutes of spin) to 0x00040000 (~1 s) so a missing peer ends the wave
;                instead of keeping a queue busy; see LAMP_DBG_TIMEOUT for the diagnostic record.
%ifdef LAMP_DBG
%define LAMP_SPIN_BOUND 0x00040000
%else
%define LAMP_SPIN_BOUND 0x04000000
%endif

; LAMP_DBG_TIMEOUT kid, diag_off, s_peer, s_slot_off, s_tg, vtmp
;   Debug builds only. On a poll timeout the wave writes two dwords into its own (VRAM, host-readable) kernarg block at diag_off:
;     word0 = 0xDB6E0000 | kid << 8 | peer << 4 | (slot_off >> 25)      word1 = tgid (row / WG id)
;   The host (lamp_dbg_scan) scans the used kernarg ring after each step, prints kernel id / GPU / peer / slot / tgid and exits(1).
;   Everything except s[0:1] (kernarg pointer) is dead at the call site; s64..s66 and v[vtmp..vtmp+2] are scratch.
%macro LAMP_DBG_TIMEOUT 6
%ifdef LAMP_DBG
    R4_S_LSHL_B32        64, %3, R_IMM(4)
    R4_S_LSHR_B32        65, %4, R_IMM(25)
    R4_S_OR_B32          64, 64, 65
    R4_S_MOV_B32_LIT     66, (0xDB6E0000 | ((%1) << 8))
    R4_S_OR_B32          64, 64, 66
    R4_V_MOV_B32_E32     (%6), 64
    R4_V_MOV_B32_E32     ((%6) + 1), %5
    R4_V_MOV_B32_E32     ((%6) + 2), R_IMM(0)
    R4_GLOBAL_STORE_B32  ((%6) + 2), (%6), 0, (%2)
    R4_GLOBAL_STORE_B32  ((%6) + 2), ((%6) + 1), 0, ((%2) + 4)
%endif
%endmacro
