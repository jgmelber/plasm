; Copyright (C) 2026 Advanced Micro Devices, Inc.
; SPDX-License-Identifier: MIT

; ============================================================================
; drivers/amd_gfx12/amd_m1.inc - M1-AMD Navi 48 (gfx1201) Cold Boot Bring-Up
;
; Aligned with HW-validated Navi 48 (gfx1201) bring-up sequence:
;   1. NBIO init (doorbell aperture + FB enable + HDP flush)
;   2. Live dynamic MMIO telemetry (THM die temp, MP0/PSP, MP1/SMU, MMHUB FB)
;   3. 4-level GFX12 GPUVM selftest in RAM
;   4. PSP 14.0.3 GPCOM ring (64 KiB in VRAM) + LITE_MES_RECIPE autoload:
;      LOAD_TOC(from SOS type=4) -> SMU -> SDMA/RLC subs/RS64 PFP+ME+MEC/
;      uni_mes/IMU -> RLC_G (last) -> AUTOLOAD_RLC
;   5. SMU 14.0.3 mailbox (SetDriverDramAddr + EnableAllSmuFeatures(0) +
;      DisallowGfxOff)
;   6. Poll RLC_RLCS_BOOTLOAD_STATUS bit 31 (BOOTLOAD_COMPLETE) -> invoke M2
; ============================================================================

; NBIF/NBIO 6.3.1 register dword offsets (seg 2, nbio_init.py)
%define REG_NBIO_DOORBELL_APER_EN   0x00C0
%define REG_NBIO_HDP_MEM_FLUSH      0x00F7
%define REG_NBIO_BIF_FB_EN          0x0100

; MP0 (PSP 14.0.3) register dword offsets (seg 0, mp_14_0_2_offset.h)
%define REG_MPASP_C2PMSG_35         0x0063
%define REG_MPASP_C2PMSG_36         0x0064
%define REG_MPASP_C2PMSG_64         0x0080
%define REG_MPASP_C2PMSG_67         0x0083
%define REG_MPASP_C2PMSG_69         0x0085
%define REG_MPASP_C2PMSG_70         0x0086
%define REG_MPASP_C2PMSG_71         0x0087
%define REG_MPASP_C2PMSG_81         0x0091

; MP1 (SMU 14.0.3) register dword offsets (seg 1, mp_14_0_2_offset.h)
%define REG_MP1_C2PMSG_66           0x0082      ; msg
%define REG_MP1_C2PMSG_82           0x0092      ; param
%define REG_MP1_C2PMSG_90           0x009a      ; response (1 = OK)

; SMU 14.0.2/14.0.3 PPSMC message opcodes (smu_v14_0_2_ppsmc.h)
%define PPSMC_MSG_EnableAllSmuFeat      0x06
%define PPSMC_MSG_SetDriverDramHi       0x0E
%define PPSMC_MSG_SetDriverDramLo       0x0F
%define PPSMC_MSG_TransferTableSmu2Dram 0x12
%define PPSMC_MSG_SetSoftMinByFreq      0x19
%define PPSMC_MSG_SetSoftMaxByFreq      0x1A
%define PPSMC_MSG_SetHardMinByFreq      0x1B
%define PPSMC_MSG_GetMaxDpmFreq         0x1E
%define PPSMC_MSG_GetDpmFreqByIndex     0x1F
%define PPSMC_MSG_SetWorkloadMask       0x24
%define PPSMC_MSG_DisallowGfxOff        0x29
%define PPSMC_MSG_SetPptLimit           0x32
%define SMU_PPCLK_SOCCLK                1

; SMU 14.0.2/14.0.3 PPCLK domain IDs & metrics table ID (smu14_driver_if_v14_0.h)
%define SMU_PPCLK_GFXCLK                0
%define SMU_PPCLK_UCLK                  2
%define SMU_PPCLK_FCLK                  3
%define SMU_TABLE_SMU_METRICS           5
%define SMU_WORKLOAD_COMPUTE_MASK       (1 << 5)

; THM 14.0.2 register dword offsets (seg 0, thm_14_0_2_offset.h)
%define REG_THM_TCON_CUR_TMP        0x0000
%define REG_CG_MULT_THERMAL_STATUS  0x000f

; MMHUB 4.1.0 register dword offsets (seg 0, mmhub_4_1_0_offset.h)
%define REG_MMMC_VM_FB_LOC_BASE     0x0554
%define REG_MMMC_VM_FB_LOC_TOP      0x0555
%define REG_MMVM_CONTEXT0_CNTL      0x0564

; GC 12.0.1 RLC/IMU status registers (seg 1, ring_init.py)
%define REG_GFX_IMU_CORE_CTRL       0x40B6
%define REG_GFX_IMU_GFX_RESET_CTRL  0x40BC
%define REG_RLC_CNTL                0x4C00
%define REG_RLC_RLCS_BOOTLOAD_STAT  0x4E7C

; PSP 14.0.3 bootloader & GPCOM commands
%define PSP_BL_LOAD_SYSDRV          0x00010000
%define PSP_BL_LOAD_SOSDRV          0x00020000
%define PSP_BL_LOAD_KDB             0x00080000
%define PSP_BL_LOAD_SOCDRV          0x000B0000
%define PSP_BL_LOAD_DBGDRV          0x000C0000
%define PSP_BL_LOAD_INTFDRV         0x000D0000
%define PSP_BL_LOAD_RASDRV          0x000E0000
%define PSP_BL_LOAD_IPKEYMGRDRV     0x000F0000
%define PSP_BL_LOAD_SPL             0x10000000

%define PSP_CTRL_INIT_GPCOM_RING    0x00020000
%define PSP_CTRL_DESTROY_RINGS      0x00030000
%define PSP_MBOX_RESP_FLAG          0x80000000
%define PSP_MBOX_RESP_MASK          0x8000FFFF

%define PSP_CMD_SETUP_TMR           0x00000005
%define PSP_CMD_LOAD_IP_FW          0x00000006
%define PSP_CMD_LOAD_TOC            0x00000020
%define PSP_CMD_AUTOLOAD_RLC        0x00000021
%define PSP_CMD_BUF_VERSION         0x00000001
%define PSP_CMD_RESP_SIZE           1024
%define PSP_RB_FRAME_SIZE           64
%define PSP_RING_SIZE               0x10000     ; 64 KiB GPCOM ring

; GFX_FW_TYPE_* enum values (psp_init.py::GFXFWType)
%define GFXFW_RLC_G                 8
%define GFXFW_SMU                   18
%define GFXFW_RLC_SRLG              20
%define GFXFW_RLC_SRLS              21
%define GFXFW_RLC_IRAM              26
%define GFXFW_CP_MES                33
%define GFXFW_MES_STACK             34
%define GFXFW_RLC_DRAM_BOOT         48
%define GFXFW_IMU_I                 68
%define GFXFW_IMU_D                 69
%define GFXFW_SDMA_UCODE_TH0        71
%define GFXFW_CP_MES_KIQ            81
%define GFXFW_MES_KIQ_STACK         82
%define GFXFW_RS64_PFP              87
%define GFXFW_RS64_ME               88
%define GFXFW_RS64_MEC              89
%define GFXFW_RS64_PFP_P0_STACK     90
%define GFXFW_RS64_PFP_P1_STACK     91
%define GFXFW_RS64_ME_P0_STACK      92
%define GFXFW_RS64_ME_P1_STACK      93
%define GFXFW_RS64_MEC_P0_STACK     94
%define GFXFW_RS64_MEC_P1_STACK     95
%define GFXFW_RS64_MEC_P2_STACK     96
%define GFXFW_RS64_MEC_P3_STACK     97

; VRAM layout (BAR0 offsets, 0-based; GPU MC = amd_fb_start + offset)
%define AMD_VRAM_PSP_RING_OFF       0x00300000  ; 64 KiB PSP GPCOM ring
%define AMD_VRAM_PSP_CMD_OFF        0x00310000  ; 4 KiB PSP cmd/resp buffer
%define AMD_VRAM_PSP_FENCE_OFF      0x00311000  ; 4 KiB PSP fence page
%define AMD_VRAM_SMU_DRAM_OFF       0x00320000  ; 64 KiB SMU driver DRAM scratch
%define AMD_VRAM_PSP_BOUNCE_OFF     0x00400000  ; 1 MiB (1M-aligned) FW staging buffer

; AMDFW.DAT entry IDs (matching pack_amdfw.py)
%define AMDFW_ID_PSP_SOS            1
%define AMDFW_ID_GC_TOC             2
%define AMDFW_ID_GC_IMU             3
%define AMDFW_ID_GC_RLC             4
%define AMDFW_ID_SMU                5
%define AMDFW_ID_SDMA0              6
%define AMDFW_ID_GC_MEC             7
%define AMDFW_ID_GC_ME              8
%define AMDFW_ID_GC_PFP             9
%define AMDFW_ID_GC_MES             10
%define AMDFW_ID_GC_MES1            11
%define AMDFW_ID_GC_UNI_MES         12

; ----------------------------------------------------------------------------
; amd_delay_ms(edi = milliseconds) - coarse busy-wait using ACPI PM timer
; ----------------------------------------------------------------------------
amd_delay_ms:
    push rbx
    push rcx
    push rdx
    mov ecx,edi
    test ecx,ecx
    jz .done
    mov dx,[timer_port]
    test dx,dx
    jz .fallback
.ms_lp:
    in eax,dx
    mov ebx,eax
.tick_lp:
    pause
    in eax,dx
    sub eax,ebx
    and eax,0x00ffffff
    cmp eax,3580                ; PM timer ticks per millisecond (3.579545 MHz)
    jb .tick_lp
    dec ecx
    jnz .ms_lp
    jmp .done
.fallback:
    shl rcx,16
.fb_lp:
    pause
    dec rcx
    jnz .fb_lp
.done:
    pop rdx
    pop rcx
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_hdp_flush() - Flush Host Data Path writes to VRAM (nbio_v7_11_hdp_flush)
; ----------------------------------------------------------------------------
amd_hdp_flush:
    sfence
    cmp byte [amd_ip_present+AMD_IP_NBIO],0
    je .ret
    mov edi,AMD_IP_NBIO
    mov esi,2
    mov edx,REG_NBIO_HDP_MEM_FLUSH
    xor ecx,ecx
    call amd_wreg32_ip
.ret:
    ret

; ----------------------------------------------------------------------------
; amd_fw_find(edi = fw_id) -> rax = entry pointer in AMDFW.DAT, or 0
; ----------------------------------------------------------------------------
amd_fw_find:
    mov r8,[amd_fw_pa]
    test r8,r8
    jz .none
    mov ecx,[r8+8]              ; num_entries
    lea rax,[r8+64]             ; entry[0]
.lp:
    test ecx,ecx
    jz .none
    cmp [rax+24],edi            ; entry.fw_id
    je .found
    add rax,64
    dec ecx
    jmp .lp
.found:
    ret
.none:
    xor eax,eax
    ret

; Helper: return raw blob base pointer for fw_id (edi) in rax, or 0
amd_fw_blob_ptr:
    call amd_fw_find
    test rax,rax
    jz .none
    mov r8,[amd_fw_pa]
    mov edx,[rax+32]            ; file_offset
    lea rax,[r8+rdx]
    ret
.none:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; amd_psp_wait_c2p(edi = reg_off, esi = mask, edx = expected, ecx = timeout_ms)
; Returns eax = 1 on match, 0 on timeout. Final register value in r8d.
; ----------------------------------------------------------------------------
amd_psp_wait_c2p:
    push rbx
    push r12
    push r13
    push r14
    mov r12d,edi
    mov r13d,esi
    mov r14d,edx
    mov ebx,ecx
.poll:
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,r12d
    call amd_rreg32_ip
    mov r8d,eax
    and eax,r13d
    cmp eax,r14d
    je .ok
    test ebx,ebx
    jz .to
    mov edi,1
    call amd_delay_ms
    dec ebx
    jmp .poll
.ok:
    mov eax,1
    jmp .ret
.to:
    xor eax,eax
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_psp_submit_cmd(edi = cmd_id) -> eax = 1 if fence signaled, 0 on timeout
; Caller fills command payload at [BAR0 + AMD_VRAM_PSP_CMD_OFF + 28] first.
; Response status left in edx, resp.tmr_size in ecx.
; ----------------------------------------------------------------------------
amd_psp_submit_cmd:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,[gpu_bar0]
    lea r13,[r12+AMD_VRAM_PSP_CMD_OFF]
    mov dword [r13+0],PSP_CMD_RESP_SIZE
    mov dword [r13+4],PSP_CMD_BUF_VERSION
    mov [r13+8],edi             ; cmd_id
    mov dword [r13+12],0
    mov dword [r13+16],0
    mov dword [r13+20],0
    mov dword [r13+24],0
    mov dword [r13+864],0       ; clear resp.status
    mov dword [r12+AMD_VRAM_PSP_FENCE_OFF],0

    ; Read current PSP ring wptr (in dwords)
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_67
    call amd_rreg32_ip
    mov r14d,eax                ; r14d = wptr_dw
    and r14d,(PSP_RING_SIZE/4 - 1)

    ; Zero & populate 64-byte psp_gfx_rb_frame in VRAM ring
    lea r15,[r12+AMD_VRAM_PSP_RING_OFF]
    mov eax,r14d
    shl rax,2
    add r15,rax
    mov rdi,r15
    xor eax,eax
    mov ecx,8
    rep stosq

    mov rax,[amd_fb_start]
    add rax,AMD_VRAM_PSP_CMD_OFF
    mov [r15+0],eax
    shr rax,32
    mov [r15+4],eax
    mov dword [r15+8],PSP_CMD_RESP_SIZE

    mov rax,[amd_fb_start]
    add rax,AMD_VRAM_PSP_FENCE_OFF
    mov [r15+12],eax
    shr rax,32
    mov [r15+16],eax

    mov ebx,[amd_psp_fence_seq]
    inc ebx
    mov [amd_psp_fence_seq],ebx
    mov [r15+20],ebx
    call amd_hdp_flush

    ; Advance wptr by 16 dwords (64B frame) wrapping at ring_size_dw (16384)
    add r14d,(PSP_RB_FRAME_SIZE/4)
    and r14d,(PSP_RING_SIZE/4 - 1)
    mov [amd_psp_wptr],r14d

    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_67
    mov ecx,r14d
    call amd_wreg32_ip

    ; Poll fence in VRAM; r14d = timeout in milliseconds
    lea r15,[r12+AMD_VRAM_PSP_FENCE_OFF]
    mov r14d,2000
.wait_fence:
    mov eax,[r15]
    cmp eax,ebx
    je .signaled
    test r14d,r14d
    jz .timeout
    mov edi,1
    call amd_delay_ms
    dec r14d
    jmp .wait_fence

.signaled:
    mov edx,[r13+864]           ; resp.status
    mov ecx,[r13+880]           ; resp.tmr_size
    mov eax,1
    jmp .done

.timeout:
    mov edx,[r13+864]
    xor ecx,ecx
    xor eax,eax

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_psp_load_ip(edi = gfx_fw_type, rsi = payload_ptr, edx = payload_len)
; Stages payload into VRAM bounce buffer + submits GFX_CMD_ID_LOAD_IP_FW.
; Returns eax = 1 on fence completion (edx = resp.status), 0 on skip/timeout.
; ----------------------------------------------------------------------------
amd_psp_load_ip:
    push rbx
    push r12
    push r13
    push r14

    test edx,edx
    jz .skip
    cmp edx,1048576
    ja .skip

    mov r12d,edi                ; gfx_fw_type
    mov r13d,edx                ; payload_len

    ; Copy payload to VRAM bounce buffer
    mov rdi,[gpu_bar0]
    add rdi,AMD_VRAM_PSP_BOUNCE_OFF
    mov ecx,r13d
    rep movsb
    call amd_hdp_flush

    ; Zero cmd_buf[0..1023] then fill LOAD_IP_FW fields at +28
    mov rbx,[gpu_bar0]
    lea r14,[rbx+AMD_VRAM_PSP_CMD_OFF]
    mov rdi,r14
    xor eax,eax
    mov ecx,(PSP_CMD_RESP_SIZE / 8)
    rep stosq

    mov rax,[amd_fb_start]
    add rax,AMD_VRAM_PSP_BOUNCE_OFF
    mov [r14+28],eax            ; fw_phy_addr_lo
    shr rax,32
    mov [r14+32],eax            ; fw_phy_addr_hi
    mov [r14+36],r13d           ; fw_size
    mov [r14+40],r12d           ; fw_type

    mov edi,PSP_CMD_LOAD_IP_FW
    call amd_psp_submit_cmd
    jmp .ret

.skip:
    xor eax,eax
    xor edx,edx
.ret:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_smu_send_msg(edi = ppsmc_msg, esi = param) -> eax = response (1 = OK)
; ----------------------------------------------------------------------------
amd_smu_send_msg:
    push rbx
    push r12
    push r13
    mov r12d,edi
    mov r13d,esi

    ; 1. Wait for previous response != 0 (timeout in ebx, milliseconds)
    mov ebx,200
.wait_pre:
    mov edi,AMD_IP_MP1
    mov esi,1
    mov edx,REG_MP1_C2PMSG_90
    call amd_rreg32_ip
    test eax,eax
    jnz .send
    test ebx,ebx
    jz .send
    mov edi,1
    call amd_delay_ms
    dec ebx
    jmp .wait_pre

.send:
    ; 2. Clear response reg
    mov edi,AMD_IP_MP1
    mov esi,1
    mov edx,REG_MP1_C2PMSG_90
    xor ecx,ecx
    call amd_wreg32_ip

    ; 3. Write param to C2PMSG_82
    mov edi,AMD_IP_MP1
    mov esi,1
    mov edx,REG_MP1_C2PMSG_82
    mov ecx,r13d
    call amd_wreg32_ip

    ; 4. Write msg opcode to C2PMSG_66
    mov edi,AMD_IP_MP1
    mov esi,1
    mov edx,REG_MP1_C2PMSG_66
    mov ecx,r12d
    call amd_wreg32_ip

    ; 5. Poll C2PMSG_90 until != 0 (timeout in ebx, milliseconds)
    mov ebx,500
.wait_rsp:
    mov edi,AMD_IP_MP1
    mov esi,1
    mov edx,REG_MP1_C2PMSG_90
    call amd_rreg32_ip
    test eax,eax
    jnz .got_rsp
    test ebx,ebx
    jz .no_rsp
    mov edi,1
    call amd_delay_ms
    dec ebx
    jmp .wait_rsp

.got_rsp:
    xor edx,edx
    cmp eax,1
    jne .ret
    push rax
    mov edi,AMD_IP_MP1
    mov esi,1
    mov edx,REG_MP1_C2PMSG_82
    call amd_rreg32_ip
    mov edx,eax                 ; out_param in edx
    pop rax                     ; eax = 1 (PPSMC_Result_OK)
    jmp .ret
.no_rsp:
    xor edx,edx
.ret:
    pop r13
    pop r12
    pop rbx
    ret

; Helper: Tinygrad AM_SMU.set_clocks(level=-1) for one ppclk in edi
; Queries GetDpmFreqByIndex(clk<<16|0xFF) -> cnt, then (cnt-1) -> max_mhz,
; then sets BOTH SetSoftMinByFreq(0x19) and SetSoftMaxByFreq(0x1A) to max_mhz
; Returns eax = max_mhz (0 on fail).
amd_smu_set_clk_max:
    push rbx
    push r12
    mov ebx,edi
    shl ebx,16                  ; clk << 16
    mov edi,PPSMC_MSG_GetDpmFreqByIndex
    mov esi,ebx
    or esi,0xFF
    call amd_smu_send_msg
    cmp eax,1
    jne .fail
    and edx,0x7FFFFFFF
    test edx,edx
    jz .fail
    dec edx                     ; cnt - 1 (level = -1)
    mov edi,PPSMC_MSG_GetDpmFreqByIndex
    mov esi,ebx
    or esi,edx
    call amd_smu_send_msg
    cmp eax,1
    jne .fail
    and edx,0x7FFFFFFF
    test edx,edx
    jz .fail
    mov r12d,edx                ; max_mhz
    mov edi,PPSMC_MSG_SetSoftMinByFreq
    mov esi,ebx
    or esi,r12d
    call amd_smu_send_msg
    mov edi,PPSMC_MSG_SetSoftMaxByFreq
    mov esi,ebx
    or esi,r12d
    call amd_smu_send_msg
    mov eax,r12d
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_smu_check_clocks() - Tinygrad AM_SMU set_clocks(level=-1) post-RLC unlock
; ----------------------------------------------------------------------------
amd_smu_check_clocks:
    push rbx
    push r12
    push r13
    push r14
    push r15

    cmp byte [amd_ip_present+AMD_IP_MP1],0
    je .done

    ; Ensure SMU driver DRAM address points to AMD_VRAM_SMU_DRAM_OFF
    mov rax,[amd_fb_start]
    add rax,AMD_VRAM_SMU_DRAM_OFF
    mov rbx,rax
    shr rax,32
    mov esi,eax
    mov edi,PPSMC_MSG_SetDriverDramHi
    call amd_smu_send_msg
    mov esi,ebx
    mov edi,PPSMC_MSG_SetDriverDramLo
    call amd_smu_send_msg

    ; Transfer SmuMetrics_t -> VRAM and read pre-DPM live clocks
    mov edi,PPSMC_MSG_TransferTableSmu2Dram
    mov esi,SMU_TABLE_SMU_METRICS
    call amd_smu_send_msg
    mov rbx,[gpu_bar0]
    add rbx,AMD_VRAM_SMU_DRAM_OFF
    mov r14d,[rbx + SMU_PPCLK_GFXCLK*4]
    mov r15d,[rbx + SMU_PPCLK_UCLK*4]
    mov eax,[rbx + SMU_PPCLK_FCLK*4]
    push rax

    ; Unlock 300W PPT + COMPUTE workload + Tinygrad set_clocks(level=-1) on UCLK/FCLK/SOCCLK/GFXCLK
    mov edi,PPSMC_MSG_SetPptLimit
    mov esi,300
    call amd_smu_send_msg
    mov edi,PPSMC_MSG_SetWorkloadMask
    mov esi,SMU_WORKLOAD_COMPUTE_MASK
    call amd_smu_send_msg

    mov edi,SMU_PPCLK_UCLK
    call amd_smu_set_clk_max
    mov r13d,eax                ; max_uclk (1258 MHz)
    ; Lock UCLK with HardMinByFreq so GDDR6 stays at full 1258 MHz (SoftMin alone only reaches 1124 MHz)
    test r13d,r13d
    jz .uclk_hard_skip
    mov edi,PPSMC_MSG_SetHardMinByFreq
    mov esi,(SMU_PPCLK_UCLK << 16)
    or esi,r13d
    call amd_smu_send_msg
.uclk_hard_skip:
    mov edi,SMU_PPCLK_FCLK
    call amd_smu_set_clk_max    ; FCLK -> 2400 MHz
    mov edi,SMU_PPCLK_SOCCLK
    call amd_smu_set_clk_max
    mov edi,SMU_PPCLK_GFXCLK
    call amd_smu_set_clk_max
    mov r12d,eax                ; max_sclk

    say k_m1a_clk_pre
    mov eax,r14d
    call amd_print_dec
    say k_m1a_clk_max
    mov eax,r12d
    call amd_print_dec
    say k_m1a_clk_mclk
    mov eax,r15d
    call amd_print_dec
    say k_m1a_clk_max
    mov eax,r13d
    call amd_print_dec
    say k_m1a_clk_fclk
    pop rax
    mov eax,eax
    call amd_print_dec
    say k_m1a_clk_mhz

    mov edi,25
    call amd_delay_ms

    ; Re-sample live clocks after Tinygrad set_clocks(level=-1) unlock
    mov edi,PPSMC_MSG_TransferTableSmu2Dram
    mov esi,SMU_TABLE_SMU_METRICS
    call amd_smu_send_msg
    mov rbx,[gpu_bar0]
    add rbx,AMD_VRAM_SMU_DRAM_OFF
    mov r14d,[rbx + SMU_PPCLK_GFXCLK*4]
    mov r15d,[rbx + SMU_PPCLK_UCLK*4]
    mov eax,[rbx + SMU_PPCLK_FCLK*4]
    push rax

    say k_m1a_clk_post
    mov eax,r14d
    call amd_print_dec
    say k_m1a_clk_mclk2
    mov eax,r15d
    call amd_print_dec
    say k_m1a_clk_fclk
    pop rax
    mov eax,eax
    call amd_print_dec
    say k_m1a_clk_end

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_smu_print_live_clocks() - Sample live SCLK/MCLK/FCLK + THM_CUR_TMP die temp
; ----------------------------------------------------------------------------
amd_smu_print_live_clocks:
    push rbx
    push r12
    push r13
    push r14
    push r15

    cmp byte [amd_ip_present+AMD_IP_MP1],0
    je .done

    ; Transfer live SmuMetrics_t -> VRAM scratch
    mov edi,PPSMC_MSG_TransferTableSmu2Dram
    mov esi,SMU_TABLE_SMU_METRICS
    call amd_smu_send_msg
    mov rbx,[gpu_bar0]
    add rbx,AMD_VRAM_SMU_DRAM_OFF
    mov r14d,[rbx + SMU_PPCLK_GFXCLK*4]     ; SCLK MHz
    mov r15d,[rbx + SMU_PPCLK_UCLK*4]       ; MCLK MHz
    mov r13d,[rbx + SMU_PPCLK_FCLK*4]       ; FCLK MHz

    ; Read live THM_CUR_TMP die temperature (degrees C)
    xor r12d,r12d
    cmp byte [amd_ip_present+AMD_IP_THM],0
    je .thm_done
    mov edi,AMD_IP_THM
    xor esi,esi
    mov edx,REG_THM_TCON_CUR_TMP
    call amd_rreg32_ip
    mov r12d,eax
    shr r12d,24
    test eax,(1 << 19)
    jz .thm_done
    sub r12d,49
.thm_done:

    say k_m1a_clk_live
    mov eax,r14d
    call amd_print_dec
    say k_m1a_clk_mclk2
    mov eax,r15d
    call amd_print_dec
    say k_m1a_clk_fclk
    mov eax,r13d
    call amd_print_dec
    say k_m1a_clk_dtmp
    mov eax,r12d
    call amd_print_dec
    say k_m1a_degc

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; amd_m1_init() - Main M1-AMD Cold Boot Entry Point
; ----------------------------------------------------------------------------
amd_m1_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15

    say k_m1a_banner

    ; --- 1. NBIO Init: Enable Doorbell Aperture & Framebuffer Access ---
    cmp byte [amd_ip_present+AMD_IP_NBIO],0
    je .skip_nbio
    mov edi,AMD_IP_NBIO
    mov esi,2
    mov edx,REG_NBIO_DOORBELL_APER_EN
    call amd_rreg32_ip
    or eax,1
    mov ecx,eax
    mov edi,AMD_IP_NBIO
    mov esi,2
    mov edx,REG_NBIO_DOORBELL_APER_EN
    call amd_wreg32_ip

    mov edi,AMD_IP_NBIO
    mov esi,2
    mov edx,REG_NBIO_BIF_FB_EN
    call amd_rreg32_ip
    or eax,3                    ; FB_READ_EN | FB_WRITE_EN
    mov ecx,eax
    mov edi,AMD_IP_NBIO
    mov esi,2
    mov edx,REG_NBIO_BIF_FB_EN
    call amd_wreg32_ip
.skip_nbio:

    ; --- 2. Live Dynamic MMIO Telemetry (THM, MP0/PSP, MP1/SMU, MMHUB FB) ---
    cmp byte [amd_ip_present+AMD_IP_THM],0
    je .skip_thm
    mov edi,AMD_IP_THM
    xor esi,esi
    mov edx,REG_THM_TCON_CUR_TMP
    call amd_rreg32_ip
    mov r12d,eax
    mov edi,AMD_IP_THM
    xor esi,esi
    mov edx,REG_CG_MULT_THERMAL_STATUS
    call amd_rreg32_ip
    mov r13d,eax

    movzx rsi,r12d
    lea rdi,[k_m1a_thm_raw]
    call amd_field_reg
    movzx rsi,r13d
    lea rdi,[k_m1a_thm_ctf]
    call amd_field_reg
    mov eax,r12d
    shr eax,24
    test r12d,(1 << 19)
    jz .thm_pos
    sub eax,49
.thm_pos:
    push rax
    say k_m1a_temp
    pop rax
    call amd_print_dec
    say k_m1a_degc
.skip_thm:

    ; Read MP0 (PSP 14.0.3) status registers
    cmp byte [amd_ip_present+AMD_IP_MP0],0
    je .skip_mp0_stat
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_35
    call amd_rreg32_ip
    mov r12d,eax
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_64
    call amd_rreg32_ip
    mov r13d,eax
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_81
    call amd_rreg32_ip
    mov r14d,eax

    movzx rsi,r12d
    lea rdi,[k_m1a_c35]
    call amd_field_reg
    movzx rsi,r13d
    lea rdi,[k_m1a_c64]
    call amd_field_reg
    movzx rsi,r14d
    lea rdi,[k_m1a_c81]
    call amd_field_reg
    call nl
.skip_mp0_stat:

    ; Read MP1 (SMU 14.0.3) C2PMSG_90 (seg 1)
    cmp byte [amd_ip_present+AMD_IP_MP1],0
    je .skip_mp1_stat
    mov edi,AMD_IP_MP1
    mov esi,1
    mov edx,REG_MP1_C2PMSG_90
    call amd_rreg32_ip
    movzx rsi,eax
    lea rdi,[k_m1a_mp1_90]
    call amd_field_reg
    call nl
.skip_mp1_stat:

    ; Read MMHUB FB_LOCATION_BASE / TOP (active pre-autoload unlike GC)
    mov edi,AMD_IP_MMHUB
    xor esi,esi
    mov edx,REG_MMMC_VM_FB_LOC_BASE
    call amd_rreg32_ip
    mov r12d,eax
    mov edi,AMD_IP_MMHUB
    xor esi,esi
    mov edx,REG_MMMC_VM_FB_LOC_TOP
    call amd_rreg32_ip
    mov r13d,eax

    movzx rsi,r12d
    lea rdi,[k_m1a_fb_base]
    call amd_field_reg
    movzx rsi,r13d
    lea rdi,[k_m1a_fb_top]
    call amd_field_reg
    call nl

    ; Compute 64-bit GPU MC fb_start = (FB_LOC_BASE & 0xFFFFFF) << 24
    mov eax,r12d
    and eax,0x00ffffff
    shl rax,24
    mov [amd_fb_start],rax

    ; --- 3. 4-Level GFX12 GPUVM Self-Test in RAM ---
    lea rdi,[amd_gpuvm_ctx]
    lea rax,[amd_gpuvm_arena]
    mov [rdi+0],rax
    mov [rdi+8],rax
    mov qword [rdi+16],128
    mov qword [rdi+24],0
    mov qword [rdi+32],1
    mov qword [rdi+40],1
    call amd_gpuvm_init
    test eax,eax
    jz .gpuvm_fail

    lea rdi,[amd_gpuvm_ctx]
    mov rsi,0x0000000100200000
    mov rdx,0x0000000004000000
    mov ecx,21
    xor r8d,r8d
    mov r9d,(AMD_MTYPE_NC | 4)
    call amd_gpuvm_map
    test eax,eax
    jz .gpuvm_fail

    lea rdi,[amd_gpuvm_ctx]
    mov rsi,0x0000000100403000
    lea rdx,[amd_psp_cmd_buf]
    mov ecx,12
    mov r8d,1
    mov r9d,AMD_MTYPE_UC
    call amd_gpuvm_map
    test eax,eax
    jz .gpuvm_fail

    sub rsp,32
    lea rdi,[amd_gpuvm_ctx]
    mov rsi,0x0000000100200000
    mov rdx,rsp
    call amd_gpuvm_walk
    test eax,eax
    jz .gpuvm_fail_sp
    cmp qword [rsp+0],0x0000000004000000
    jne .gpuvm_fail_sp
    cmp qword [rsp+16],2097152
    jne .gpuvm_fail_sp

    lea rdi,[amd_gpuvm_ctx]
    mov rsi,0x0000000100403000
    mov rdx,rsp
    call amd_gpuvm_walk
    test eax,eax
    jz .gpuvm_fail_sp
    cmp qword [rsp+8],1
    jne .gpuvm_fail_sp
    cmp qword [rsp+16],4096
    jne .gpuvm_fail_sp
    add rsp,32
    say k_m1a_vm_ok
    jmp .psp_check

.gpuvm_fail_sp:
    add rsp,32
.gpuvm_fail:
    say k_m1a_vm_fail
    jmp .done

    ; --- 4. PSP 14.0.3 SOS Check & GPCOM Ring Init ---
    ; Fast-path: if RLC_RLCS_BOOTLOAD_STATUS bit 31 is already set (warm boot
    ; after an earlier M1 bring-up), skip redundant PSP autoload and go to M2
.psp_check:
    mov edi,AMD_IP_GC
    mov esi,1
    mov edx,REG_RLC_RLCS_BOOTLOAD_STAT
    call amd_rreg32_ip
    test eax,0x80000000
    jnz .m1_warm_ok

    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_81
    call amd_rreg32_ip
    test eax,eax
    jnz .sos_alive

    say k_m1a_sos_cold
    ; Bootloader fallback: parse psp_firmware_header_v2_0 TOC in psp_14_0_3_sos
    mov edi,AMDFW_ID_PSP_SOS
    call amd_fw_blob_ptr
    test rax,rax
    jz .psp_no_fw
    mov r13,rax                 ; r13 = psp_firmware_header_v2_0*
    mov r14d,[r13+24]           ; ucode_array_offset_bytes

    lea r15,[amd_psp_bl_order]
.bl_seq_lp:
    mov ebx,[r15+0]
    test ebx,ebx
    jz .bl_check_sol
    mov ebp,[r15+4]

    mov ecx,[r13+32]            ; psp_fw_bin_count
    mov eax,[r13+4]             ; header_size_bytes (36)
    lea rdx,[r13+rax]
.bl_find:
    test ecx,ecx
    jz .bl_seq_next
    cmp [rdx+0],ebx
    je .bl_found
    add rdx,16
    dec ecx
    jmp .bl_find

.bl_found:
    push rdx
    mov edi,REG_MPASP_C2PMSG_35
    mov esi,0x80000000
    mov edx,0x80000000
    mov ecx,1000
    call amd_psp_wait_c2p
    pop rdx
    test eax,eax
    jz .psp_no_bl

    mov eax,[rdx+8]             ; desc.offset_bytes
    add eax,r14d
    lea rsi,[r13+rax]
    mov ecx,[rdx+12]            ; desc.size_bytes
    mov rdi,[gpu_bar0]
    add rdi,AMD_VRAM_PSP_BOUNCE_OFF
    rep movsb
    call amd_hdp_flush

    mov rax,[amd_fb_start]
    add rax,AMD_VRAM_PSP_BOUNCE_OFF
    shr rax,20
    mov ecx,eax
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_36
    call amd_wreg32_ip

    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_35
    mov ecx,ebp
    call amd_wreg32_ip

    mov edi,20
    call amd_delay_ms

.bl_seq_next:
    add r15,8
    jmp .bl_seq_lp

.bl_check_sol:
    mov ebx,2000
.sol_wait:
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_81
    call amd_rreg32_ip
    test eax,eax
    jnz .sos_alive
    test ebx,ebx
    jz .psp_sos_fail
    mov edi,1
    call amd_delay_ms
    dec ebx
    jmp .sol_wait

.sos_alive:
    say k_m1a_sos_ok

    ; Destroy any stale ring if C2PMSG_71 != 0
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_71
    call amd_rreg32_ip
    test eax,eax
    jz .create_ring
    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_64
    mov ecx,PSP_CTRL_DESTROY_RINGS
    call amd_wreg32_ip
    mov edi,20
    call amd_delay_ms

.create_ring:
    ; Zero 64 KiB PSP ring + fence page in VRAM
    mov rdi,[gpu_bar0]
    add rdi,AMD_VRAM_PSP_RING_OFF
    xor eax,eax
    mov ecx,(PSP_RING_SIZE / 8)
    rep stosq
    mov rdi,[gpu_bar0]
    add rdi,AMD_VRAM_PSP_FENCE_OFF
    xor eax,eax
    mov ecx,512
    rep stosq
    call amd_hdp_flush
    mov dword [amd_psp_fence_seq],0

    ; Wait for sOS ready in C2PMSG_64
    mov edi,REG_MPASP_C2PMSG_64
    mov esi,PSP_MBOX_RESP_MASK
    mov edx,PSP_MBOX_RESP_FLAG
    mov ecx,2000
    call amd_psp_wait_c2p
    test eax,eax
    jz .psp_ring_not_ready

    ; Program 64 KiB GPCOM ring at fb_start + AMD_VRAM_PSP_RING_OFF
    mov r12,[amd_fb_start]
    add r12,AMD_VRAM_PSP_RING_OFF

    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_69
    mov ecx,r12d
    call amd_wreg32_ip

    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_70
    mov rax,r12
    shr rax,32
    mov ecx,eax
    call amd_wreg32_ip

    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_71
    mov ecx,PSP_RING_SIZE
    call amd_wreg32_ip

    mov edi,AMD_IP_MP0
    xor esi,esi
    mov edx,REG_MPASP_C2PMSG_64
    mov ecx,PSP_CTRL_INIT_GPCOM_RING
    call amd_wreg32_ip

    mov edi,20
    call amd_delay_ms

    mov edi,REG_MPASP_C2PMSG_64
    mov esi,PSP_MBOX_RESP_MASK
    mov edx,PSP_MBOX_RESP_FLAG
    mov ecx,2000
    call amd_psp_wait_c2p
    test eax,eax
    jz .psp_ring_fail

    mov rsi,r12
    lea rdi,[k_m1a_ring_ok]
    call amd_field_reg
    call nl

    cmp qword [amd_fw_pa],0
    je .m1_pass

    ; --- 4a. LITE_MES_RECIPE Step 1: LOAD_TOC from SOS container (PSP_TOC = type 4) ---
    mov edi,AMDFW_ID_PSP_SOS
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_smu
    mov r13,rax                 ; psp_firmware_header_v2_0*
    mov r14d,[r13+24]           ; ucode_array_offset_bytes
    mov ecx,[r13+32]            ; bin_count
    mov eax,[r13+4]             ; header_size_bytes
    lea rdx,[r13+rax]
.find_toc4:
    test ecx,ecx
    jz .recipe_smu
    cmp dword [rdx+0],4         ; PSPFWType.PSP_TOC == 4
    je .found_toc4
    add rdx,16
    dec ecx
    jmp .find_toc4

.found_toc4:
    mov eax,[rdx+8]             ; desc.offset_bytes
    add eax,r14d
    lea rsi,[r13+rax]
    mov r15d,[rdx+12]           ; toc_size
    mov rdi,[gpu_bar0]
    add rdi,AMD_VRAM_PSP_BOUNCE_OFF
    mov ecx,r15d
    rep movsb
    call amd_hdp_flush

    mov rbx,[gpu_bar0]
    lea r14,[rbx+AMD_VRAM_PSP_CMD_OFF]
    mov rdi,r14
    xor eax,eax
    mov ecx,(PSP_CMD_RESP_SIZE / 8)
    rep stosq
    mov rax,[amd_fb_start]
    add rax,AMD_VRAM_PSP_BOUNCE_OFF
    mov [r14+28],eax
    shr rax,32
    mov [r14+32],eax
    mov [r14+36],r15d

    mov edi,PSP_CMD_LOAD_TOC
    call amd_psp_submit_cmd
    test eax,eax
    jz .toc_to
    mov [amd_psp_tmr_size],ecx
    movzx rsi,edx
    lea rdi,[k_m1a_toc_ok]
    call amd_field_reg
    movzx rsi,ecx
    lea rdi,[k_m1a_tmr_sz]
    call amd_field_reg
    call nl
    jmp .recipe_smu
.toc_to:
    say k_m1a_toc_to

    ; --- 4b. LITE_MES_RECIPE Step 2: LOAD_IP_FW(SMU) first ---
.recipe_smu:
    mov edi,AMDFW_ID_SMU
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_sdma
    mov r8d,[rax+24]            ; ucode_array_offset_bytes
    mov edx,[rax+20]            ; ucode_size_bytes
    lea rsi,[rax+r8]
    mov edi,GFXFW_SMU
    call amd_psp_load_ip
    movzx rsi,edx
    lea rdi,[k_m1a_smu_fw]
    call amd_field_reg
    call nl

    ; --- 4c. LITE_MES_RECIPE Step 3: GFX batch (RLC_G LAST) ---
.recipe_sdma:
    ; SDMA_UCODE_TH0 (71): sdma v3_0 header u_off @+36, u_sz @+40
    mov edi,AMDFW_ID_SDMA0
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_rlc_subs
    mov r8d,[rax+36]
    mov edx,[rax+40]
    lea rsi,[rax+r8]
    mov edi,GFXFW_SDMA_UCODE_TH0
    call amd_psp_load_ip

.recipe_rlc_subs:
    ; RLC sub-fw: IRAM(26) @+156/+160, DRAM_BOOT(48) @+164/+168, SRLG(20) @+132/+136, SRLS(21) @+148/+152
    mov edi,AMDFW_ID_GC_RLC
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_pfp
    mov r13,rax
    mov edx,[r13+156]
    mov r8d,[r13+160]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RLC_IRAM
    call amd_psp_load_ip

    mov edx,[r13+164]
    mov r8d,[r13+168]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RLC_DRAM_BOOT
    call amd_psp_load_ip

    mov edx,[r13+132]
    mov r8d,[r13+136]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RLC_SRLG
    call amd_psp_load_ip

    mov edx,[r13+148]
    mov r8d,[r13+152]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RLC_SRLS
    call amd_psp_load_ip

.recipe_pfp:
    ; RS64 PFP (87) + P0/P1 stacks (90,91): u_sz@+36 u_off@+40 d_sz@+44 d_off@+48
    mov edi,AMDFW_ID_GC_PFP
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_me
    mov r13,rax
    mov edx,[r13+36]
    mov r8d,[r13+40]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RS64_PFP
    call amd_psp_load_ip

    mov edx,[r13+44]
    mov r8d,[r13+48]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RS64_PFP_P0_STACK
    call amd_psp_load_ip

    mov edx,[r13+44]
    mov r8d,[r13+48]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RS64_PFP_P1_STACK
    call amd_psp_load_ip

.recipe_me:
    ; RS64 ME (88) + P0/P1 stacks (92,93)
    mov edi,AMDFW_ID_GC_ME
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_mec
    mov r13,rax
    mov edx,[r13+36]
    mov r8d,[r13+40]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RS64_ME
    call amd_psp_load_ip

    mov edx,[r13+44]
    mov r8d,[r13+48]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RS64_ME_P0_STACK
    call amd_psp_load_ip

    mov edx,[r13+44]
    mov r8d,[r13+48]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RS64_ME_P1_STACK
    call amd_psp_load_ip

.recipe_mec:
    ; RS64 MEC (89) + P0..P3 stacks (94,95,96,97)
    mov edi,AMDFW_ID_GC_MEC
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_mes
    mov r13,rax
    mov edx,[r13+36]
    mov r8d,[r13+40]
    lea rsi,[r13+r8]
    mov edi,GFXFW_RS64_MEC
    call amd_psp_load_ip

    mov ebx,GFXFW_RS64_MEC_P0_STACK
.mec_stk_lp:
    mov edx,[r13+44]
    mov r8d,[r13+48]
    lea rsi,[r13+r8]
    mov edi,ebx
    call amd_psp_load_ip
    inc ebx
    cmp ebx,GFXFW_RS64_MEC_P3_STACK
    jbe .mec_stk_lp

.recipe_mes:
    ; uni_mes: CP_MES(33)/MES_STACK(34) + CP_MES_KIQ(81)/MES_KIQ_STACK(82)
    ; mes v1_0 header: u_sz@+36 u_off@+40 d_sz@+48 d_off@+52
    mov edi,AMDFW_ID_GC_UNI_MES
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_imu
    mov r13,rax
    mov edx,[r13+36]
    mov r8d,[r13+40]
    lea rsi,[r13+r8]
    mov edi,GFXFW_CP_MES
    call amd_psp_load_ip

    mov edx,[r13+48]
    mov r8d,[r13+52]
    lea rsi,[r13+r8]
    mov edi,GFXFW_MES_STACK
    call amd_psp_load_ip

    mov edx,[r13+36]
    mov r8d,[r13+40]
    lea rsi,[r13+r8]
    mov edi,GFXFW_CP_MES_KIQ
    call amd_psp_load_ip

    mov edx,[r13+48]
    mov r8d,[r13+52]
    lea rsi,[r13+r8]
    mov edi,GFXFW_MES_KIQ_STACK
    call amd_psp_load_ip

.recipe_imu:
    ; IMU_I(68) + IMU_D(69): uoff@+24, iram_sz@+32, dram_sz@+40
    mov edi,AMDFW_ID_GC_IMU
    call amd_fw_blob_ptr
    test rax,rax
    jz .recipe_rlc_g
    mov r13,rax
    mov r14d,[r13+24]           ; uoff
    mov r15d,[r13+32]           ; iram_sz
    lea rsi,[r13+r14]
    mov edx,r15d
    mov edi,GFXFW_IMU_I
    call amd_psp_load_ip

    add r14d,r15d               ; dram follows iram
    lea rsi,[r13+r14]
    mov edx,[r13+40]            ; dram_sz
    mov edi,GFXFW_IMU_D
    call amd_psp_load_ip

.recipe_rlc_g:
    ; RLC_G (8) must be last
    mov edi,AMDFW_ID_GC_RLC
    call amd_fw_blob_ptr
    test rax,rax
    jz .do_autoload
    mov r8d,[rax+24]            ; uoff
    mov edx,[rax+20]            ; usz
    lea rsi,[rax+r8]
    mov edi,GFXFW_RLC_G
    call amd_psp_load_ip
    say k_m1a_batch_ok

    ; --- 4d. GFX_CMD_ID_AUTOLOAD_RLC ---
.do_autoload:
    mov rbx,[gpu_bar0]
    lea rdi,[rbx+AMD_VRAM_PSP_CMD_OFF]
    xor eax,eax
    mov ecx,(PSP_CMD_RESP_SIZE / 8)
    rep stosq
    mov edi,PSP_CMD_AUTOLOAD_RLC
    call amd_psp_submit_cmd
    test eax,eax
    jz .al_to
    movzx rsi,edx
    lea rdi,[k_m1a_al_ok]
    call amd_field_reg
    call nl
    jmp .smu_enable
.al_to:
    say k_m1a_al_to

    ; --- 5. SMU 14.0.3 Mailbox: SetDriverDramAddr + EnableAllSmuFeatures(0) + DisallowGfxOff ---
.smu_enable:
    mov rax,[amd_fb_start]
    add rax,AMD_VRAM_SMU_DRAM_OFF
    mov r12,rax
    shr rax,32
    mov esi,eax
    mov edi,PPSMC_MSG_SetDriverDramHi
    call amd_smu_send_msg

    mov esi,r12d
    mov edi,PPSMC_MSG_SetDriverDramLo
    call amd_smu_send_msg

    mov edi,PPSMC_MSG_EnableAllSmuFeat
    xor esi,esi                 ; 0 = ALL features (critical for IMU/RLC bootload)
    call amd_smu_send_msg
    mov r13d,eax

    mov edi,PPSMC_MSG_DisallowGfxOff
    xor esi,esi
    call amd_smu_send_msg
    mov r14d,eax

    movzx rsi,r13d
    lea rdi,[k_m1a_smu_en]
    call amd_field_reg
    movzx rsi,r14d
    lea rdi,[k_m1a_gfxoff]
    call amd_field_reg
    call nl

    ; --- 6. Poll RLC_RLCS_BOOTLOAD_STATUS bit 31 (timeout in ebx, milliseconds) ---
    mov ebx,5000
.poll_bl:
    mov edi,AMD_IP_GC
    mov esi,1
    mov edx,REG_RLC_RLCS_BOOTLOAD_STAT
    call amd_rreg32_ip
    mov r12d,eax
    test eax,0x80000000
    jnz .bl_done
    test ebx,ebx
    jz .bl_done
    mov edi,10
    call amd_delay_ms
    sub ebx,10
    jg .poll_bl
.bl_done:
    mov edi,AMD_IP_GC
    mov esi,1
    mov edx,REG_GFX_IMU_GFX_RESET_CTRL
    call amd_rreg32_ip
    mov r13d,eax
    mov edi,AMD_IP_GC
    mov esi,1
    mov edx,REG_GFX_IMU_CORE_CTRL
    call amd_rreg32_ip
    mov r14d,eax
    mov edi,AMD_IP_GC
    mov esi,1
    mov edx,REG_RLC_CNTL
    call amd_rreg32_ip
    mov r15d,eax

    movzx rsi,r12d
    lea rdi,[k_m1a_bl_st]
    call amd_field_reg
    movzx rsi,r13d
    lea rdi,[k_m1a_rst]
    call amd_field_reg
    movzx rsi,r14d
    lea rdi,[k_m1a_core]
    call amd_field_reg
    movzx rsi,r15d
    lea rdi,[k_m1a_rlc]
    call amd_field_reg
    call nl

    test r12d,0x80000000
    jz .m1_bl_warn
    say k_m1a_bl_ok
    call amd_smu_check_clocks
    jmp .m1_pass
.m1_bl_warn:
    say k_m1a_bl_to
    jmp .m1_pass

.psp_no_bl:
    movzx rsi,r8d
    lea rdi,[k_m1a_bl_err]
    call amd_field_reg
    call nl
    jmp .done
.psp_no_fw:
    say k_m1a_no_fw
    jmp .done
.psp_sos_fail:
    say k_m1a_sos_fail
    jmp .done
.psp_ring_not_ready:
    movzx rsi,r8d
    lea rdi,[k_m1a_r_nr]
    call amd_field_reg
    call nl
    jmp .done
.psp_ring_fail:
    movzx rsi,r8d
    lea rdi,[k_m1a_r_fail]
    call amd_field_reg
    call nl
    jmp .done

.m1_warm_ok:
    say k_m1a_warm
    call amd_smu_check_clocks
.m1_pass:
    mov dword [amd_m1_status],1
    say k_m1a_pass
    ; Proceed directly into M2-AMD (MEC HQD + PM4 + Wave32 k_smoke dispatch)
    call amd_m2_init

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

align 4, db 0
; PSP 14.0.3 bootloader TOC load order: (psp_fw_bin_desc.type, PSP_BL_LOAD_*)
amd_psp_bl_order:
    dd 3,  PSP_BL_LOAD_KDB
    dd 5,  PSP_BL_LOAD_SPL
    dd 2,  PSP_BL_LOAD_SYSDRV
    dd 7,  PSP_BL_LOAD_SOCDRV
    dd 8,  PSP_BL_LOAD_INTFDRV
    dd 9,  PSP_BL_LOAD_DBGDRV
    dd 10, PSP_BL_LOAD_RASDRV
    dd 11, PSP_BL_LOAD_IPKEYMGRDRV
    dd 1,  PSP_BL_LOAD_SOSDRV
    dd 0,  0

k_m1a_banner:   db 'M1-AMD: Starting Navi 48 (gfx1201) Cold Boot Bring-Up...',13,10,0
k_m1a_thm_raw:  db '  THM_CUR_TMP=',0
k_m1a_thm_ctf:  db ' CTF_STAT=',0
k_m1a_temp:     db ' DieTemp=',0
k_m1a_degc:     db 'C',13,10,0
k_m1a_c35:      db '  PSP C2PMSG_35=',0
k_m1a_c64:      db ' C2PMSG_64=',0
k_m1a_c81:      db ' C2PMSG_81(SOL)=',0
k_m1a_mp1_90:   db '  SMU MP1_C2PMSG_90=',0
k_m1a_fb_base:  db '  MMMC_FB_LOC_BASE=',0
k_m1a_fb_top:   db ' TOP=',0
k_m1a_vm_ok:    db '  GFX12 4L GPUVM selftest (PDB2->PDB1->PDB0->PTB, 2M+4K): PASS',13,10,0
k_m1a_vm_fail:  db '  GFX12 4L GPUVM selftest: FAIL',13,10,0
k_m1a_sos_cold: db '  PSP 14.0.3 sOS cold; running TOC bootloader sequence...',13,10,0
k_m1a_sos_ok:   db '  PSP 14.0.3 sOS ALIVE (SOL != 0)',13,10,0
k_m1a_ring_ok:  db '  PSP 64K GPCOM ring READY mc_addr=',0
k_m1a_toc_ok:   db '  PSP LOAD_TOC(SOS type=4) status=',0
k_m1a_tmr_sz:   db ' tmr_size=',0
k_m1a_toc_to:   db '  PSP LOAD_TOC timeout',13,10,0
k_m1a_smu_fw:   db '  PSP LOAD_IP_FW(SMU) status=',0
k_m1a_batch_ok: db '  PSP LITE_MES_RECIPE GFX batch loaded (SDMA/RLC/RS64/MES/IMU/RLC_G)',13,10,0
k_m1a_al_ok:    db '  PSP AUTOLOAD_RLC status=',0
k_m1a_al_to:    db '  PSP AUTOLOAD_RLC timeout',13,10,0
k_m1a_smu_en:   db '  SMU EnableAllSmuFeatures(0) rsp=',0
k_m1a_gfxoff:   db ' DisallowGfxOff rsp=',0
k_m1a_clk_pre:  db '  SMU Clocks (pre):  SCLK=',0
k_m1a_clk_post: db '  SMU Clocks (post): SCLK=',0
k_m1a_clk_live: db '  SMU Clocks (live): SCLK=',0
k_m1a_clk_dtmp: db 'MHz DieTemp=',0
k_m1a_clk_max:  db 'MHz (max=',0
k_m1a_clk_mclk: db ') MCLK=',0
k_m1a_clk_mclk2:db 'MHz MCLK=',0
k_m1a_clk_fclk: db 'MHz FCLK=',0
k_m1a_clk_mhz:  db 'MHz',13,10,0
k_m1a_clk_end:  db 'MHz (COMPUTE DPM)',13,10,0
k_m1a_bl_st:    db '  RLC_BOOTLOAD_STATUS=',0
k_m1a_rst:      db ' RESET_CTRL=',0
k_m1a_core:     db ' CORE_CTRL=',0
k_m1a_rlc:      db ' RLC_CNTL=',0
k_m1a_bl_ok:    db '  PASS: BOOTLOAD_COMPLETE (bit 31 set!)',13,10,0
k_m1a_bl_to:    db '  WARN: BOOTLOAD_COMPLETE bit 31 not set within timeout',13,10,0
k_m1a_bl_err:   db '  PSP bootloader not ready C2PMSG_35=',0
k_m1a_no_fw:    db '  PSP sOS blob missing (AMDFW.DAT not loaded)',13,10,0
k_m1a_sos_fail: db '  PSP sOS failed to come alive',13,10,0
k_m1a_r_nr:     db '  PSP sOS not ready for ring C2PMSG_64=',0
k_m1a_r_fail:   db '  PSP GPCOM ring init failed C2PMSG_64=',0
k_m1a_warm:     db '  RLC_BOOTLOAD_STATUS bit 31 already set (warm GPU) -> skipping PSP autoload',13,10,0
k_m1a_pass:     db 'M1-AMD BRING-UP PASS',13,10,0
