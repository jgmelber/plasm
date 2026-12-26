# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run the serving prefill metadata loop on CPU with a ring-tracking stub."""

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = ROOT / "arch/gfx1250/engines/muse_spark/serving/muse_serve_816b.asm"

PRELUDE = """
bits 64
default rel
%include "serving_consts.inc"
%include "scheduler_consts.inc"
section .bss
global sv_cb_df_ctx_meta, sv_cb_df_ctx_idx, record
sv_cb_df_ctx_meta: resq 4096
sv_cb_df_ctx_idx:  resd 4096
record:            resd 4
g_dflash2_dir:     resq 1
req:               resb SchedReq_size
section .text
sv_df_ring_on_write:
    inc dword [record]
    mov [record+4], edi
    mov [record+8], esi
    mov [record+12], edx
    ret

global append_rows
append_rows:
    push rbp
    push r13
    sub rsp, 40
    lea rbp, [req]
    mov r13d, edi
    mov [rbp + SchedReq.prefill_done], esi
    mov [rsp+20], edx
    mov [rsp+24], ecx
    mov [rsp+8], r8d
    mov [g_dflash2_dir], r9
"""
END = """
.pf_chk_final:
    mov eax, [rsp+8]
    add rsp, 40
    pop r13
    pop rbp
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
"""


def test_draft_context_ring(tmp_path):
    src = SOURCE.read_text()
    start = src.index("; --- 5a. Prefill request ---", src.index("sv_cb_run_engine:"))
    stop = src.index("\n.pf_chk_final:", start)
    (tmp_path / "loop.asm").write_text(PRELUDE + src[start:stop] + END)
    subprocess.run(
        [
            "nasm",
            "-DMS_SPX_TP4",
            "-felf64",
            "-w-reloc-rel",
            "-w-reloc-abs",
            "-I" + str(ROOT / "serving") + "/",
            "loop.asm",
            "-o",
            "loop.o",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Werror", "-O2", "-no-pie", HERE / "draft_ring_cpu.c", "loop.o", "-o", "check"],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([tmp_path / "check"], cwd=tmp_path, check=True)
