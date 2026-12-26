# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the legacy TP8 host dispatch without linking a device runtime."""

import platform
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parents[2] / "engines/muse_spark"


@pytest.mark.parametrize("coll", [0, 1], ids=["one_hop", "32wg"])
def test_post_expert_before_tail(tmp_path, coll):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        pytest.skip("requires Linux x86-64")
    for tool in ("nasm", "ld"):
        if not shutil.which(tool):
            pytest.skip(f"requires {tool}")
    main = (ENGINE / "muse_main.asm").read_text()
    ws = main[main.index("struc MuseGpuWs") :]
    block = main[main.index(".b8_exp_ar_go:") : main.index(".b8_tap_chk:")]
    source = tmp_path / "dispatch.asm"
    source.write_text(
        'bits 64\n%include "muse_consts.inc"\n'
        + re.search(r"^%define MUSE_B8 .*$", main, re.MULTILINE)[0]
        + "\n"
        + ws[: ws.index("endstruc")]
        + "endstruc\n"
        + """
section .data
g_n_gpus: dd 8
g_use_coll_32wg: dd COLL
g_draft_len: dd MUSE_B8
g_use_dense_mega: dd 0
g_use_pipe: dd 0
section .bss
layer: resb MuseLayer_size
ws: resb MuseGpuWs_size
next_gpu: resd 1
tails: resd 1
section .text
global _start
_start:
    mov rax, [rsp+16]
    cmp byte [rax], '1'
    sete byte [g_use_dense_mega]
    sub rsp, 96
    xor r14d, r14d
"""
        + block
        + """
    cmp dword [tails], 1
    jne fail
    xor edi, edi
    jmp finish
m_dispatch_lamport_moe_finalize_all:
    ret
m_get_ws:
    lea rax, [ws]
    ret
st_get_layer:
    lea rax, [layer]
    ret
m_dispatch_bf16_gemm_sk_m_gpu:
    cmp edi, [next_gpu]
    jne fail
    cmp r8d, MS_POST_EXP_PER_GPU
    jne fail
    cmp r9d, MS_MOE_HIDDEN
    jne fail
    inc dword [next_gpu]
    ret
m_dispatch_lamport_ag_postffn_tail_all:
    cmp dword [next_gpu], 8
    jne fail
    inc dword [tails]
    ret
fail:
    mov edi, 1
finish:
    mov eax, 60
    syscall
"""
    )
    obj, exe = tmp_path / "dispatch.o", tmp_path / "dispatch"
    subprocess.run(["nasm", "-f", "elf64", f"-DCOLL={coll}", "-I.", source, "-o", obj], cwd=ENGINE, check=True)
    subprocess.run(["ld", "-z", "noexecstack", "-o", exe, obj], check=True)
    for flag in ("0", "1"):
        result = subprocess.run([exe, flag], timeout=3)  # noqa: PLW1510
        assert result.returncode == 0, f"incomplete post-expert dispatch with dense-mega={flag}"
