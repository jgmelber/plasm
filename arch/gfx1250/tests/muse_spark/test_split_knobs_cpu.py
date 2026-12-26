# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU unit tests for TP4 split-count knobs (PLASM_DF_SPLITS, PLASM_SWA_SPLITS)."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
MUSE_DIR = REPO_ROOT / "arch/gfx1250/engines/muse_spark"
MUSE_MAIN = MUSE_DIR / "muse_main.asm"
BATCH_ASM = MUSE_DIR / "serving/muse_batch_816b.asm"

HARNESS_C = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint32_t u32;

extern u32 cb_df_splits;
extern u32 cb_swa_splits;
extern void split_knobs_env(char **envp);
extern u32 eval_swa_splits(u32 M, u32 n_tiles, u32 eff_len, u32 is_full);
extern u32 eval_df_splits(u32 c_draft);

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "env") == 0) {
        split_knobs_env(argv + 2);
        printf("OK %u %u\n", cb_df_splits, cb_swa_splits);
        return 0;
    }

    /* 1. Default stock behavior (both knobs 0). */
    cb_df_splits = 0;
    cb_swa_splits = 0;
    assert(eval_swa_splits(8, 1, 2048, 0) == 16);
    assert(eval_swa_splits(8, 1, 1536, 0) == 16);
    assert(eval_swa_splits(8, 1, 1024, 0) == 4);
    assert(eval_swa_splits(8, 2, 2048, 0) == 4);
    assert(eval_swa_splits(8, 1, 16384, 1) == 64);
    assert(eval_df_splits(1) == 8);
    assert(eval_df_splits(4) == 8);
    assert(eval_df_splits(5) == 8);
    assert(eval_df_splits(16) == 8);
    assert(eval_df_splits(17) == 4);

    /* 2. PLASM_SWA_SPLITS=33 (non-power-of-two preserved, clamped by 12288/M). */
    cb_swa_splits = 33;
    assert(eval_swa_splits(8, 1, 2048, 0) == 33);
    assert(eval_swa_splits(8, 1, 1536, 0) == 33);
    assert(eval_swa_splits(372, 1, 2048, 0) == 33);   /* 12288 / 372 = 33 */
    assert(eval_swa_splits(373, 1, 2048, 0) == 32);   /* 12288 / 373 = 32 */
    assert(eval_swa_splits(512, 1, 2048, 0) == 24);   /* 12288 / 512 = 24 */
    assert(eval_swa_splits(1024, 1, 2048, 0) == 12);  /* 12288 / 1024 = 12 */
    assert(eval_swa_splits(4096, 1, 2048, 0) == 3);   /* 12288 / 4096 = 3 */
    /* Ignored for full attention, multi-tile, or eff_len < 1536. */
    assert(eval_swa_splits(8, 1, 2048, 1) == 16);
    assert(eval_swa_splits(8, 1, 16384, 1) == 64);
    assert(eval_swa_splits(8, 2, 2048, 0) == 4);
    assert(eval_swa_splits(8, 1, 1535, 0) == 4);

    /* 3. PLASM_SWA_SPLITS=22 and 32. */
    cb_swa_splits = 22;
    assert(eval_swa_splits(8, 1, 2048, 0) == 22);
    cb_swa_splits = 32;
    assert(eval_swa_splits(8, 1, 2048, 0) == 32);

    /* 4. PLASM_DF_SPLITS=32 (applies only for c_draft <= 4). */
    cb_df_splits = 32;
    assert(eval_df_splits(1) == 32);
    assert(eval_df_splits(4) == 32);
    assert(eval_df_splits(5) == 8);
    assert(eval_df_splits(16) == 8);
    assert(eval_df_splits(17) == 4);

    cb_df_splits = 16;
    assert(eval_df_splits(2) == 16);

    printf("SPLIT_KNOBS_CPU_PASS\n");
    return 0;
}
"""


def _extract_env_asm() -> str:
    text = MUSE_MAIN.read_text()
    start = text.index(
        "%ifdef MS_SPX_TP4\n; ============================================================================\n; split_knobs_env"
    )
    end = text.index("\n%endif\n", start) + len("\n%endif\n")
    return text[start:end]


def _extract_swa_logic() -> str:
    text = BATCH_ASM.read_text()
    start = text.index("    ; base_wgs = n_tiles * MS_KV_PER_GPU (4) -> r8d\n")
    end = text.index("    jmp     .gqa_fp8_ns_ok\n%else", start)
    body = text[start:end]
    return f"""
global eval_swa_splits
eval_swa_splits:
    ; edi=M, esi=n_tiles, edx=eff_len, ecx=is_full -> eax=n_splits
    push r13
    sub rsp, 24
    mov [rsp + 8], edi
    mov [rsp + 12], esi
    mov eax, edx
{body}
.gqa_fp8_ns_ok:
    mov eax, r13d
    add rsp, 24
    pop r13
    ret
"""


def _extract_df_logic() -> str:
    text = BATCH_ASM.read_text()
    start = text.index("    ; Under TP4: WMMA Split-KV n_splits=8 for c<=16, 4 for c=17..64\n")
    end = text.index("%else\n    cmp     dword [rsp + 12], 4\n    jb      .df_gqa_small", start)
    body = text[start:end]
    return f"""
global eval_df_splits
eval_df_splits:
    ; edi=c_draft -> eax=n_splits
    push r12
    sub rsp, 24
    mov [rsp + 12], edi
{body}
.df_sp_ok:
    mov eax, r12d
    add rsp, 24
    pop r12
    ret
"""


@pytest.fixture(scope="module")
def split_knobs_bin():
    nasm = shutil.which("nasm")
    gcc = shutil.which("gcc")
    if not nasm or not gcc:
        pytest.skip("nasm and gcc required")
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        asm_path = td / "split_knobs_harness.asm"
        obj_path = td / "split_knobs_harness.o"
        c_path = td / "split_knobs_harness.c"
        bin_path = td / "split_knobs_harness"

        asm_src = (
            "bits 64\ndefault rel\n%define SYS_exit 60\n"
            + _extract_env_asm()
            + "\nsection .text\n"
            + _extract_swa_logic()
            + _extract_df_logic()
            + "\nsection .note.GNU-stack noalloc noexec nowrite progbits\n"
        )
        asm_path.write_text(asm_src)
        c_path.write_text(HARNESS_C)

        subprocess.run(
            [
                nasm,
                "-f",
                "elf64",
                "-Wall",
                "-Werror",
                "-w-unknown-warning",
                "-w-reloc-rel",
                "-w-reloc-abs",
                "-DMS_SPX_TP4",
                str(asm_path),
                "-o",
                str(obj_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                gcc,
                "-O2",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-no-pie",
                "-Wl,-z,noexecstack",
                str(c_path),
                str(obj_path),
                "-o",
                str(bin_path),
            ],
            check=True,
        )
        yield bin_path


def test_split_knobs_selection(split_knobs_bin):
    res = subprocess.run([str(split_knobs_bin)], capture_output=True, text=True)  # noqa: PLW1510
    assert res.returncode == 0, f"rc={res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}"
    assert "SPLIT_KNOBS_CPU_PASS" in res.stdout


@pytest.mark.parametrize(
    "args,expected_rc,expected_pair",
    [
        ([], 0, (0, 0)),
        (["PLASM_DF_SPLITS=0"], 0, (0, 0)),
        (["PLASM_DF_SPLITS=8"], 0, (8, 0)),
        (["PLASM_DF_SPLITS=16"], 0, (16, 0)),
        (["PLASM_DF_SPLITS=32"], 0, (32, 0)),
        (["PLASM_SWA_SPLITS=0"], 0, (0, 0)),
        (["PLASM_SWA_SPLITS=16"], 0, (0, 16)),
        (["PLASM_SWA_SPLITS=22"], 0, (0, 22)),
        (["PLASM_SWA_SPLITS=32"], 0, (0, 32)),
        (["PLASM_SWA_SPLITS=33"], 0, (0, 33)),
        (["OTHER=1", "PLASM_DF_SPLITS=32", "PLASM_SWA_SPLITS=33"], 0, (32, 33)),
        (["PLASM_DF_SPLITS="], 64, None),
        (["PLASM_DF_SPLITS=00"], 64, None),
        (["PLASM_DF_SPLITS=08"], 64, None),
        (["PLASM_DF_SPLITS=4"], 64, None),
        (["PLASM_DF_SPLITS=64"], 64, None),
        (["PLASM_DF_SPLITS=8", "PLASM_DF_SPLITS=32"], 64, None),
        (["PLASM_SWA_SPLITS="], 64, None),
        (["PLASM_SWA_SPLITS=00"], 64, None),
        (["PLASM_SWA_SPLITS=033"], 64, None),
        (["PLASM_SWA_SPLITS=24"], 64, None),
        (["PLASM_SWA_SPLITS=34"], 64, None),
        (["PLASM_SWA_SPLITS=16", "PLASM_SWA_SPLITS=33"], 64, None),
    ],
)
def test_split_knobs_env_parser(split_knobs_bin, args, expected_rc, expected_pair):
    res = subprocess.run([str(split_knobs_bin), "env", *args], capture_output=True, text=True)  # noqa: PLW1510
    assert res.returncode == expected_rc, f"rc={res.returncode} stdout={res.stdout!r} stderr={res.stderr!r}"
    if expected_pair is not None:
        assert res.stdout.strip() == f"OK {expected_pair[0]} {expected_pair[1]}"
