# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU unit tests for PLASM_MAX_RUN (sched_max_run) active-request cap."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SERVING_DIR = REPO_ROOT / "serving"
MUSE_MAIN = REPO_ROOT / "arch/gfx1250/engines/muse_spark/muse_main.asm"

HARNESS_C = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef uint32_t u32;
typedef uint64_t u64;

enum {
    REQ_STATE_FREE = 0,
    REQ_STATE_WAITING = 1,
    REQ_STATE_PREFILLING = 2,
    REQ_STATE_DECODING = 3,
    REQ_STATE_FINISHED = 4,
    MAX_REQS = 64,
    MAX_PAGES_REQ = 256,
    POOL_PAGES = 4096,
};

typedef struct {
    u32 *free_stack;
    uint16_t *ref_cnt;
    u32 num_pages;
    u32 free_top;
    u32 alloc_count;
    u32 _pad;
} KvPool;
_Static_assert(sizeof(KvPool) == 32, "KvPool size");

typedef struct {
    u64 req_id;
    u32 state, slot_idx, prompt_len, prefill_done, seq_len, max_new_toks;
    u32 gen_toks, draft_b, radix_tail_node, radix_hit_pages, n_pages_alloc;
    u32 pending_toks, last_tok_start, flags;
    u32 *tok_buf_ptr;
    u64 admit_step;
    u32 draft_toks[8];
    u32 committed_pages;
    u32 _pad[3];
} SchedReq;
_Static_assert(sizeof(SchedReq) == 128, "SchedReq size");

typedef struct {
    SchedReq *reqs;
    u32 *bt_full;
    u32 *bt_swa;
    KvPool *full_pool;
    KvPool *swa_pool;
    void *radix;
    u32 max_reqs;
    u32 max_pages_req;
    u32 token_budget;
    u32 default_draft_b;
} SchedConfig;
_Static_assert(sizeof(SchedConfig) == 64, "SchedConfig size");

typedef struct {
    u32 M_total, M_pad16, n_decode_reqs, n_prefill_reqs;
    u32 n_decode_toks, n_prefill_toks, n_lmhead_toks, n_attn_tiles;
    u32 preempted_count, _pad0;
    u64 *tok_meta_ptr;
    u32 *attn_tiles_ptr;
    u32 *q_offsets_ptr;
    u32 *seq_lens_ptr;
    u32 req_slots[128];
    u32 req_tok_start[128];
    u32 req_tok_count[128];
} SchedBatch;

typedef struct {
    SchedReq *reqs;
    u32 *bt_full;
    u32 *bt_swa;
    KvPool *full_pool;
    KvPool *swa_pool;
    void *radix;
    u32 max_reqs, max_pages_req, token_budget, default_draft_b;
    u32 n_active, n_waiting, n_finished_total, n_preemptions;
    u64 step_counter, stat_radix_hits, stat_prefill_toks, stat_decode_toks;
    u64 stat_swa_evicted, stat_radix_commits;
} Scheduler;

extern u32 sched_max_run;
extern void maxrun_env(char **envp);
extern void kv_pool_init(KvPool *p, u32 num_pages, void *arena_mem);
extern int sched_init(Scheduler *s, const SchedConfig *cfg);
extern int sched_submit_req(Scheduler *s, u64 req_id, const u32 *tok_buf, u32 prompt_len, u32 max_new_toks, u32 draft_b);
extern int sched_build_batch(Scheduler *s, SchedBatch *b);
extern int sched_step_complete(Scheduler *s, u32 slot_idx, u32 accepted_len, u32 hit_eos);
extern void sched_reap_finished(Scheduler *s, u32 slot_idx);
extern void sched_cancel_req(Scheduler *s, u32 slot_idx);

static uint8_t full_arena[POOL_PAGES * 6 + 64];
static uint8_t swa_arena[POOL_PAGES * 6 + 64];
static KvPool full_pool, swa_pool;
static SchedReq reqs[MAX_REQS];
static u32 bt_full[MAX_REQS * MAX_PAGES_REQ];
static u32 bt_swa[MAX_REQS * MAX_PAGES_REQ];
static u64 tok_meta[4096];
static u32 attn_tiles[576 * 4];
static u32 dummy_toks[16][2048];
static Scheduler sched;
static SchedBatch batch;

static void reset_env(u32 cap) {
    memset(&sched, 0, sizeof(sched));
    memset(&batch, 0, sizeof(batch));
    kv_pool_init(&full_pool, POOL_PAGES, full_arena);
    kv_pool_init(&swa_pool, POOL_PAGES, swa_arena);
    SchedConfig cfg = {
        .reqs = reqs,
        .bt_full = bt_full,
        .bt_swa = bt_swa,
        .full_pool = &full_pool,
        .swa_pool = &swa_pool,
        .radix = NULL,
        .max_reqs = MAX_REQS,
        .max_pages_req = MAX_PAGES_REQ,
        .token_budget = 4096,
        .default_draft_b = 8,
    };
    assert(sched_init(&sched, &cfg) == 0);
    batch.tok_meta_ptr = tok_meta;
    batch.attn_tiles_ptr = attn_tiles;
    sched_max_run = cap;
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 2048; j++)
            dummy_toks[i][j] = (u32)(1000 + i * 100 + j);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "env") == 0) {
        maxrun_env(argv + 2);
        printf("OK %u\n", sched_max_run);
        return 0;
    }

    /* 1. sched_max_run = 0 (stock uncapped): all 4 admitted simultaneously */
    reset_env(0);
    for (int i = 0; i < 4; i++)
        assert(sched_submit_req(&sched, (u64)(100 + i), dummy_toks[i], 256, 4, 1) == i);
    assert(sched_build_batch(&sched, &batch) > 0);
    assert(sched.n_active == 4 && sched.n_waiting == 0);
    assert(batch.n_prefill_reqs == 4 && batch.n_decode_reqs == 0);

    /* 2. sched_max_run = 1: strict serialization, zero mixed steps, FIFO across slot reuse */
    reset_env(1);
    int s0 = sched_submit_req(&sched, 10, dummy_toks[0], 256, 3, 1);
    int s1 = sched_submit_req(&sched, 20, dummy_toks[1], 256, 3, 1);
    int s2 = sched_submit_req(&sched, 30, dummy_toks[2], 256, 3, 1);
    assert(s0 == 0 && s1 == 1 && s2 == 2);

    u64 order[8];
    int n_ord = 0;
    int submitted_late = 0;
    for (int step = 0; step < 50; step++) {
        int m = sched_build_batch(&sched, &batch);
        if (m == 0) break;
        assert(sched.n_active <= 1);
        assert((batch.n_decode_reqs + batch.n_prefill_reqs) == 1);
        assert(!(batch.n_decode_reqs > 0 && batch.n_prefill_reqs > 0));
        u32 slot = batch.req_slots[0];
        if (batch.n_prefill_reqs == 1) {
            order[n_ord++] = reqs[slot].req_id;
        }
        int st = sched_step_complete(&sched, slot, 1, 0);
        if (st == REQ_STATE_FINISHED) {
            sched_reap_finished(&sched, slot);
            /* Immediately submit a NEWER req into slot 0 while slots 1 & 2 wait!
             * Strict FIFO must still admit req_id=20 (slot 1) and 30 (slot 2) BEFORE req_id=40 (slot 0). */
            if (!submitted_late) {
                int s_late = sched_submit_req(&sched, 40, dummy_toks[3], 256, 2, 1);
                assert(s_late == 0);
                submitted_late = 1;
            }
        }
    }
    assert(n_ord == 4);
    assert(order[0] == 10 && order[1] == 20 && order[2] == 30 && order[3] == 40);
    assert(sched.n_active == 0 && sched.n_waiting == 0);

    /* 3. sched_max_run = 2 with cancel: admitting 2, cancelling 1 immediately admits req_id=30 */
    reset_env(2);
    assert(sched_submit_req(&sched, 10, dummy_toks[0], 512, 4, 1) == 0);
    assert(sched_submit_req(&sched, 20, dummy_toks[1], 512, 4, 1) == 1);
    assert(sched_submit_req(&sched, 30, dummy_toks[2], 512, 4, 1) == 2);
    assert(sched_submit_req(&sched, 40, dummy_toks[3], 512, 4, 1) == 3);
    assert(sched_build_batch(&sched, &batch) > 0);
    assert(sched.n_active == 2 && sched.n_waiting == 2);
    assert(reqs[0].state == REQ_STATE_PREFILLING && reqs[1].state == REQ_STATE_PREFILLING);
    assert(reqs[2].state == REQ_STATE_WAITING && reqs[3].state == REQ_STATE_WAITING);
    assert(sched_step_complete(&sched, 0, 1, 0) == REQ_STATE_DECODING);
    assert(sched_step_complete(&sched, 1, 1, 0) == REQ_STATE_DECODING);
    sched_cancel_req(&sched, 0);
    assert(sched.n_active == 1 && sched.n_waiting == 2);
    assert(sched_build_batch(&sched, &batch) > 0);
    assert(sched.n_active == 2 && sched.n_waiting == 1);
    assert(reqs[2].state == REQ_STATE_PREFILLING && reqs[3].state == REQ_STATE_WAITING);

    printf("MAX_RUN_CPU_PASS\n");
    return 0;
}
"""


def _extract_maxrun_env() -> str:
    text = MUSE_MAIN.read_text()
    start = text.index("extern sched_max_run\n")
    end = text.index(
        "\n; ============================================================================\n; _start", start
    )
    return (
        "bits 64\n"
        "default rel\n"
        "%define SYS_exit 60\n" + text[start:end] + "\nsection .note.GNU-stack noalloc noexec nowrite progbits\n"
    )


@pytest.fixture(scope="module")
def max_run_bin():
    nasm = shutil.which("nasm")
    gcc = shutil.which("gcc")
    if not nasm or not gcc:
        pytest.skip("nasm and gcc required")
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        objs = []
        for name in ("paged_kv", "radix_tree", "scheduler"):
            obj = td / f"{name}.o"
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
                    f"-I{SERVING_DIR}/",
                    f"-I{REPO_ROOT / 'toolchain/isa'}/",
                    f"-I{REPO_ROOT / 'tools/prof'}/",
                    str(SERVING_DIR / f"{name}.asm"),
                    "-o",
                    str(obj),
                ],
                check=True,
            )
            objs.append(str(obj))
        env_asm = td / "maxrun_env.asm"
        env_obj = td / "maxrun_env.o"
        env_asm.write_text(_extract_maxrun_env())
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
                str(env_asm),
                "-o",
                str(env_obj),
            ],
            check=True,
        )
        objs.append(str(env_obj))
        c_path = td / "test_max_run.c"
        bin_path = td / "test_max_run"
        c_path.write_text(HARNESS_C)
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
                *objs,
                "-o",
                str(bin_path),
            ],
            check=True,
        )
        yield bin_path


def test_max_run_cap_and_fifo(max_run_bin):
    res = subprocess.run([str(max_run_bin)], capture_output=True, text=True)  # noqa: PLW1510
    assert res.returncode == 0, f"rc={res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}"
    assert "MAX_RUN_CPU_PASS" in res.stdout


@pytest.mark.parametrize(
    "args,expected_rc,expected_val",
    [
        ([], 0, 0),
        (["PLASM_MAX_RUN=0"], 0, 0),
        (["PLASM_MAX_RUN=1"], 0, 1),
        (["OTHER=foo", "PLASM_MAX_RUN=2"], 0, 2),
        (["PLASM_MAX_RUN=64"], 0, 64),
        (["PLASM_MAX_RUN="], 64, None),
        (["PLASM_MAX_RUN=00"], 64, None),
        (["PLASM_MAX_RUN=01"], 64, None),
        (["PLASM_MAX_RUN=65"], 64, None),
        (["PLASM_MAX_RUN=-1"], 64, None),
        (["PLASM_MAX_RUN=abc"], 64, None),
        (["PLASM_MAX_RUN=1", "PLASM_MAX_RUN=1"], 64, None),
        (["PLASM_MAX_RUN=0", "PLASM_MAX_RUN=2"], 64, None),
    ],
)
def test_max_run_env_parser(max_run_bin, args, expected_rc, expected_val):
    res = subprocess.run([str(max_run_bin), "env", *args], capture_output=True, text=True)  # noqa: PLW1510
    assert res.returncode == expected_rc, f"rc={res.returncode} stdout={res.stdout!r} stderr={res.stderr!r}"
    if expected_val is not None:
        assert res.stdout.strip() == f"OK {expected_val}"
