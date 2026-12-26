# Flash routed MoE: persistent GU and DN kernels

`k_dsv41_moe_gu_ksp` and `k_dsv41_moe_dn_ksp` are persistent W4A8 kernels for the routed experts of the TP4 decode step: MXFP8 activations, MXFP4 weights, FP32 accumulation. They read the task list the router writes (`Dsv41MoeTask` in `kernels/dsv41_moe_abi.h`) and use the same kernarg structs as the tile kernels `k_dsv41_moe_gu_w4a8_tile` and `k_dsv41_moe_dn_w4a8_k640_tile`.

The server does not load them yet. Integration needs an env flag, a loader pack for the layouts below and planner grids (see Open items).

## Build and check

Run from this directory. LLVM (`LLVM_BIN`, default `/opt/rocm/llvm/bin`) and NASM are needed; no GPU.

```sh
make -f Ksp.mk ksp          # build/k_dsv41_moe_gu_ksp.bin, build/k_dsv41_moe_dn_ksp.bin
make -f Ksp.mk ksp-check    # regenerate kernels/k_*_ksp.s from the generators and compare
```

`host/Makefile` `deps` (`make blobs`) runs the first target. The committed `kernels/k_dsv41_moe_{gu,dn}_ksp.s` are generator output (`kernels/gen_dsv41_moe_{gu,dn}_ksp.py`); edit the generator and regenerate. `co2plasm.py --verify` turns each linked code object into the plasm blob.

| Kernel | Grid | Workgroup | LDS | VGPRs | Kernarg |
|---|---:|---:|---:|---:|---:|
| k_dsv41_moe_gu_ksp | 256 | 128 (4 waves) | 259072 B | 512 | 112 B `Dsv41MoeGuArgs` |
| k_dsv41_moe_dn_ksp | 256 | 128 (4 waves) | 261120 B | 256 | 176 B `Dsv41MoeDnArgs` |

The grid is a generator parameter (`G=`). Both kernels exit without writes when the task count is 0 or 0xFFFFFFFF, and they read the count through `n_tasks_ptr` when it is nonzero.

## Inputs and outputs

GU uses these `Dsv41MoeGuArgs` fields: `x_fp8`, `x_scale`, `w1_fp4` (the packed weights below), `task_list`, `out_mid_fp8`, `out_mid_scale`, `n_tasks`, `flags` and `n_tasks_ptr`. It ignores `w1_scale`, `w3_fp4`, `w3_scale`, `H`, `I_local` and the strides; the shapes and strides are compile-time constants.
- X is [M, 5120] MXFP8. The kernel gathers each task row through `tok_indices` and skips rows at or past `n_toks`. There is no separate gather pass.
- mid row `slot*16 + r` holds 640 FP8 codes plus 20 UE8M0 scales:
  `y = bf16(silu(min(g, 10)) * clamp(u, -10, 10) * tok_weights[r])`, then MXFP8 over blocks of 32.
- Rows at or past `n_toks` are written as zeros. Flag bit 0 (K640) also zeroes columns 576..639 and writes scale 127 to bytes 18 and 19.

DN uses these `Dsv41MoeDnArgs` fields: `mid_fp8`, `mid_scale`, `w2_fp4` (the packed weights below), `task_list`, `out_ptr`, `n_tasks` and `n_tasks_ptr`. It ignores `w2_scale`, the shape and stride fields, `out_mode` and the push fields.
- It reads mid exactly as GU writes it (K 576 padded to 640).
- It adds into `out[tok, col]` with FP32 atomics at device scope. This is `DSV41_MOE_DN_OUT_ATOMIC_F32`, whatever `out_mode` says, and is the engine's path for M > 16.
- The output must be zeroed before the launch.
- Mode 3 (the fused Lamport push, used for M <= 16) is not implemented. Keep the tile DN for it.

## Weight layouts

Both kernels take one array per layer: [E] experts of units of 2176 bytes. A unit is 32 weight rows by 128 K: 2048 data bytes plus 128 scale bytes, in the Ergo shuffle (`shuffle_w` and `shuffle_ws` in `../ergo/tep4/hwtest/ergo_hwtest.py`).
- Data: the unit's two 16-row halves are 1024 bytes each. Inside a half, 16-byte K chunk c of row r is at c*256 + r*16.
- Scales: row r's four bytes are at 2048 + r*4.

| Kernel | Per expert | Unit order | Scale byte order |
|---|---|---|---|
| GU | 36 row groups x 40 K steps (3,133,440 B) | Row group 4j..4j+3 = gate rows 64j..64j+63 then up rows 64j..64j+63 of the rank's slice | natural (0, 1, 2, 3) |
| DN | 160 row groups x 5 K steps (1,740,800 B) | Output rows 32g..32g+31, K 576 padded to 640 (zero data, scale 127) | 0, 2, 1, 3 |

The DN scale order follows from its operands: a scaled WMMA with FP8 A and FP4 B takes both scale VGPRs in K-block order 0, 2, 1, 3. The tile DN applies the same permutation with `v_perm_b32` (`DSV41_WMMA_SCALE_PERM` in `kernels/k_dsv41_moe_dn_w4a8.asm`). DN permutes its mid scales once per task; the weight scales come permuted from the pack.

## GU design

- Items are (task t, block j), j < 9: a block is 128 weight rows, 64 gate plus 64 up columns. Workgroup g takes items g, g + 256, ..., with t = i mod n_tasks and j = i / n_tasks.
- Each of the 4 waves accumulates one K quarter (1280, 10 steps of 128) of the 16 x 128 item. The partials are reduced through LDS.
- Each wave streams its weights with one TDM op per K step into a ring of 5 LDS slots (at most 5 TDM ops in flight, within the 10-op limit). The ring runs across items without draining; the next item's loads are issued during the current one.
- WMMA `16x16x128 f8f6f4`: A = weights (FP4), B = X (FP8).
- Epilogue on waves 0 and 1. Lane l owns row l & 15, 16 gate columns and the matching 16 up columns. The MXFP8 block maximum pairs lanes l and l ^ 16 with `ds_bpermute`.

## DN design

- Items are (task t, 64-column tile c), i = t * 80 + c. Each of the 1024 waves takes a contiguous range of ceil(n_tasks * 80 / 1024) items, so a wave usually stays within one or two tasks.
- The waves are independent streams with no barriers. One item is 21,760 contiguous bytes, loaded with one TDM op into one of 3 LDS slots per wave.
- The task's mid (16 rows x 640) is loaded into VGPRs when the task changes and reused for all of its tiles.
- WMMA: A = mid (FP8), B = weights (FP4). D lane l holds column l & 15 and VGPR v holds row v + 8 (l >> 4), so each atomic instruction writes 16 consecutive columns of two rows. With the operands the other way round, one instruction touches 32 rows.
- The body is unrolled 3 times, so the LDS slot and the three B-operand register banks are fixed per copy.

## Performance

Method: GPU0 of an MI455X, one kernel per launch, 3 warm-up launches plus 30–50 timed back-to-back launches through Ergo's `krun`. Inputs: real routing from a 128k-context TP4 decode run of the checkpoint (16 requests, 6 rows each), with random weights and activations. TB/s = weight bytes read / time (activations are under 2%). Floor = weight bytes / 19.84 TB/s. Measured 2026-12-23.

| Rows M, layer | Tasks | GU new us (TB/s) | GU tile us (TB/s) | DN new us (TB/s) | DN tile us (TB/s) | DN floor us |
|---|---:|---:|---:|---:|---:|---:|
| 96, L0 | 221 | 37.1 (18.7) | 57.3 (12.1) | 20.7 (18.6) | 31.6 (12.2) | 19.4 |
| 96, L10 | 160 | 27.5 (18.2) | 48.9 (10.3) | 15.3 (18.2) | 25.5 (10.9) | 14.0 |
| 96, L20 | 147 | 27.8 (16.6) | 45.7 (10.1) | 14.3 (17.9) | 22.3 (11.5) | 12.9 |
| 48, L20 | 115 | 22.4 (16.1) | 35.7 (10.1) | 11.4 (17.6) | 16.2 (12.4) | 10.1 |
| 36, L20 | 90 | 17.6 (16.0) | 33.0 (8.5) | 9.4 (16.7) | 12.4 (12.6) | 7.9 |
| 24, L20 | 63 | 12.8 (15.4) | 27.7 (7.1) | 8.0 (13.7) | 8.2 (13.4) | 5.5 |
| 12, L20 | 39 | 9.5 (12.9) | 16.8 (7.3) | 6.0 (11.3) | 5.3 (12.8) | 3.4 |
| 6, L20 | 13 | 6.0 (6.8) | 11.8 (3.5) | 4.4 (5.1) | 4.5 (5.0) | 1.1 |

Correctness on the same cases:
- GU live rows are bit-identical to the tile GU (at most 1 FP8 code of 331,776 differs; all scales equal).
- GU dead rows and the K640 pad are zero, with pad scales 127.
- DN matches the tile DN within 2e-6 (atomic order) and an FP64 numpy reference within 2e-5 of the output range.

Notes:
- At M <= 24 the DN is no faster than the tile DN: each wave gets 1 to 3 items.
- A task is one `Dsv41MoeTask` from the router: one expert plus up to 16 of its routed rows. An expert with more than 16 rows becomes several tasks, and each task reads the expert's weights again, so weight bytes = tasks x bytes a task (GU 3,133,440 B, DN 1,740,800 B). At L0 the 221 tasks are 221 experts; at L10 156 experts make 160 tasks, at L20 143 experts make 147.

## Open items

- Engine integration behind an env flag:
  - the loader packs W1/W3 and W2 in the layouts above;
  - the planner launches grid 256 for GU, and for DN only when M > 16;
  - then an end-to-end A/B at 128k context, M = 96.
- DN mode 3 (fused push) for M <= 16.
- One item per expert instead of per 16-row chunk, so a split expert's weights are read once.
