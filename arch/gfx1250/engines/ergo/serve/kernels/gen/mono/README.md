# mono: generator of the Ergo monokernel (r01: 1..16 rows, T = 1, one layer a launch)

Formats: `exp/mono/design/V0.md` (wins, see its "Decisions of the frame") and `DESIGN.md`. This file: how to write a phase, what every
macro does to registers and counters, how to test. `gemm32.py` (P5, P10; 69 lines) is the example.

| file | holds |
|---|---|
| `asm.py` | `Asm`: emitter in LLVM syntax, tagged waits, WMMA spacing; `V`, `S`: register blocks |
| `regs.py` | fixed registers, allocator `Regs` |
| `lds.py`, `boxes.py` | LDS map; boxes, kernarg, layer descriptor as data. The only place for offsets |
| `sync.py` | `Sync`: poll, spin, arrive, red, take, release, publish, push, reset, drain |
| `belt.py` | loader waves: dense kinds QKV WO RT SU SD, `Belt.step` / `tdm` for other kinds |
| `phase.py` | module map `MODULES`, `Phase`, exit phase PX |
| `build.py` | entry, roles, failure block, hazard fixer, command line |

## A phase
Module name as in `phase.MODULES` (1 qkv, 2 heads, 3 attn, 4 merge, 5/10 gemm32, 6/14 tail, 7 front, 8 route, 9 shmid, 11 up, 12 down, 13 fold).
The module exports `PHASES = {num: object}` and, if it has cell kinds of its own, `CELLS = [kind, ..]`.

```python
class Up(Phase):
    num, name = 11, "expert up"
    needs, gives = ("XF8",), ("INTER",)  # boxes read / written
    cells, lds = ("W1",), ("BANK0",)  # belt kinds; lds.AREAS (overlap inside a phase is refused)
    prefetch_under = None  # or the number of an earlier phase

    def run(self, a, sy, rf): ...
    def prefetch(self, a, sy, rf, under): ...  # optional
    def resets(self, a, sy, rf, point, rows, par): ...


PHASES = {11: Up()}
```
`run` is executed by the 8 C waves of all 256 CUs. Contract at entry and exit: EXEC = -1, dscnt 0, every register it took is freed. loadcnt, storecnt and
kmcnt may be open at entry: wait before you use a result of your own load. A CU or wave without work branches to the end of the phase, but it still
passes every `arrive()` (all waves or none) and, for `red()`, all n waves of the CU come or none.

Order of gemm32: allocate; `karg` pointers; `take` cell, load weights, `release`; address of the box, EXEC = rows, `poll`, EXEC = -1; WMMAs;
`drain`; `red(.., last=convert and push)`; `rf.free`; `self.hooks(a, sy, rf)` where the prefetches of later phases may run.

**Sites.** `self.site(n)`, n = 0..14 = phase * 16 + n, goes with every wait and ends up in the error record; 15 is the default of `take`. Loader code uses
0xF10..0xFEF (0xF00 + index is the slot wait).

**Prefetch.** `prefetch` runs inside `run` of phase `prefetch_under`, at its `self.hooks()` call. Only scalar loads and vector loads of constants; no waits,
no LDS writes. `rf.hold("name", regs..)` there, `rf.claim("name")` in `run` -> tuple, or None when the earlier phase is not in the build (then load it
yourself). Held registers count against the 248 of all phases between. Tags of loads stay valid, so `a.need(tag)` in `run` works. Not exercised by a test yet.

**Resets** (DESIGN 7.4). `resets` empties this wave's part of the slab boxes the phase GIVES. Not XF, XF8 and the inbox pieces: P6 and P14 empty those inside `run`,
after they have published, with `sy.reset`. point `'PX'`: everything `resets` is responsible for, rows < `rows`, routes from T8E in LDS, never from T8. `'E1'` (P7..P13, layer before, routes from T8[par] in memory), `'E2'` (P1..P4 of this layer, P8: T8 of
the layer before; its `resets` does nothing at E1, where other CUs still read T8). `rows`, `par` are SGPRs. P1 calls `self.reset_point(a, sy, rf, 'E1')`, P7 `'E2'`, right after their `arrive()`; both
are empty except in builds 1-14. Test builds (any other range) have no resets.

## Registers
| | |
|---|---|
| s0:1 `KARG`, s14:15 `WS`, s16:17 `LTE` | kernarg, slab of this GPU, descriptor of this layer |
| s2 `M`, s3 `MPREV`, s4 `SEQ`, s5 `RANK`, s6 `FLAGS`, s7 `SLEEP`, s13 `PAR` | arguments; PAR = seq & 1 |
| s8 `C`, s9 `W`, s10 `H`, s11 `N`, s12 `K` | CU 0..255; wave of its role 0..7; c >> 4; c & 15; c & 7 (= box copy to read) |
| s18 `DEADLINE`, s19 s20 `USE` | clock limit; use counts of `red` |
| s21 `XT` | EXEC of rows < M, lane = row l & 15 (x tiles, WMMA operands) |
| s22 `XG0`, s23 `XG1` | EXEC of rows < M, lane: row l >> 2, or 8 + (l >> 2) (inbox layout) |
| s56 `LKV`, s57 `NEX`, s58:59 `AM` | KV lines of the CU (set by the KV kind's `entry`); active experts and mask (P8 sets them in C waves, the W1 kind in its own L waves). 0 at entry |
| s80..s97 `T[0..17]` | temporaries. **Dead over every macro** of sync, belt, boxes.addr excepted (it keeps T) |
| s98..s105 `MS` | scratch of the macros only |
| v0 `VLANE`, v1 `VZERO`, v2 `VL16`, v3 `VTILE` | l; 0; 16 l; 32 (l & 15) + 16 (l >> 4). Read only |
| v252..v255 `VS` | scratch of the macros. Use them only between macros |

Free for a phase: s24..s55, s60..s79 and v4..v251 through `rf.v(n, align, name)` / `rf.s(n, align, name)`, back with `rf.free(..)`. `x[i]` is a register,
`x.sub(i, n)` a part; `f"{x}"` prints the operand. SGPR blocks of >= 4 are 4-aligned, pairs even.

## Emitter `a`
| call | effect |
|---|---|
| `a.i("v_add_f32_e32 v5, v1, v2")` | any instruction. WMMA spacing is added; **memory instructions must go through the calls below** (else no book is kept) |
| `a.load(v, va, sb, off, tag, scope)` | global load, v.n = 1, 2, 4; scope '' (constants, KV), 'DEV' (slab), 'SYS' (inbox). At 60 open loads a wait is put in |
| `a.need(tag)` | smallest `s_wait_loadcnt` for the last load with this tag |
| `a.ds_load(v, va, off, tag, tr=0\|4)`, `a.dneed(tag)` | same for LDS |
| `a.store(va, v, sb, off, scope)`, `a.ds_store(va, v, off)`, `a.ds_op(op, va, v, off, rtn=)` | stores; atomics with tag "rtn". At 60 open global stores, and in loops that add stores every round, a `s_wait_storecnt` is put in |
| `a.wait0('load'\|'ds'\|'store'\|'km'\|'tensor')` | counter to 0 |
| `a.s_load(d, sb, off)` | scalar load, valid after `wait0('km')`. Nothing waits for you |
| `a.exec_(x)` | EXEC = SGPR or integer, with `s_wait_xcnt 0` if a global instruction came before. Never write exec yourself |
| `a.newlabel(p)`, `a.label(l)`, `a.br(cond, l)` | cond '', 'scc0/1', 'vccz/nz', 'execz/nz'. A back edge with an open load that is younger than at the label is refused: wait, or `a.label(l, loads={tag: age})` |
| `a.smov sadd smul(d, a, int) add64(pair, pair, u32)` | scalar helpers, clobber SCC (not smov) |
| `a.wmma(acc, weights, x, first)` | BF16. Operand: lane l = row l & 15, register r = columns 16 (r>>2) + 8 (l>>4) + 2 (r&3), +1. Result: lane l, register r = x row l & 15, weight row 8 (l>>4) + r |
| `a.wmma_mx(acc, w8, x16, ws, xs, row1, first)` | FP4 weights x FP8 x, 16x16x128. Encodes, not run by a test of the frame |
| `a.vsrc()` | memory instructions so far have read their VGPRs |

The build adds `s_wait_alu` for VALU <-> memory hazards itself (toolchain checker, unlimited window), and the emitter for loads of one queue over registers the
other queue still reads. You do not write any, except in code you emit with `a.i` for memory.

## Macros `sy`
All: EXEC != 0 at the call (-1 where noted), clobber MS, VS, VCC, SCC. "keeps" = the counter is not waited for.

| macro | effect | counters |
|---|---|---|
| `poll([Op(v, va, sb, off, scope)..], site)` | loads 1..32 ops until no dword in the lanes of EXEC is 0xFFFFFFFF. v must not overlap va; the results are in v. EXEC kept | load -> 0; ds: do not rely on it |
| `spin(at, value, site, mask16, va)` | waits for LDS dword [va + at] == value | ds -> 0 |
| `arrive(name)` | drain ds, then counter `lds.CNT[name]` + 1. All 8 C waves or none. EXEC -1 | ds -> 0 before; the add is open |
| `await_all(name, site)` | waits for the 8 of the last arrive (C waves only; a loader uses `spin(L.CNT[name], 8, site)`) | ds -> 0 |
| `red(bank, me, n, v, tmpv, last, site, area, st, ld)` | v (4 k registers, F32) := sum over n waves in the order 0..n-1, in the last arriver only, which runs `last()`; the others jump behind it. tmpv: 1 or more times v.n. st / ld = (VGPR offset a lane, [offset of registers 4i..]) change the layout between store and load. Banks 0, 1 have areas of 16 KiB; 2, 3 need `area`. A bank can be reused at once. EXEC -1; `last()` may change EXEC, it is restored | ds -> 0 |
| `take(kind, line, k=W, first=True)` | waits for cell 8 line + k -> `CellRef(.base, .st)`, 2 SGPRs from `rf`. EXEC -1 | ds -> 0 |
| `release(cell)` | drains ds, readers - 1, frees the SGPRs. EXEC -1 | ds -> 0 before; the sub is open |
| `publish(box, v, index, lane, exec, t)` | v.n / 4 blocks of 512 B from box[index], SCOPE_DEV. lane 'seq' (16 l) or 'tile'. exec: mask of the store, then -1. Clobbers T[t], T[t+1] | store open |
| `push(box, v8, inbox8)` | BF16 of 16 rows x 32 columns -> stripe C of all 4 inboxes, SCOPE_SYS, rows < M. v8[0:4] rows 0-7, [4:8] rows 8-15, lane = row l >> 2, columns 8 (l & 3)... Clobbers T[0..8]. EXEC -1 after | store open |
| `reset(box, [index..], n, lane, exec, base, t)` | n blocks from each index := empty, SCOPE_DEV; `base` = inbox pointer for inbox boxes. Clobbers T[t], T[t+1] | store open |
| `drain('D1'\|'D2'\|'D3')` | `s_wait_storecnt 0` in front of the first QPP store of P1 (D1), the first `red` of P5 (D2), of P10 (D3): resets are never younger than what they allow | store -> 0 |
| `karg(d, name)`, `ltab(d, name)` | scalar load from kernarg / descriptor (`boxes.KARG`, `boxes.LTAB`); d of n registers takes the next fields too | km open |
| `BOX[n].addr(a, pair, base, dim=index..)` | pair = SGPR part, returns the immediate. index: integer, SGPR or (SGPR, factor, add). Keeps T; clobbers MS[7], SCC | - |

A box is written once per layer with **data, never 0xFFFFFFFF** (a BF16 pair of NaNs 0xFFFF reads as empty and ends in the error path). Stores of data and a
"done" word of the same wave: `wait0('store')` between them.

## Belt
A line = 8 cells, one a loader; every kind starts a new line, in the order QKV KV WO RT SU SD W1 W2. C waves take cells in this order, lines ascending, and may hold
cells of at most 2 consecutive lines: `release` line i before `take` of line i + 2, else the loader never gets the slot (error at site 15).
Every cell must be taken and released by exactly its number of readers, also by CUs that do not need the data.

| kind | line g, cell k | readers |
|---|---|---|
| QKV | g = 0, 1: outputs 128 n + 16 k, K 512 h + 256 g. g = 2, k < 4: outputs 2048 + 32 n + 16 (k & 1), K 512 h + 256 (k >> 1) | 1; g = 2: 2 |
| WO, SD | g = 0, 1: outputs 32 c + 16 g, K 256 k | 1 |
| RT | k = 0, 1: outputs 16 n, K 512 h + 256 k | 4 |
| SU | g = 0, 1: outputs 128 n + 16 k, K 512 h + 256 g | 1 |

Dense cell: 16 rows of 512 B (256 K), row stride 544, 16 B of padding after 256 B. `belt.row_addr(a, va, cell)` + `belt.load_block(a, v8, va, b, tag)` load K block b (32 K) as a
WMMA operand.

An own kind:
```python
class W1:
    name, lines = "W1", R.NEX                 # integer, or the SGPR with the number of lines
    def entry(self, a, rf): ...               # optional: all 16 waves at kernel entry (KV: sets R.LKV here); may wait for km / load
    def load(self, b):                        # loaders; b.a, b.sync, b.rf, R.W = k
        b.land(); b.sync.spin(L.CNT["T8CNT"], 8, 0xF10)          # land() before ANY wait that is not step()'s own
        d1 = b.rf.s(8); b.shape(d1, width=256, rows=16, stride=256, pad=0)
        ...                                   # loop over lines i, ascending
        b.step(self, i, issue, readers=1, tdms=2, last=(4092, 8188))  # issue() emits 2 x b.tdm(addr_pair, d1, lds_off); last: last dword of each
        b.no_cell(self, i)                    # instead of step() when this loader has no cell in line i
        b.rf.free(..)
CELLS = [W1()]
```
`step` waits until the slot has no readers, issues, then lands the cell before. T, MS, VS are dead over it and free inside `issue`. Cells are at most 9216 B. In the
barrier build every C wave must take at least one cell of every line (`first=False` for further cells of the same line).

## Build and test
```
export PATH=<nasm>:/opt/rocm/llvm/bin:<venv>/bin:$PATH
cd serve/kernels/gen; python -m mono.build --phases 5-5 --out /tmp/x/k.asm [--flag plain|readback|barrier] [--no-drain D2,D3]
```
1-14 whole layer; 1-6, 7-14 cuts with PX and resets; any other range is a test image. kernarg `cut` must equal first | last << 8 (spec.py does it).

Module test: copy `tests/mono/test_gemm32.py`. `spec.build((p, p))`, `m = spec.Mono(dir, M, ngpu, seq)`, `m.put(box, array, nan=True)`, `m.weights(..)`,
`r = m.run(img, phases=(p, p), dump=[..])`, `spec.check(..)` against `ref.py`, `m.waitcheck(img) == 0`. A phase that reads LDS tables of an earlier phase needs a range that
contains it, or a stub (`tests/mono/test_frame.py` puts stub modules into `sys.modules`).
```
cd serve/tests/mono; EMU_TMP=/tmp/<yours> THR=12 taskset -c <cores> python test_gemm32.py /tmp/<yours>/w --phase 5 --M 7,16 --waitcheck
```
`test_frame.py DIR [cut] [whole] [belt] [dense] [fail] [args] [--waitcheck]` tests the frame with stub phases; run it after a change of the frame.
Test at least M = 1, 7, 8, 9, 16, all three flags, seq even and odd, `flags` 0 (one cell in flight) and 2.

The emulator does not show missing waits. waitcheck does: with all waits of one kind taken out of the P5 image it reports tensorcnt, dscnt, loadcnt and s_wait_alu, but **not s_wait_xcnt**; there
only `a.exec_` protects you. It checks only code the run has executed ("the run executed .."), so the test must reach every branch. It exits 0 only with 0 errors.

A wait that ends: mono_err = 0x90000000 | g << 16 | layer << 8 | phase; phase 0 = wrong argument (site 1 cut, 2 M, 3 L1), 0xF0.. = loader. Records (`r.records()`): site, layer | own timeout << 16,
missing ops of the poll (first op = highest bit), clock.
