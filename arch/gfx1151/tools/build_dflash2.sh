#!/bin/bash
# arch/gfx1151/tools/build_dflash2.sh - build Plasm's DFlash2 engine (arch/gfx1201/engines/qwen4-dflash2) for gfx1151:
# its sources (gfx1151 options behind defines set here) + the gfx1151 host runtime (arch/gfx1151/runtime) + the 88 kernels
# it uses (Makefile_e2e + cpu_drafter) translated by arch/gfx1151/translate (list: translate/lists/dflash2_e2e.txt), 5 of
# them replaced by the native gfx1151 decode kernels of arch/gfx1151/engines/qwen4ctx/build_dec.sh. Builds both binaries:
#   qwen4_dflash2_kfd      --draft gpu (static, zero libc)
#   qwen4_dflash2_kfd_cpu  --draft gpu|cpu (gcc + cpu_drafter/libdflash2_cpu.a, AVX-512 VNNI; the fused B=7 target
#                          LM head + top-16 that the CPU path runs on the GPU is embedded from the translated blobs)
# Linux x86-64, CPU only (nasm, GNU ld, gcc): nothing here opens /dev/kfd.
#
# Kernels first:
#   bash arch/gfx1151/translate/build_kernels.sh -o arch/gfx1151/build/isa-dflash2 arch/gfx1151/translate/lists/dflash2_e2e.txt
# Weights (not in the repo): RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors, packed with
#   arch/gfx1201/engines/qwen4-dflash2/pack_dflash2.py --quant q8_0 --codebooks <dir>/dflash2_codebooks.bin --out <dir>/dflash2_q8_0.bin
# into <model dir>/qwen4-dflash2/ next to <model dir>/qwen4-35b-a3b/.
#
# Same limits as the gfx1201 engine: dense attention, 2048 context positions, per-token prefill, CLI only
# (no QSA_CTX / PF_CHUNK / SERVE_STDIN).
set -euo pipefail
PORT="${PORT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
WORK="${WORK:-$PORT/arch/gfx1151/build}"
B="${B:-$WORK/dflash2}"
NASM="${NASM:-nasm}"
KBIN="${KBIN:-$WORK/isa-dflash2/bin}"
PLE_RESIDENT="${PLE_RESIDENT:-1}"                # 1: mlock the 11.5 GB per-layer embedding shard at load (-DPLE_RESIDENT)
ACC_HIST="${ACC_HIST:-1}"                        # 1: print accepted drafts per step histogram (-DDF_ACC_HIST)
DEC="${DEC:-1}"                                  # 1: native gfx1151 decode small kernels (build_dec.sh) for their translated twins
KBIN_DEC="${KBIN_DEC:-$PORT/arch/gfx1151/engines/qwen4ctx/build/dec}"
KPROF="${KPROF:-0}"                              # 1: per-kernel GPU time to stderr at exit (runtime/kfd_kprof.inc)
CPU_TUNE="${CPU_TUNE:-1}"                        # 1: CPU drafter on Strix Halo: 1 thread/core, 2-CCD barrier, futex idle (-DDF_GFX1151)
SRC="$PORT/arch/gfx1201/engines/qwen4-dflash2"
rm -rf "$B/qwen4-dflash2" "$B/cpu_drafter"; mkdir -p "$B/qwen4-dflash2/build_e2e" "$B/cpu_drafter"
cp "$PORT/arch/gfx1151/runtime/kfd.asm" "$PORT/arch/gfx1151/runtime/kfd_consts.inc" \
   "$PORT/arch/gfx1151/runtime/kfd_kprof.inc" "$PORT/arch/gfx1201/runtime/model_paths.inc" "$B/"
cp "$SRC"/*.asm "$SRC"/*.inc "$B/qwen4-dflash2/"
for k in $(grep -v '^#' "$PORT/arch/gfx1151/translate/lists/dflash2_e2e.txt" | cut -f2 | xargs -n1 basename | sed 's/\.asm$//'); do
  [ -f "$KBIN/$k.bin" ] || { echo "missing gfx1151 kernel $KBIN/$k.bin" >&2; exit 1; }
  cp "$KBIN/$k.bin" "$B/qwen4-dflash2/build_e2e/"
done
if [ "$DEC" = 1 ]; then
  # Same drop-ins as tools/build_qwen4.sh (same kernarg, launch and results bit for bit; their grids are per token,
  # so the B=8 verify uses them unchanged). Not k_dec_hc_comb_norm: this engine's k_hc_comb_norm is a different
  # kernel (it sums in another order, so the tokens would change); not k_dec_router_dedup (B <= 4 only).
  for p in hc_norm:4096 hc_pre_mix:4096 scale_silu:4096 quant_q8_1:1024 swiglu:4096; do
    k=${p%%:*}; slot=${p##*:}; src="$KBIN_DEC/k_dec_$k.bin"
    [ -f "$src" ] || { echo "missing gfx1151 decode kernel $src (run build_dec.sh)" >&2; exit 1; }
    [ "$(stat -c %s "$src")" -le "$slot" ] || { echo "$src does not fit its $slot-byte code slot" >&2; exit 1; }
    cp "$src" "$B/qwen4-dflash2/build_e2e/k_$k.bin"
  done
fi
cd "$B/qwen4-dflash2"
INC=(-I.. -I. -I"$PORT/toolchain/isa/" -I"$PORT/tools/prof/" -I"$PORT/serving/")
W=(-Wall -Werror -w-unknown-warning -w-reloc-rel -w-reloc-abs)
O=build_e2e
MDEF=(); [ "$ACC_HIST" = 1 ] && MDEF+=(-DDF_ACC_HIST)
"$NASM" -Wall -Werror -w-reloc-rel -w-reloc-abs $([ "$KPROF" = 1 ] && echo -DKFD_KPROF) -I.. -f elf64 ../kfd.asm -o $O/kfd.o
"$NASM" "${W[@]}" "${INC[@]}" $([ "$PLE_RESIDENT" = 1 ] && echo -DPLE_RESIDENT) -f elf64 gguf_qwen4.asm -o $O/gguf_qwen4.o
"$NASM" "${W[@]}" "${INC[@]}" -f elf64 tokenizer_qwen4.asm -o $O/tokenizer_qwen4.o
"$NASM" "${W[@]}" "${INC[@]}" -DMTP_K=3 "${MDEF[@]}" -f elf64 dflash2_main.asm -o $O/dflash2_main.o
ld -static -nostdlib -z noexecstack -o $O/qwen4_dflash2_kfd $O/dflash2_main.o $O/gguf_qwen4.o $O/tokenizer_qwen4.o $O/kfd.o
"$NASM" "${W[@]}" "${INC[@]}" -DMTP_K=3 "${MDEF[@]}" -DWITH_CPU_DRAFTER -f elf64 dflash2_main.asm -o $O/dflash2_main_cpu.o
objcopy --redefine-sym _start=dflash2_asm_start $O/dflash2_main_cpu.o $O/dflash2_main_crt.o

# CPU drafter (cpu_drafter/Makefile, built out of tree with the gfx1151 LM head blobs)
cd "$B/cpu_drafter"
python3 -I - "$KBIN" <<'EOF'
import pathlib, sys
d = pathlib.Path(sys.argv[1])
fmt = lambda n, b: f"static const unsigned char {n}[{len(b)}] = {{" + ",".join(str(x) for x in b) + "};\n"
pathlib.Path("df_lmhead_kbin.h").write_text(
    fmt("k_df_lmhead_q4_0_b7_topk16_r128_bin", (d / "k_df_lmhead_q4_0_b7_topk16_r128.bin").read_bytes()) +
    fmt("k_df_topk16_s2_r128_bin", (d / "k_df_topk16_s2_r128.bin").read_bytes()))
EOF
CF=(-O3 -march=native -std=gnu11 -Wall -Wextra -Wno-unused-function -pthread -I"$SRC/cpu_drafter" -I.)
[ "$CPU_TUNE" = 1 ] && CF+=(-DDF_GFX1151)
for f in dflash2_cpu df_cpu_bridge df_crt_entry; do gcc "${CF[@]}" -c "$SRC/cpu_drafter/$f.c" -o $f.o; done
ar rcs libdflash2_cpu.a dflash2_cpu.o df_cpu_bridge.o
gcc "${CF[@]}" "$SRC/cpu_drafter/bench_dflash2_cpu.c" libdflash2_cpu.a -o bench_dflash2_cpu -lm
cd "$B/qwen4-dflash2"
gcc -no-pie -pthread -z noexecstack -o $O/qwen4_dflash2_kfd_cpu $O/dflash2_main_crt.o $O/gguf_qwen4.o \
    $O/tokenizer_qwen4.o $O/kfd.o ../cpu_drafter/df_crt_entry.o ../cpu_drafter/libdflash2_cpu.a -lm
if readelf -lW $O/qwen4_dflash2_kfd | grep -q INTERP; then echo "not static" >&2; exit 1; fi
sha256sum $O/qwen4_dflash2_kfd $O/qwen4_dflash2_kfd_cpu
echo BUILD OK "$B/qwen4-dflash2/$O"
