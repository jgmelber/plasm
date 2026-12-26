#!/usr/bin/env python3
"""Generate the H16 attention + inverse rotation + MXFP8 pack kernel (k_dsv41_attn_a8w8_h16_inv).

Reads mla_v41_prefill_a8w8_16mx1_16nx4.hpp next to this script and writes OUT/mla_v41_prefill_a8w8_16mx1_16nx4.hpp
(the forward pass with its output stage replaced by dsv41_attn_inv_pack.hpp) and OUT/dsv41_attn_inv.cu.
Usage: dsv41_attn_inv_emit.py OUT
"""

import sys
from pathlib import Path

h = "mla_v41_prefill_a8w8_16mx1_16nx4"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
s = (Path(__file__).resolve().parent / (h + ".hpp")).read_text()
assert s.count("_fwd(Args args)") == 1
s = s.replace("_fwd(Args args)", "_fwd(Args args,const float *invrot,const uint32_t *invpos,unsigned char *invsc)")
s = (
    s[: s.index("    auto s_o = make_smem", s.index("_fwd(Args args,"))]
    + """
    static_assert(!SPLIT && !CLUSTER && T::W_M==16 && T::PV_DV==128 && sizeof(v_o)==64*sizeof(float));
    // The previous tensor waits and workgroup barrier before normalization released the K slots.
    // Every output transfer reads from a disjoint 2304-byte region of its issuing wave.
    char *buf=smem+warp_id*16*144;
    invout::pack(v_o,warp_id,lane_id,invrot,invpos,q_token_idx,invsc,buf);
    s_wait_dscnt(0_I);
    using out_window=tdm<D_ATTN,seq<144,16>>;
    auto out=make_tdm<out_window>((u32_t)reinterpret_cast<uintptr_t>(buf),
            reinterpret_cast<D_ATTN*>(kargs.out_ptr)+size_t(q_token_idx)*8192+warp_id*128,
            128u,16u,512ul,0u,0u);
    out.async_store();
    s_wait_tensorcnt(0_I);
}
"""
)
(out / (h + ".hpp")).write_text(s)
(out / "dsv41_attn_inv.cu").write_text(f'''#include <hip/hip_runtime.h>
#include "dsv41_attn_inv_pack.hpp"
#include "{h}.hpp"
using T=opus_{h}_traits<16,64,4,fp8_t,bf16_t,bf16_t>;
extern "C" __global__ __launch_bounds__(128,2)
void k_attn_inv(opus_mla_v41_prefill_kargs args,const float *rot,const uint32_t *pos,unsigned char *scale){{
    opus_{h}_fwd<T,false,KV4>(args,rot,pos,scale);
}}
''')
