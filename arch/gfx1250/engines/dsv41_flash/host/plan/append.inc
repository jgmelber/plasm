// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Append immediately after the target top exchange. Reuse the target's
 * temporaries with an arena sized for max(target rows, 5*batch). Allocate
 * the SWA pools for layers 40-42, the top inboxes and the input metadata
 * separately. During seed-only prefill supply D_DEST from the host and
 * omit the advance, noise, attention and draft-head dispatches.
 *
 * All phase numbers below are ordinals, never model layer indexes.
 * Top-exchange parity follows the dispatch count across step boundaries.
 * The ar_push slot follows p->n_allreduce for the whole plan. */
int dsv41_append_draft(Dsv41Plan *p,uint32_t M,uint32_t batch,int seed_only) {
    return dsv41_append_draft_rows(p,M,batch,seed_only?0:M);
}
int dsv41_append_draft_rows(Dsv41Plan *p,uint32_t M,uint32_t batch,uint32_t v) {
    const int seed_only = !v;
    if (!p || !p->n || !M || M>PL_MAX_M_BIG || (M>PL_MAX_M && (v ? M>DSV41_DRAFT_VERIFY_M : !(p->flags & PL_MID_PREFILL))) ||
        !batch || batch>M || batch>DSV41_DRAFT_MAX ||
        (v && (batch>v || v>M || v>6*batch || (v<M && batch==DSV41_DRAFT_MAX))) || p->n>=PL_MAX_LAUNCH ||
        (!seed_only && p->l[p->n-1].epi) ||
        p->l[p->n-1].kernel!=K_TOP_EXCHANGE || p->l[p->n-1].M!=M ||
        p->l[p->n-1].n_wr!=3 || p->l[p->n-1].wr[0]!=B_TOP_IDS) return -1;
    if (p->flags & PL_MID_PREFILL) {
        /* The layer-39 tap and DUAL_QKV complete the final persistent
         * writes. Remove its attention output and FFN, final collapse,
         * head and exchange. The two skipped pushes have no live readers. */
        if (!seed_only || p->n_allreduce<2) return -1;
        uint32_t keep=p->n, pushes=0;
        while (keep && !(p->l[keep-1].layer==39 && p->l[keep-1].kernel==K_DUAL_QKV)) {
            --keep;
            pushes+=is_pusher(&p->l[keep]);
        }
        if (!keep || pushes!=2 || p->l[keep-1].M!=M) return -1;
        p->n=keep;
        p->n_allreduce-=pushes;
    }
    Ctx c={p,M,0,40,0};
    if (p->flags & PL_FUSE_ZERO)
        p->zero_at_init[B_DPROJ]=p->zero_at_init[B_DKV]=1;
    if (!seed_only) {
        c.M=v;
        emit(&c,K_ADVANCE,batch,RD(B_DRUN,B_TOKENS,B_TOP_IDS,B_ATTN_IDX),
             WR(B_DKEEP,B_DNEXT,B_DDEST,B_DPOS,B_DMAP));
        c.M=M;
    }
    // Context uses M target rows, including provisional rows. dsv41_draft_kv
    // suppresses rejected writes, including when zero_after is set.
    gemm(&c,W_DPROJ,1,DIM,3*DIM,B_TAP_X,B_DPROJ);
    consume_zero(&c,emit(&c,K_DNORM,M,RD(B_DPROJ),WR(B_DX)));
    gemm(&c,W_DKV,1,3*HDIM,DIM,B_DX,B_DKV);
    consume_zero(&c,emit(&c,K_DKV,3*M,RD(B_DKV,B_DROPE,B_DDEST),WR(B_DMAIN)));
    if (seed_only || c.err) return c.err;

    // Draft embed sets rank_mode=rank|4. Direct row IDs are [0,5*B).
    c.M=5*batch;
    Stream st={B_S0,B_COEF0};
    emit(&c,K_EMBED,c.M,RD(B_DNEXT),WR(B_PARTIAL));
    int slot=push(&c,B_PARTIAL,0);
    for (int L=40; L<43 && !c.err; ++L) {
        c.layer=(uint16_t)L; c.sub=0;
        seam(&c,&st,slot,L==40,0);
        attention(&c,L);
        slot=p->flags & PL_FUSE_EPI ? push_epi(&c) : push(&c,B_PARTIAL,0);
        c.sub=1; seam(&c,&st,slot,0,0);
        const int ms=moe(&c);
        slot=ms>=0?ms:push(&c,B_MOE_OUT,B_SH_OUT);
    }
    c.layer=43;
    seam(&c,&st,slot,0,1);
    emit(&c,c.M<=16?K_BASE16:K_BASE,2020*cdiv(c.M,c.M<=16?16:48),
         RD(B_XN),WR(B_DLOGITS));

    // Round j consumes prior IDs and mutates only column j of the base
    // logits. Exchange writes column j+1 of next. No second local max
    // buffer is needed because the preceding exchange cleared LOGIT_TOP.
    c.M=batch;
    for (uint16_t j=0;j<5;j++) {
        Dsv41Launch *l=emit(&c,K_MARKOV,253*cdiv(batch,16),RD(B_DLOGITS,B_DNEXT),WR(B_LOGIT_TOP));   /* 253 per 16-request block */
        if (l) {l->acc=1;l->round=j;}
        l=emit(&c,K_TOP_EXCHANGE,1,RD(B_LOGIT_TOP),WR(B_DNEXT,B_DTBOX,B_DERR));
        if (l) {l->zrd=1;l->round=j+1;}
    }
    emit(&c,K_CONFIDENCE,5*batch,RD(B_XB,B_DNEXT),WR(B_DCONF));
    return c.err;
}
