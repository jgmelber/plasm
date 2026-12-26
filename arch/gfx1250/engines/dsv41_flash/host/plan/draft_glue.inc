// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
static int draft_args(const Dsv41Plan *p, const Dsv41Arena *a, const Dsv41Bind *b,
                      Dsv41DraftDispatch *d, int seed) {
    const Dsv41DraftInputs *i = b->draft;
    if (!i || p->l[0].kernel != K_EMBED) return -1;
    Dsv41DraftShape s = {p->l[0].M, i->batch, (unsigned)b->rank, i->parity,
        i->capacity,(unsigned)seed,!!(p->flags & PL_FUSE_ZERO),a->max_m};
    if (!seed && (p->l[p->n-1].M != s.batch || !b->ext[B_DDIRECT])) return -1;
    unsigned v=0;
    Dsv41DraftBuffers t;
    zfill((uint8_t *)&t, sizeof t);
    for (unsigned n=0;n<p->n;n++) {
        const Dsv41Launch *l=p->l+n;
        if (l->kernel==K_ADVANCE) {
            if (v || !l->M || seed || l->grid_wgs!=s.batch) return -1;
            v=l->M;
        }
        if (l->kernel!=K_TAP) continue;
        if (l->layer<37 || l->layer>39 || l->n_rd!=1 || l->M!=s.rows) return -1;
        t.entry[l->layer-37]=P(dsv41_buf_va(a,b,b->rank,l->rd[0]));
    }
    for (int j=0;j<4;j++) t.peers[j]=P(dsv41_buf_va(a,b,j,B_DTBOX));
    for (int j=0;j<3;j++) { t.ring[j]=P(i->kv[j]); t.scales[j]=P(i->ks[j]); }
#define DP(x) P(dsv41_buf_va(a,b,b->rank,x))
    t.tokens=DP(B_TOKENS); t.xn=DP(B_XN); t.xb=DP(B_XB); t.partial=DP(B_PARTIAL);
    t.top=DP(B_LOGIT_TOP); t.top_ids=DP(B_TOP_IDS); t.error=DP(B_DERR);
    t.taps=DP(B_TAP_X); t.proj=DP(B_DPROJ); t.kv=DP(B_DKV); t.main_x=DP(B_DX);
    t.rot=DP(B_DROPE); t.dest=DP(B_DDEST);
    if (!seed) {
        t.runs=DP(B_DRUN); t.swa_ptr=P(b->csr[0].indptr_extend); t.swa_ids=P(b->csr[0].indices_extend);
        t.accepted=DP(B_DKEEP); t.next=DP(B_DNEXT); t.positions=DP(B_DPOS); t.maps=DP(B_DMAP);
        t.logits=DP(B_DLOGITS); t.scores=DP(B_DCONF);
    }
#undef DP
    return dsv41_draft_bind_rows(&s,&i->weights,&t,d,v);
}

static int build_draft(const B *c,uint8_t *out,int decode,unsigned bytes) {
    const Dsv41DraftDispatch *d=c->d;
    const Dsv41Launch *l=c->l;
    const unsigned m=d->target_embed.rows,b=decode?d->advance.batch:0,r=l->round;
#define PACK(v,rows,groups) do { if ((rows)==0 || l->M!=(rows) || l->grid_wgs!=(groups) || bytes!=sizeof(v)) return -1; \
    put(out,&(v),sizeof(v)); return 0; } while (0)
    switch (l->kernel) {
    case K_EMBED:
        if (l->rd[0]==B_DNEXT) PACK(d->draft_embed,5*b,5*b);
        if (l->rd[0]!=B_TOKENS) return -1;
        PACK(d->target_embed,m,m);
    case K_TAP:
        if (l->layer<37 || l->layer>39) return -1;
        PACK(d->tap[l->layer-37],m,10*m);
    case K_HEAD16: case K_HEAD:
        if ((l->kernel==K_HEAD16)!=(m<=16)) return -1;
        PACK(d->target_head,m,d->top_groups);
    case K_SEED_HEAD: {   /* Dsv41SeedHead: the target head on the T = batch run ends */
        const Dsv41DraftInputs *in=c->b->draft;
        const unsigned t=in->batch;
        if (decode || !t || t>16 || m<=16 || in->seed_end[t-1]!=m-1 || l->M!=m || l->grid_wgs!=2020u || bytes!=sizeof(Dsv41SeedHead)) return -1;
        Dsv41SeedHead k;
        zfill((uint8_t *)&k,sizeof k);
        k.head=d->target_head; k.head.rows=t;
        for (unsigned j=0;j<t;j++) {
            if (in->seed_end[j]>=m || (j && in->seed_end[j]<=in->seed_end[j-1])) return -1;
            k.row[j>>2]|=in->seed_end[j]<<(8*(j&3));
        }
        put(out,&k,sizeof k); return 0;
    }
    case K_TOP_EXCHANGE:
        if (r>5) return -1;
        if (r) PACK(d->exchange[r-1],b,1);
        if (l->epi==1) {   /* after K_SEED_HEAD: compact T rows */
            Dsv41TopExchange k=d->target_exchange;
            const unsigned t=c->b->draft->batch;
            if (decode || !t || t>16 || l->M!=m || l->grid_wgs!=1 || bytes!=sizeof k) return -1;
            k.rows=t;
            put(out,&k,sizeof k); return 0;
        }
        PACK(d->target_exchange,m,1);
    case K_ADVANCE:
        if (!decode) return -1;
        PACK(d->advance,d->advance.rows,b);
    case K_DNORM: PACK(d->norm,m,m);
    case K_DKV: PACK(d->kv,m,3*m);
    case K_BASE16: case K_BASE:
        if ((l->kernel==K_BASE16)!=(5*b<=16)) return -1;
        PACK(d->base,5*b,d->base_groups);
    case K_MARKOV:
        if (r>=5) return -1;
        PACK(d->markov[r],b,253*((b+15)/16));   /* 253 per 16-request block (phase 2; 253 at B <= 16) */
    case K_CONFIDENCE: PACK(d->confidence,b,5*b);
    default: return -1;
    }
#undef PACK
}
