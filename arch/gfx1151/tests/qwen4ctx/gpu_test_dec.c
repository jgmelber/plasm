/* gpu_test_dec.c - GPU test of the native decode small kernels (arch/gfx1151/engines/qwen4ctx/dec_*.s) against
 * the translated Plasm kernels they replace (Halo only; checker: check_dec.py).
 * Usage: gpu_test_dec <dec blob dir> <translated blob dir> <dump out> <case> <n> <mode>
 *   case router:    k_dec_router_dedup vs k_moe_router (+ k_moe_dedup_b6 when n_tok > 1); n = tokens, mode below
 * Both kernels run on the same seeded inputs; outputs start as the same 0xA5 sentinel bytes. The dump holds the
 * inputs and both outputs: check_dec.py requires the native outputs to EQUAL the translated ones bit for bit and
 * checks both against a float64 / exact reference.
 * mode (router): 0 random logits N(0, 2^2)-like, 1 ties (logits from 6 values), 2 overlap (all tokens nearly the
 * same logits: heavy dedup), 3 wide (logits +-30). */
#include "qsa_gpu.h"

#define SENT 0xA5

static void fill_logits(float *lg, uint32_t n_tok, uint32_t mode) {
    float base[256];
    for (uint32_t e = 0; e < 256; e++) base[e] = rng_f(-4.f, 4.f);
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t e = 0; e < 256; e++) {
            float v;
            switch (mode) {
            case 1: v = (float)(int)(rng_u64() % 6) * 0.75f - 1.5f; break;
            case 2: v = base[e] + rng_f(-0.05f, 0.05f); break;
            case 3: v = rng_f(-30.f, 30.f); break;
            default: v = rng_f(-2.f, 2.f) + rng_f(-2.f, 2.f); break;
            }
            lg[t * 256 + e] = v;
        }
}

static int run_router(const char *ddir, const char *odir, const char *dump, uint32_t n_tok, uint32_t mode) {
    char path[1024];
    snprintf(path, sizeof path, "%s/k_dec_router_dedup.bin", ddir);
    uint64_t k_new = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_moe_router.bin", odir);
    uint64_t k_rt = gpu_blob(path);
    snprintf(path, sizeof path, "%s/k_moe_dedup_b6.bin", odir);
    uint64_t k_dd = gpu_blob(path);
    float *lg = gpu_buf(4 * 256 * 4);
    /* [0] translated, [1] native: ids, w (256 B each: the dedup reads 64 ids), uniq ids/mask/slots (48 x u32) */
    uint32_t *ids[2], *uid[2], *umk[2], *usl[2];
    float *w[2];
    for (int i = 0; i < 2; i++) {
        ids[i] = gpu_buf(256); w[i] = gpu_buf(256);
        uid[i] = gpu_buf(256); umk[i] = gpu_buf(256); usl[i] = gpu_buf(256);
        memset(ids[i], SENT, 256); memset(w[i], SENT, 256);
        memset(uid[i], SENT, 256); memset(umk[i], SENT, 256); memset(usl[i], SENT, 256);
    }
    uint32_t *ka = gpu_kernarg();
    fill_logits(lg, n_tok, mode);
    uint32_t dedup = n_tok > 1;
    /* translated: k_moe_router {ids, w, logits}, n_tok WGs of 256; k_moe_dedup_b6 {ids, uid, umask, uslots, n} */
    uint64_t *a = (uint64_t *)ka;
    a[0] = (uint64_t)ids[0]; a[1] = (uint64_t)w[0]; a[2] = (uint64_t)lg;
    gpu_run(k_rt, ka, n_tok * 256, 256, 3072);
    if (dedup) {
        uint32_t *kb = ka + 64;
        uint64_t *b = (uint64_t *)kb;
        b[0] = (uint64_t)ids[0]; b[1] = (uint64_t)uid[0]; b[2] = (uint64_t)umk[0]; b[3] = (uint64_t)usl[0];
        kb[8] = n_tok * 8;
        gpu_run(k_dd, kb, 32, 32, 1024);
    }
    /* native: one WG of n_tok waves */
    uint32_t *kc = ka + 128;
    uint64_t *c = (uint64_t *)kc;
    c[0] = (uint64_t)ids[1]; c[1] = (uint64_t)w[1]; c[2] = (uint64_t)lg;
    c[3] = dedup ? (uint64_t)uid[1] : 0; c[4] = (uint64_t)umk[1]; c[5] = (uint64_t)usl[1]; kc[12] = n_tok;
    gpu_run(k_new, kc, n_tok * 32, n_tok * 32, 0);

    uint32_t prm[4] = {n_tok, mode, dedup, 0};
    FILE *f = dump_open(dump);
    dump_sec(f, "params", prm, sizeof prm);
    dump_sec(f, "logits", lg, n_tok * 256 * 4);
    const char *nm[2] = {"t_", "n_"};
    for (int i = 0; i < 2; i++) {
        char s[32];
        snprintf(s, sizeof s, "%sids", nm[i]); dump_sec(f, s, ids[i], 256);
        snprintf(s, sizeof s, "%sw", nm[i]); dump_sec(f, s, w[i], 256);
        snprintf(s, sizeof s, "%suid", nm[i]); dump_sec(f, s, uid[i], 256);
        snprintf(s, sizeof s, "%sumask", nm[i]); dump_sec(f, s, umk[i], 256);
        snprintf(s, sizeof s, "%suslot", nm[i]); dump_sec(f, s, usl[i], 256);
    }
    fclose(f);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 7) die("usage: gpu_test_dec <dec dir> <translated dir> <dump> <case> <n> <mode>");
    uint32_t n_tok = (uint32_t)strtoul(argv[5], 0, 0), mode = (uint32_t)strtoul(argv[6], 0, 0);
    if (n_tok < 1 || n_tok > 4) die("n 1..4");
    rng_s ^= (uint64_t)n_tok * 0x100000001B3ull + mode * 7919u + (uint64_t)strlen(argv[4]) * 31u;
    gpu_init();
    int rc;
    if (!strcmp(argv[4], "router")) rc = run_router(argv[1], argv[2], argv[3], n_tok, mode);
    else die("unknown case");
    c_kfd_fini();
    printf("gpu_test_dec %s n %u mode %u: done\n", argv[4], n_tok, mode);
    return rc;
}
