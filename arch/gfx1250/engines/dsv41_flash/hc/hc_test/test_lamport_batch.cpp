// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Run the batched device path on CPU. Simulate a peer which is initially
// empty, then has only one valid half, then completes the word.
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <initializer_list>
#define HC_CPU
#define HC_TEST_POLL
#include "../hc_src/dsv41_hc_seam.h"
namespace {
struct Slot {
    uint32_t *addr;
    uint32_t ready, delay, reads, stores;
};
Slot slots[HC_TG * HC_MAX_SRC];
unsigned active, arms;
uint32_t err;
constexpr unsigned limit = (1u << 20) + 1;
Slot &find_slot(uint32_t *addr) {
    for (unsigned i = 0; i < active; i++)
        if (slots[i].addr == addr) return slots[i];
    std::fprintf(stderr, "unexpected inbox address\n");
    std::abort();
}
uint32_t read_word(uint32_t *addr) {
    Slot &s = find_slot(addr);
    assert(!arms && !err && !s.stores);
    if (++s.reads > s.delay) return s.ready;
    if (s.reads == 1) return HC_LAMPORT_EMPTY;
    return (s.reads & 1) ? 0x80003f80u : 0x3f808000u;
}
void write_word(uint32_t *addr, uint32_t v) {
    if (addr == &err) {
        assert(!err && !arms && v == 1);
        err = v;
        return;
    }
    Slot &s = find_slot(addr);
    assert(!s.stores && v == HC_LAMPORT_EMPTY);
    ++s.stores;
    ++arms;
}
}
#define __hip_atomic_load(p, order, scope) read_word(p)
#define __hip_atomic_store(p, v, order, scope) write_word(p, v)
#include "../hc_src/dsv41_hc_seam.cpp"
#undef __hip_atomic_load
#undef __hip_atomic_store

static void exercise(int m, int g, int d, int ns, unsigned last_delay) {
    static uint32_t arena[HC_MAX_SRC][96*HC_DIM/2];
    Dsv41HcSeamArgs a{};
    a.M = m; a.src_ld = HC_DIM; a.n_src = ns; a.lamport_err = &err;
    arms = err = active = 0;
    for (int s = 0; s < ns; ++s) a.src[s] = reinterpret_cast<const float*>(arena[s]);
    for (int i = 0; i < HC_TG && g*HC_TG+i < m; ++i) {
        const int offset = ((g*HC_TG+i)*HC_DIM+d)/2;
        for (int s = 0; s < ns; ++s) {
            slots[active] = {arena[s]+offset, 0x3f803f80u+active, active%5, 0, 0};
            ++active;
        }
    }
    slots[active-1].delay = last_delay;
    uint32_t out[HC_TG][HC_MAX_SRC]{};
    lamport_take_all(a, g, d, out);
    assert(arms == active && err == (last_delay == limit));
    for (unsigned i = 0; i < active; ++i) {
        const Slot &s = slots[i];
        assert(s.stores == 1 && s.reads == (s.delay == limit ? limit : s.delay+1));
        if (s.delay < limit) assert(out[i/ns][i%ns] == s.ready);
    }
}

int main() {
    // Include non-final groups. Testing only the final group masks an
    // oversized first_four<Rows> when m - g*HC_TG exceeds the array size.
    for (int m = 1; m <= 96; ++m)
        for (int g = 0; g*HC_TG < m; ++g)
            for (int ns = 1; ns <= HC_MAX_SRC; ++ns)
                for (int d : {0, HC_DIM - 2}) exercise(m, g, d, ns, 3);
    for (unsigned delay : {limit-1, limit}) exercise(13, 0, 0, 4, delay);
    std::printf("Lamport batch TG%d PASS\n", HC_TG);
}
