// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* reads cases from stdin: R, base, then R*5 float32 probabilities, then sps_n and sps_n float32; writes R ell */
#include <stdio.h>
#include "../dsv41_conf_sched.h"
int main(void) {
    static float c[CS_MAX_R * CS_GAMMA], sps[4096];
    uint32_t R, base, n, ell[CS_MAX_R];
    while (fread(&R, 4, 1, stdin) == 1) {
        if (fread(&base, 4, 1, stdin) != 1 || R > CS_MAX_R || fread(c, 4, R * CS_GAMMA, stdin) != R * CS_GAMMA || fread(&n, 4, 1, stdin) != 1 || n > 4096 ||
            fread(sps, 4, n, stdin) != n) return 2;
        if (cs_schedule_probs(c, R, base, sps, n, ell)) return 3;
        fwrite(ell, 4, R, stdout);
    }
    return 0;
}
