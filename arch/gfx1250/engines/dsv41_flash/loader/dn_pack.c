// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Full 5120 x 2304 routed W2, scales in raw order. The loader must
 * validate all source scales once before this operation. Outputs are
 * disjoint buffers of 5120 x 320 and 5120 x 20 bytes per TP rank. */
#include <stddef.h>
#include <stdint.h>
#include <errno.h>
#include <string.h>
int dn_pack_tp4(const uint8_t *restrict src, const uint8_t *restrict scales,
                uint8_t *restrict out, uint8_t *restrict out_scales, unsigned rank) {
    if (rank >= 4 || !src || !scales || !out || !out_scales) return -EINVAL;
    for (size_t block=0;block<320;block++) {
        for (size_t k=0;k<5;k++) {
            const size_t t=block*5+k;
            uint8_t *d=out+t*1024;
            uint8_t *s=out_scales+t*64;
            if (k==4) {
                memset(d+256,0,256);
                memset(d+768,0,256);
            }
            for (size_t r=0;r<16;r++) {
                const size_t row=block*16+r;
                const uint8_t *p=src+row*1152+rank*288+k*64;
                const uint8_t *q=scales+row*72+rank*18+k*4;
                memcpy(d+r*16,     p,    16);
                memcpy(d+r*16+512, p+16, 16);
                if (k<4) {
                    memcpy(d+r*16+256, p+32, 16);
                    memcpy(d+r*16+768, p+48, 16);
                    memcpy(s+r*4,q,4);
                } else {
                    memcpy(s+r*4,q,2);
                    memset(s+r*4+2,127,2);
                }
            }
        }
    }
    return 0;
}
