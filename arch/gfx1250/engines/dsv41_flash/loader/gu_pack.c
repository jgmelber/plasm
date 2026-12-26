// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Host-side transform (CPU). Inputs are one contiguous 576 x 5120 TP slice of
 * routed W1 or W3. All four buffers must be disjoint. Validate the raw
 * scales before this transform, as in the model loader. */
#include <stdint.h>
#include <string.h>
#include <stddef.h>
void gu_pack_tp4(const uint8_t *restrict src, const uint8_t *restrict scales,
                 uint8_t *restrict data_out, uint8_t *restrict scales_out) {
    for (size_t block=0;block<36;block++) {
        for (size_t k=0;k<40;k++) {
            const size_t t=block*40+k;
            uint8_t *d=data_out+t*1024;
            uint8_t *s=scales_out+t*64;
            for (size_t r=0;r<16;r++) {
                const size_t row=block*16+r;
                const uint8_t *p=src+row*2560+k*64;
                memcpy(d+r*16,     p,    16);
                memcpy(d+r*16+512, p+16, 16);
                memcpy(d+r*16+256, p+32, 16);
                memcpy(d+r*16+768, p+48, 16);
                memcpy(s+r*4,scales+row*160+k*4,4);
            }
        }
    }
}
