// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Convert only existing dense GEMM payloads. Scale bytes do not move.
 * No change for INDEX_IQW, implicit FP8 expert data or MXFP4. */
#ifndef PLANE_PACK_H
#define PLANE_PACK_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
static inline int dense_plane_pack(uint8_t *data, size_t bytes) {
    if (!data || !bytes || bytes%2048) return -EINVAL;
    for (size_t offset=0;offset<bytes;offset+=2048) {
        uint8_t block[2048];
        memcpy(block,data+offset,2048);
        for (int c=0;c<4;c++) for (int l=0;l<32;l++)
            memcpy(data+offset+512*c+16*l,block+64*l+16*c,16);
    }
    return 0;
}
#endif
