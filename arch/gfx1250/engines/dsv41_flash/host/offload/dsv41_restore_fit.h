// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef DSV41_RESTORE_FIT_H
#define DSV41_RESTORE_FIT_H
#include "dsv41_kv_xfer.h"

/* Before kv_offload_restore_begin, pass plan.host_pages and the number
 * of nonnegative req.swa_src[i], 0 <= i < plan.swa_n. One host producer
 * owns the ring from this call through begin. The device may complete
 * batches concurrently. The bound assumes zero device progress during begin. The ASM
 * still owns the operation ring, pages, logical byte budget and pins.
 *   1 enough room now
 *   0 retry after draining prior work
 *  -1 does not fit a drained ring without progress, or invalid geometry
 * A negative or zero result does not consume the plan. Release pins
 * via kv_offload_plan_release if abandoning the restore. */
int dsv41_restore_fit(const Dsv41KvXfer *x,uint32_t full,uint32_t swa);
#endif
