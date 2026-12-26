// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#include "dsv41_attention_rows.h"

int dsv41_attention_rows(const Dsv41AttentionRun *runs, uint32_t n_runs,
                         uint32_t row_cap, uint32_t prefix_cap, uint32_t extend_cap,
                         int32_t *prefix_ptr, int32_t *extend_ptr, int32_t *extend_indices,
                         uint32_t *row_ends) {
    if (!prefix_ptr || !extend_ptr || (n_runs && !runs) || row_cap>INT32_MAX) return -1;
    uint32_t row=0, pc=0, ec=0;
    prefix_ptr[0]=extend_ptr[0]=0;
    for (uint32_t req=0;req<n_runs;req++) {
        const Dsv41AttentionRun *run=&runs[req];
        if (!run->rows) continue;
        if (!row_ends || !extend_indices || !run->swa_pids || run->ratio>2 ||
            run->rows>row_cap-row || run->first_position>UINT32_MAX-run->rows ||
            run->capacity>INT32_MAX/16u) return -1;
        for (uint32_t j=0;j<run->rows;j++,row++) {
            uint32_t end=run->first_position+j+1;
            uint32_t count=end<128u?end:128u;
            uint32_t visible=run->ratio?end>>(run->ratio-1):0;
            uint32_t picks=visible<512u?visible:512u;
            if (picks>prefix_cap-pc || count>extend_cap-ec ||
                pc>INT32_MAX-picks || ec>INT32_MAX-count) return -1;
            row_ends[row]=visible;
            pc+=picks;
            prefix_ptr[row+1]=(int32_t)pc;
            // Resolve one page at a time, independent of physical order.
            for (uint32_t t=end-count;t<end;) {
                uint32_t page=t>>4;
                if (page<run->first_page || page-run->first_page>=run->n_pages) return -1;
                uint32_t pid=run->swa_pids[page-run->first_page];
                if (pid>=run->capacity) return -1;
                uint32_t span=16u-(t&15u);
                if (span>end-t) span=end-t;
                uint32_t start=pid*16u+(t&15u);
                for (uint32_t k=0;k<span;k++) extend_indices[ec++]=(int32_t)(start+k);
                t+=span;
            }
            extend_ptr[row+1]=(int32_t)ec;
        }
    }
    return (int)row;
}
