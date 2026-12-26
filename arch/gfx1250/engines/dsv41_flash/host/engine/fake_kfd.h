// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#ifndef FAKE_KFD_H
#define FAKE_KFD_H
#include <stdint.h>
typedef struct { int gpu; void *desc, *karg; uint32_t grid_x, block_x, lds; int sys; } FakeEnq;   /* sys: 0 barrier, 1 SYSTEM acquire + barrier, 2 no barrier */
#define FAKE_MAX_ENQ (1 << 18)
extern FakeEnq  fake_log[FAKE_MAX_ENQ];
extern uint32_t fake_n;
extern int      fake_gpus;
extern uint64_t fake_bytes[8];
extern uint32_t fake_kicks, fake_kick_n[64];
extern void   (*fake_on_alloc)(void *p, uint64_t n);
extern int      fake_mt;          /* 1: enqueues may come from several threads */   /* optional: told of every allocation */
#endif
