// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

s_load_b32 s1, s[0:1], 0x0
s_load_b32 s1, s[2:3], 0x0
s_load_b32 s1, s[0:1], -0x4
s_load_b32 s1, s[0:1], s5 offset:0x0
s_load_b32 s1, s[0:1], 0x0 nv
s_load_b32 s1, s[0:1], 0x0 scope:SCOPE_SYS
s_load_b32 s1, s[0:1], 0x0 th:TH_LOAD_NT
s_load_b32 s1, s[0:1], 0x0 th:TH_LOAD_HT
s_load_b32 s1, s[0:1], 0x0 scope:SCOPE_SE
global_load_b32 v1, v2, s[4:5]
global_load_b32 v1, v[2:3], off
global_load_b32 v1, v[2:3], off offset:-8
global_load_b32 v1, v[2:3], off th:TH_LOAD_NT
global_load_b32 v1, v[2:3], off th:TH_LOAD_HT
global_load_b32 v1, v[2:3], off th:TH_LOAD_LU
global_load_b32 v1, v[2:3], off scope:SCOPE_SE
global_load_b32 v1, v[2:3], off scope:SCOPE_DEV
global_load_b32 v1, v[2:3], off scope:SCOPE_SYS
global_load_b32 v1, v[2:3], off nv
global_store_b32 v[2:3], v7, off
global_store_b128 v[2:3], v[8:11], off offset:16
global_load_async_to_lds_b64 v1, v0, s[8:9]
global_load_async_to_lds_b64 v1, v0, s[8:9] offset:4
global_load_async_to_lds_b128 v3, v[4:5], off
buffer_load_b32 v1, v2, s[4:7], null offen
buffer_load_b32 v1, v2, s[8:11], null offen
buffer_load_b32 v1, v2, s[4:7], s3 offen
buffer_load_b32 v1, v2, s[4:7], null idxen
buffer_load_b32 v1, off, s[4:7], null
buffer_load_b32 v1, v2, s[4:7], null offen offset:12
buffer_load_b32 v1, v2, s[4:7], null offen th:TH_LOAD_NT scope:SCOPE_SYS
buffer_load_b32 v1, v2, s[4:7], null offen nv
buffer_store_b32 v9, v2, s[4:7], null offen
buffer_load_b32 v1, v[2:3], s[4:7], null idxen offen
