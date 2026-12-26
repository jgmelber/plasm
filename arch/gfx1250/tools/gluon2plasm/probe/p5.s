// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

global_store_b32 v[2:3], v7, off th:TH_STORE_NT
global_store_b32 v[2:3], v7, off th:TH_STORE_NT scope:SCOPE_SYS
global_store_b32 v[2:3], v7, off th:TH_STORE_HT
global_store_b32 v[2:3], v7, off scope:SCOPE_DEV
global_load_b32 v1, v[2:3], off scope:SCOPE_SYS th:TH_LOAD_NT
