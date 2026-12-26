// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// arch/gfx1100/tests/p1/hsa_ref.c - known-good comparison for P1: the same k_add1 kernel dispatched
// through ROCr's HSA runtime (AQL queue) on the same chip.
// Compare ROCr's dispatch and CPU-visible VRAM with Plasm's raw PM4 path on the same gfx11.0 dGPU.
// Build: gcc -O1 -I/opt/rocm/include hsa_ref.c -L/opt/rocm/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/lib
// Run: ./hsa_ref build/k_add1.so [n_dispatch]
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <elf.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(x) do { hsa_status_t s_ = (x); if (s_ != HSA_STATUS_SUCCESS) { \
    const char *m_ = 0; hsa_status_string(s_, &m_); \
    fprintf(stderr, "HSA FAIL %s:%d %s -> 0x%x %s\n", __FILE__, __LINE__, #x, s_, m_ ? m_ : ""); \
    exit(3); } } while (0)

static hsa_agent_t gpu, cpu;
static hsa_region_t kernarg_region;
static hsa_amd_memory_pool_t coarse_pool;   // GPU agent pool (VRAM)
static int have_pool;
static uint32_t wanted_domain = UINT32_MAX, wanted_bdf = UINT32_MAX;

// ROCr 7.2 libhsakmt/topology.c:804-810 renumbers nodes when some are inaccessible.
// Match the physical PCI address instead (topology.c:1187-1190; amd_gpu_agent.cpp:1550,1587).
static void select_node(const char *node) {
  char path[128], line[256];
  unsigned long index = strtoul(node, NULL, 10);
  if (node[strspn(node, "0123456789")] || index > UINT32_MAX) {
    fprintf(stderr, "invalid PLASM_KFD_NODE\n"); exit(3);
  }
  snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%lu/properties", index);
  FILE *props = fopen(path, "r");
  if (!props) { perror(path); exit(3); }
  uint32_t target = 0;
  while (fgets(line, sizeof line, props)) {
    sscanf(line, "gfx_target_version %u", &target);
    sscanf(line, "domain %u", &wanted_domain);
    sscanf(line, "location_id %u", &wanted_bdf);
  }
  fclose(props);
  if (target < 110000 || target > 110099 || wanted_domain == UINT32_MAX || wanted_bdf == UINT32_MAX) {
    fprintf(stderr, "not a gfx11.0 GPU: %s\n", path); exit(3);
  }
}

static hsa_status_t find_agents(hsa_agent_t a, void *d) {
  (void)d;
  hsa_device_type_t t;
  hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
  if (t == HSA_DEVICE_TYPE_GPU && !gpu.handle) {
    char name[64];
    CHECK(hsa_agent_get_info(a, HSA_AGENT_INFO_NAME, name));
    if (wanted_bdf != UINT32_MAX) {
      uint32_t domain, bdf;
      CHECK(hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain));
      CHECK(hsa_agent_get_info(a, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf));
      if (domain != wanted_domain || bdf != wanted_bdf) return HSA_STATUS_SUCCESS;
    }
    if (!strcmp(name, "gfx1100") || !strcmp(name, "gfx1101") || !strcmp(name, "gfx1102")) gpu = a;
  }
  if (t == HSA_DEVICE_TYPE_CPU && !cpu.handle) cpu = a;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_kernarg(hsa_region_t r, void *d) {
  (void)d;
  uint32_t f;
  hsa_region_get_info(r, HSA_REGION_INFO_GLOBAL_FLAGS, &f);
  if (f & HSA_REGION_GLOBAL_FLAG_KERNARG) { kernarg_region = r; return HSA_STATUS_INFO_BREAK; }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_pool(hsa_amd_memory_pool_t p, void *d) {
  (void)d;
  hsa_amd_segment_t seg;
  uint32_t f;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &f);
  if (f & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) { coarse_pool = p; have_pool = 1; return HSA_STATUS_INFO_BREAK; }
  return HSA_STATUS_SUCCESS;
}

int main(int argc, char **argv) {
  const char *path = argc > 1 ? argv[1] : "build/k_add1.so";
  uint32_t n = argc > 2 ? (uint32_t)atoi(argv[2]) : 1000;
  int gap_s = argc > 3 ? atoi(argv[3]) : 0;   // idle gap (s) after n/2 dispatches: tests wake from GFXOFF
  const char *node = getenv("PLASM_KFD_NODE");
  if (node && *node) select_node(node);
  CHECK(hsa_init());
  CHECK(hsa_iterate_agents(find_agents, NULL));
  if (!gpu.handle || !cpu.handle) { fprintf(stderr, "no visible gfx11.0 GPU or CPU agent\n"); return 3; }
  char name[64] = {0};
  hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name);
  printf("HSA agent %s\n", name);
  hsa_agent_iterate_regions(gpu, find_kernarg, NULL);
  hsa_amd_agent_iterate_memory_pools(gpu, find_pool, NULL);
  if (!kernarg_region.handle || !have_pool) { fprintf(stderr, "no kernarg region or coarse pool\n"); return 3; }

  FILE *f = fopen(path, "rb");
  if (!f) { perror(path); return 3; }
  fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
  char *co = malloc(sz);
  if (fread(co, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read\n"); return 3; }
  fclose(f);
  // ROCr checks the exact ELF target. For k_add1 only, assembling for gfx1101/1102
  // changes just e_flags (llvm/BinaryFormat/ELF.h:624-630). Retag the in-memory
  // copy, leaving the code, descriptor and the Plasm build unchanged.
  Elf64_Ehdr *elf = (Elf64_Ehdr *)co;
  if (sz >= (long)sizeof(*elf) && elf->e_machine == EM_AMDGPU && elf->e_flags == 0x41) {
    if (!strcmp(name, "gfx1101")) elf->e_flags = 0x46;
    if (!strcmp(name, "gfx1102")) elf->e_flags = 0x47;
  }
  hsa_code_object_reader_t rd;
  CHECK(hsa_code_object_reader_create_from_memory(co, sz, &rd));
  hsa_executable_t exe;
  CHECK(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, NULL, &exe));
  CHECK(hsa_executable_load_agent_code_object(exe, gpu, rd, NULL, NULL));
  CHECK(hsa_executable_freeze(exe, NULL));
  hsa_executable_symbol_t sym;
  CHECK(hsa_executable_get_symbol_by_name(exe, "k_add1.kd", &gpu, &sym));
  uint64_t kobj;
  CHECK(hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj));

  uint32_t *buf;
  CHECK(hsa_amd_memory_pool_allocate(coarse_pool, 8192, 0, (void **)&buf));
  CHECK(hsa_amd_agents_allow_access(1, &cpu, NULL, buf));
  memset(buf, 0, 8192);
  uint64_t *karg;
  CHECK(hsa_memory_allocate(kernarg_region, 64, (void **)&karg));
  karg[0] = (uint64_t)(uintptr_t)buf;

  hsa_queue_t *q;
  CHECK(hsa_queue_create(gpu, 1024, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX, UINT32_MAX, &q));
  hsa_signal_t sig;
  CHECK(hsa_signal_create(1, 0, NULL, &sig));

  for (uint32_t i = 0; i < n; i++) {
    if (gap_s && i == n / 2) { printf("idle %d s\n", gap_s); fflush(stdout); sleep(gap_s); }
    uint64_t idx = hsa_queue_add_write_index_relaxed(q, 1);
    hsa_kernel_dispatch_packet_t *p = (hsa_kernel_dispatch_packet_t *)q->base_address + (idx & (q->size - 1));
    memset((char *)p + 4, 0, sizeof(*p) - 4);
    p->workgroup_size_x = 256; p->workgroup_size_y = 1; p->workgroup_size_z = 1;
    p->grid_size_x = 2048; p->grid_size_y = 1; p->grid_size_z = 1;
    p->kernel_object = kobj;
    p->kernarg_address = karg;
    p->completion_signal = sig;
    hsa_signal_store_relaxed(sig, 1);
    uint16_t hdr = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                   (1 << HSA_PACKET_HEADER_BARRIER) |
                   (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                   (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    uint32_t setup = 1u << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    __atomic_store_n((uint32_t *)p, hdr | (setup << 16), __ATOMIC_RELEASE);
    hsa_signal_store_screlease(q->doorbell_signal, idx);
    if (hsa_signal_wait_scacquire(sig, HSA_SIGNAL_CONDITION_LT, 1, 5000000000ull, HSA_WAIT_STATE_BLOCKED) != 0) {
      fprintf(stderr, "HSA REF TIMEOUT at dispatch %u\n", i);
      return 4;
    }
  }
  for (int i = 0; i < 2048; i++)
    if (buf[i] != n) { printf("HSA REF FAIL index %d value %u want %u\n", i, buf[i], n); return 5; }
  printf("HSA REF PASS: k_add1 x %u dispatches, 2048/2048 dwords = %u (ROCr AQL, same kernel)\n", n, n);
  return 0;
}
