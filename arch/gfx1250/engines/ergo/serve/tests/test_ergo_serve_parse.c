// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* CPU test of sv_parse_request_json (ergo_serve.asm built with -DMUSE_SERVE_TEST_EXPORTS).
 * nasm -f elf64 -DMS_SPX_TP4 -DMUSE_SERVE_TEST_EXPORTS -I.. -I../.. -I<root>/toolchain/isa
 *      -I<root>/arch/gfx1250/runtime -I<root>/tools/prof -I<root>/serving ../ergo_serve.asm -o es.o
 * cc -O1 -no-pie -w test_ergo_serve_parse.c es.o */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
typedef struct { int32_t fd, state, rx_len, body_off, content_len, is_chat, is_stream, is_fsm, max_tokens, prompt_len, sched_slot, radix_hit; uint64_t req_id, t_start; int32_t ignore_eos, cancel; float temperature, top_p; uint64_t seed; int32_t has_seed, pad; } ConnMeta;
extern ConnMeta sv_conns[];
extern char *sv_rx_bufs_ptr; extern uint32_t *sv_tok_bufs_ptr;
extern int sv_parse_request_json(int);
/* stubs */
#define STUB(n) void n(void){}
STUB(cb_df_overlap_fn) STUB(ergo_sample_init) STUB(ergo_sample_hook) STUB(ergo_cb_dflash2_step) STUB(ergo_cb_forward) STUB(ergo_cb_init) STUB(kfd_mgpu_alloc_shared) STUB(kfd_mgpu_sync_all) STUB(kv_pool_init) STUB(muse_print_dec) STUB(muse_print_str) STUB(plasm_http_listen_tcp) STUB(plasm_http_write_all) STUB(plasm_sys_accept4) STUB(plasm_sys_close) STUB(plasm_sys_epoll_create1) STUB(plasm_sys_epoll_ctl) STUB(plasm_sys_epoll_wait) STUB(plasm_sys_read) STUB(plasm_sys_setsockopt) STUB(prof_host_begin) STUB(prof_host_end) STUB(radix_init) STUB(radix_match_prefix) STUB(sched_build_batch) STUB(sched_cancel_req) STUB(sched_init) STUB(sched_reap_finished) STUB(sched_step_complete) STUB(sched_submit_req)
uint64_t g_dflash2_dir, g_prof_on, ergo_cb_sample_hook, g_kern_dir; uint32_t g_n_gpus;
static int run(const char *body){
  char *rx = sv_rx_bufs_ptr; int n = strlen(body);
  memcpy(rx, "POST /v1/completions HTTP/1.1\r\n\r\n", 33); memcpy(rx+33, body, n); rx[33+n]=0;
  sv_conns[0].body_off=33; sv_conns[0].rx_len=33+n;
  return sv_parse_request_json(0);
}
int main(void){
  if(sizeof(ConnMeta)!=96){printf("ConnMeta size %zu\n",sizeof(ConnMeta));return 1;}
  sv_rx_bufs_ptr = calloc(1, 1<<20); sv_tok_bufs_ptr = calloc(4, 1<<20);
  struct { const char *b; } t[] = {
    {"{\"prompt_token_ids\":[2,100,262143],\"max_tokens\":32,\"stream\":true}"},
    {"{\"prompt_token_ids\":[2,5],\"temperature\": 0.7,\"top_p\":0.99,\"seed\":-12345678901}"},
    {"{\"prompt_token_ids\":[2,5],\"temperature\":0,\"top_p\":1}"},
    {"{\"prompt_token_ids\":[2,5],\"temperature\":1.5e-1,\"top_p\":5E-1,\"seed\":null}"},
    {"{\"prompt_token_ids\":[2,5],\"temperature\":-1}"},
    {"{\"prompt_token_ids\":[2,5],\"top_p\":0}"},
    {"{\"prompt_token_ids\":[2,5],\"top_p\":1.01}"},
    {"{\"prompt_token_ids\":[2,262144]}"},
    {"{\"prompt\":\"hello\"}"},
    {"{\"prompt_token_ids\":[]}"},
    {"{\"prompt_token_ids\":[2,5],\"temperature\":null,\"ignore_eos\":true,\"response_format\":{\"type\":\"json_object\"}}"},
  };
  for(unsigned i=0;i<sizeof t/sizeof t[0];i++){
    int rc = run(t[i].b);
    ConnMeta *c=&sv_conns[0];
    printf("rc=%d len=%d max=%d st=%d T=%.6g top_p=%.6g seed=%lld has=%d ie=%d fsm=%d toks=%u,%u,%u  <- %s\n",rc,c->prompt_len,c->max_tokens,c->is_stream,c->temperature,c->top_p,(long long)c->seed,c->has_seed,c->ignore_eos,c->is_fsm,sv_tok_bufs_ptr[0],sv_tok_bufs_ptr[1],sv_tok_bufs_ptr[2],t[i].b);
  }
  return 0;
}
