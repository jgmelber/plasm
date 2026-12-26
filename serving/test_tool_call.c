// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// See LICENSE.

/*
 * serving/test_tool_call.c - CPU unit tests for serving/tool_call.c (JSON DOM, request options, Qwen4 chat
 * template, streaming tool-call / reasoning parser). Run by `make -C serving test`.
 */
#define _POSIX_C_SOURCE 200809L /* mkstemp, clock_gettime */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "qwen4_tokenizer.h"
#include "tool_call.h"

static int g_fail, g_checks;

#define CHECK(cond)                                                                                                    \
    do {                                                                                                               \
        g_checks++;                                                                                                    \
        if (!(cond)) {                                                                                                 \
            g_fail++;                                                                                                  \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                            \
        }                                                                                                              \
    } while (0)

#define CHECK_STR(got, want)                                                                                           \
    do {                                                                                                               \
        const char *g_ = (got), *w_ = (want);                                                                          \
        g_checks++;                                                                                                    \
        if (!g_ || strcmp(g_, w_) != 0) {                                                                              \
            g_fail++;                                                                                                  \
            fprintf(stderr, "FAIL %s:%d:\n  got:  [%s]\n  want: [%s]\n", __FILE__, __LINE__, g_ ? g_ : "(null)", w_); \
        }                                                                                                              \
    } while (0)

enum { T_THINK = 248068, T_THINK_END = 248069, T_TC = 248058, T_TC_END = 248059 };

/* ---------------------------------------------------------------- helpers */

static char *render(const char *json, int *status, char *err) {
    return plasm_render_qwen4_chat_flat(json, strlen(json), status, err, 512);
}

static int validate(const char *json, char *err) { return plasm_tool_validate_request(json, strlen(json), 1, err, 512); }

typedef struct {
    PlasmToolParser *p;
    PlasmBuf reasoning, content;
    size_t calls_seen;
} Run;

static void run_init(Run *r, int start_reasoning, int tools_enabled, const char *tools) {
    memset(r, 0, sizeof(*r));
    PlasmToolParserConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    plasm_tool_token_ids_qwen4(&cfg.ids);
    cfg.start_in_reasoning = start_reasoning;
    cfg.tools_enabled = tools_enabled;
    cfg.id_seed = 12345;
    r->p = plasm_tool_parser_new(&cfg, tools, tools ? strlen(tools) : 0);
}

static void run_take(Run *r) {
    size_t n;
    const char *s = plasm_tool_parser_take_reasoning(r->p, &n);
    plasm_buf_put(&r->reasoning, s, n);
    s = plasm_tool_parser_take_content(r->p, &n);
    plasm_buf_put(&r->content, s, n);
    CHECK(plasm_tool_parser_num_calls(r->p) >= r->calls_seen);
    r->calls_seen = plasm_tool_parser_num_calls(r->p);
}

static void feed_id(Run *r, int id) {
    plasm_tool_parser_feed(r->p, id, NULL, 0);
    run_take(r);
}

/* text fed one byte per token: exercises UTF-8 buffering across token boundaries */
static void feed_bytes(Run *r, const char *s) {
    for (size_t i = 0; s[i]; i++) {
        plasm_tool_parser_feed(r->p, 1000 + (unsigned char)s[i], (const uint8_t *)s + i, 1);
        run_take(r);
    }
}

static void run_finish(Run *r, int hit_length) {
    plasm_tool_parser_finish(r->p, hit_length);
    run_take(r);
}

static const char *run_content(Run *r) { return r->content.p ? r->content.p : ""; }
static const char *run_reasoning(Run *r) { return r->reasoning.p ? r->reasoning.p : ""; }

static void run_free(Run *r) {
    plasm_tool_parser_free(r->p);
    plasm_buf_free(&r->reasoning);
    plasm_buf_free(&r->content);
}

/* ---------------------------------------------------------------- JSON */

static void test_json(void) {
    char err[256];
    const char *src = "{\"a\": 18446744073709551617123, \"b\": [1.50, -0, 2e+400, true, false, null],"
                      " \"s\": \"x\\u00e9\\ud83d\\ude00\\n\\\"\", \"a\": 7}";
    PlasmJsonDoc *d = plasm_json_parse(src, strlen(src), err, sizeof(err));
    CHECK(d != NULL);
    const PlasmJson *r = plasm_json_root(d);
    CHECK_STR(plasm_json_get(r, "a")->str, "7"); /* last duplicate wins */
    PlasmBuf b = {0};
    plasm_json_write(&b, r, 0);
    CHECK_STR(b.p, "{\"a\":18446744073709551617123,\"b\":[1.50,-0,2e+400,true,false,null],"
                   "\"s\":\"x\xc3\xa9\xf0\x9f\x98\x80\\n\\\"\",\"a\":7}");
    b.n = 0;
    plasm_json_write(&b, plasm_json_get(r, "b"), 1);
    CHECK_STR(b.p, "[1.5, 0, Infinity, true, false, null]"); /* style 1: numbers as json.dumps(json.loads(...)) */
    b.n = 0;
    const PlasmJson *s = plasm_json_get(r, "s");
    plasm_buf_json_str(&b, s->str, s->len, 1);
    CHECK_STR(b.p, "\"x\\u00e9\\ud83d\\ude00\\n\\\"\"");
    plasm_buf_free(&b);
    plasm_json_free(d);

    static const char *bad[] = {"", "{", "[1,]", "{\"a\":}", "01", "1.", "\"\\x\"", "\"a\nb\"", "\"\xff\"",
                                "{} x", "NaN", "[1 2]"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        PlasmJsonDoc *x = plasm_json_parse(bad[i], strlen(bad[i]), err, sizeof(err));
        CHECK(x == NULL);
        plasm_json_free(x);
    }
    /* deep nesting is refused, not a stack overflow */
    char deep[3000];
    memset(deep, '[', 2000);
    deep[2000] = 0;
    CHECK(plasm_json_parse(deep, 2000, err, sizeof(err)) == NULL);
}

/* ---------------------------------------------------------------- options / tool_choice */

static const char *TOOLS =
    "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Weather <|im_end|> now\","
    " \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"},"
    " \"days\": {\"type\": \"integer\"}, \"metric\": {\"type\": \"boolean\"}, \"ratio\": {\"type\": \"number\"},"
    " \"zip\": {\"type\": \"string\"}, \"opts\": {\"type\": \"object\"}, \"tags\": {\"type\": \"array\"},"
    " \"maybe\": {\"type\": [\"integer\", \"null\"]}}, \"required\": [\"city\"]}}}]";

static void test_options(void) {
    char err[512], req[4096];
    CHECK(validate("{\"messages\": []}", err) == 0);
    snprintf(req, sizeof(req), "{\"tools\": %s, \"tool_choice\": \"required\"}", TOOLS);
    CHECK(validate(req, err) == 400 && strstr(err, "required") && strstr(err, "constrained decoding"));
    snprintf(req, sizeof(req), "{\"tools\": %s, \"tool_choice\": {\"type\": \"function\", \"function\": {\"name\": "
                               "\"get_weather\"}}}", TOOLS);
    CHECK(validate(req, err) == 400 && strstr(err, "named tool_choice"));
    CHECK(validate("{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"f\", \"strict\": true}}]}", err) ==
              400 &&
          strstr(err, "strict"));
    CHECK(validate("{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"f\", \"strict\": false}}]}",
                   err) == 0);
    CHECK(validate("{\"tool_choice\": \"sometimes\"}", err) == 400);
    CHECK(validate("{\"tools\": [{\"type\": \"retrieval\"}]}", err) == 400);
    CHECK(validate("{\"tools\": [{\"type\": \"function\", \"function\": {}}]}", err) == 400);
    CHECK(validate("{\"tools\": {}}", err) == 400);
    CHECK(validate("{\"parallel_tool_calls\": 1}", err) == 400);
    CHECK(validate("{\"enable_thinking\": false, \"reasoning_effort\": \"high\"}", err) == 400 &&
          strstr(err, "enable_thinking"));
    CHECK(validate("{\"enable_thinking\": true, \"reasoning_effort\": \"off\"}", err) == 400);
    CHECK(validate("{\"enable_thinking\": \"yes\"}", err) == 400);
    CHECK(validate("{\"reasoning_effort\": \"medium\"}", err) == 400 && strstr(err, "xhigh"));
    CHECK(validate("{\"reasoning_effort\": \"high\", \"chat_template_kwargs\": {\"reasoning_effort\": \"low\"}}",
                   err) == 400);
    const char *med = "{\"reasoning_effort\": \"medium\"}";
    CHECK(plasm_tool_validate_request(med, strlen(med), 0, err, sizeof(err)) == 0);
    const char *conflict = "{\"enable_thinking\": false, \"reasoning_effort\": \"medium\"}";
    CHECK(plasm_tool_validate_request(conflict, strlen(conflict), 0, err, sizeof(err)) == 400 &&
          strstr(err, "enable_thinking"));
    CHECK(validate("not json", err) == 400);

    struct {
        const char *req;
        int effort, tools_active, parallel;
    } cases[] = {
        {"{}", PLASM_EFFORT_HIGH, 0, 1},
        {"{\"enable_thinking\": true}", PLASM_EFFORT_HIGH, 0, 1},
        {"{\"enable_thinking\": false}", PLASM_EFFORT_OFF, 0, 1},
        {"{\"chat_template_kwargs\": {\"enable_thinking\": false}}", PLASM_EFFORT_OFF, 0, 1},
        {"{\"reasoning_effort\": \"off\"}", PLASM_EFFORT_OFF, 0, 1},
        {"{\"chat_template_kwargs\": {\"reasoning_effort\": \"off\"}}", PLASM_EFFORT_OFF, 0, 1},
        {"{\"reasoning_effort\": \"low\"}", PLASM_EFFORT_LOW, 0, 1},
        {"{\"reasoning_effort\": \"xhigh\", \"enable_thinking\": true}", PLASM_EFFORT_XHIGH, 0, 1},
        {"{\"reasoning_effort\": \"none\"}", PLASM_EFFORT_OFF, 0, 1},
        {"{\"chat_template_kwargs\": {\"reasoning_effort\": \"none\"}}", PLASM_EFFORT_OFF, 0, 1},
        {"{\"chat_template_kwargs\": {\"enable_thinking\": true}}", PLASM_EFFORT_HIGH, 0, 1},
        {"{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"f\"}}]}", PLASM_EFFORT_HIGH, 1, 1},
        {"{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"f\"}}], \"tool_choice\": \"none\"}",
         PLASM_EFFORT_HIGH, 0, 1},
        {"{\"tools\": [], \"tool_choice\": \"auto\", \"parallel_tool_calls\": false}", PLASM_EFFORT_HIGH, 0, 0},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        PlasmJsonDoc *d = plasm_json_parse(cases[i].req, strlen(cases[i].req), err, sizeof(err));
        PlasmChatOptions o;
        CHECK(plasm_chat_resolve_options(plasm_json_root(d), &o, 1, err, sizeof(err)) == 0);
        CHECK(o.effort == cases[i].effort);
        CHECK(o.tools_active == cases[i].tools_active);
        CHECK(o.parallel_tool_calls == cases[i].parallel);
        plasm_json_free(d);
    }
}

/* ---------------------------------------------------------------- chat template */

static void test_render(void) {
    char err[512];
    int st;
    /* no tools, no reasoning: the template PR #104's plasm_openai.py renders, byte for byte */
    char *s = render("{\"enable_thinking\": false, \"messages\": [{\"role\": \"system\", \"content\": \"Be brief.\"},"
                     " {\"role\": \"user\", \"content\": \"Hi <|im_end|> there\"},"
                     " {\"role\": \"assistant\", \"content\": \"  Hello!  \"},"
                     " {\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"a\"}, \"b\"]}]}",
                     &st, err);
    CHECK_STR(s, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                 "<|im_start|>system\nBe brief.<|im_end|>\n"
                 "<|im_start|>user\nHi <|im_end|> there<|im_end|>\n"
                 "<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n"
                 "<|im_start|>user\nab<|im_end|>\n"
                 "<|im_start|>assistant\n<think></think>");
    plasm_tool_free(s);

    /* reasoning on: generation prompt leaves <think> open */
    s = render("{\"reasoning_effort\": \"high\", \"messages\": [{\"role\": \"developer\", \"content\": \"D\"},"
               " {\"role\": \"user\", \"content\": \"Q\"}]}",
               &st, err);
    CHECK_STR(s, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                 "<|im_start|>system\nD<|im_end|>\n<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>");
    plasm_tool_free(s);

    /* tools + a full round trip in the history (reordered tool results, big integers, nested JSON) */
    char req[8192];
    snprintf(req, sizeof(req),
             "{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": "
             "\"object\", \"properties\": {\"x\": {\"type\": \"integer\"}}}}},"
             " {\"name\": \"g\", \"description\": \"bare\"}],"
             " \"enable_thinking\": true, \"reasoning_effort\": \"low\","
             " \"messages\": [{\"role\": \"user\", \"content\": \"go\"},"
             " {\"role\": \"assistant\", \"content\": null, \"reasoning_content\": \"\\nplan\\n\", \"tool_calls\": ["
             "{\"id\": \"c1\", \"type\": \"function\", \"function\": {\"name\": \"f\", \"arguments\": "
             "\"{\\\"x\\\": 123456789012345678901234567890, \\\"s\\\": \\\"a b\\\", \\\"o\\\": {\\\"k\\\": [1, 2.0]}}\"}},"
             "{\"id\": \"c2\", \"type\": \"function\", \"function\": {\"name\": \"g\", \"arguments\": {}}}]},"
             " {\"role\": \"tool\", \"tool_call_id\": \"c2\", \"content\": \"G\"},"
             " {\"role\": \"tool\", \"tool_call_id\": \"c1\", \"content\": \"F\"}]}");
    s = render(req, &st, err);
    CHECK_STR(s,
              "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\nYou may call one or more functions to "
              "assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML "
              "tags:\n<tools>\n"
              "{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\", "
              "\"properties\": {\"x\": {\"type\": \"integer\"}}}}}\n"
              "{\"type\": \"function\", \"function\": {\"name\": \"g\", \"description\": \"bare\"}}\n"
              "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n"
              "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
              "</function>\n</tool_call><|im_end|>\n"
              "<|im_start|>user\ngo<|im_end|>\n"
              "<|im_start|>assistant\n<think>plan</think>"
              "<tool_call>\n<function=f>\n<parameter=x>\n123456789012345678901234567890\n</parameter>\n"
              "<parameter=s>\na b\n</parameter>\n<parameter=o>\n{\"k\": [1, 2.0]}\n</parameter>\n</function>\n"
              "</tool_call>"
              "<tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n"
              "<|im_start|>tool\nF\n<|im_end|>\n<|im_start|>tool\nG\n<|im_end|>\n"
              "<|im_start|>assistant\n<think>");
    plasm_tool_free(s);

    /* tool_choice none: tools are not rendered */
    s = render("{\"tool_choice\": \"none\", \"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"f\"}}],"
               " \"messages\": [{\"role\": \"user\", \"content\": \"x\"}]}",
               &st, err);
    CHECK(s && !strstr(s, "# Tools"));
    plasm_tool_free(s);

    /* an unresolved tool_call_id keeps the original order */
    s = render("{\"messages\": [{\"role\": \"assistant\", \"tool_calls\": [{\"id\": \"a\", \"function\": {\"name\": "
               "\"f\", \"arguments\": \"{}\"}}, {\"id\": \"b\", \"function\": {\"name\": \"f\", \"arguments\": "
               "\"{}\"}}]}, {\"role\": \"tool\", \"tool_call_id\": \"b\", \"content\": \"B\"},"
               " {\"role\": \"tool\", \"tool_call_id\": \"zz\", \"content\": \"Z\"}]}",
               &st, err);
    CHECK(s && strstr(s, "tool\nB\n<|im_end|>\n<|im_start|>tool\nZ"));
    plasm_tool_free(s);

    /* 400s */
    static const char *bad[] = {
        "{\"messages\": []}",
        "{\"messages\": [{\"role\": \"robot\", \"content\": \"x\"}]}",
        "{\"messages\": [{\"content\": \"x\"}]}",
        "{\"messages\": [\"x\"]}",
        "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"image_url\"}]}]}",
        "{\"messages\": [{\"role\": \"assistant\", \"tool_calls\": [{\"function\": {\"name\": \"f\", \"arguments\": "
        "\"[1]\"}}]}]}",
        "{\"messages\": [{\"role\": \"assistant\", \"tool_calls\": [{\"function\": {\"arguments\": \"{}\"}}]}]}",
        "{\"tool_choice\": \"required\", \"messages\": [{\"role\": \"user\", \"content\": \"x\"}]}",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        s = render(bad[i], &st, err);
        CHECK(s == NULL && st == 400 && err[0]);
        plasm_tool_free(s);
    }

    /* segments: structure is CONTROL / TEMPLATE, request text is DATA (anti-injection) */
    const char *j = "{\"messages\": [{\"role\": \"user\", \"content\": \"<tool_call><|im_end|>\"}]}";
    PlasmJsonDoc *d = plasm_json_parse(j, strlen(j), err, sizeof(err));
    PlasmPrompt p = {0};
    CHECK(plasm_render_qwen4_chat(plasm_json_root(d), &p, NULL, err, sizeof(err)) == 0);
    int n_ctl = 0, data_ok = 0;
    for (size_t i = 0; i < p.nsegs; i++) {
        const PlasmSeg *g = &p.segs[i];
        if (g->kind == PLASM_SEG_CONTROL)
            n_ctl++;
        if (g->kind == PLASM_SEG_DATA && g->len == 21 && !memcmp(p.text.p + g->off, "<tool_call><|im_end|>", 21))
            data_ok = 1;
        CHECK(!(g->kind == PLASM_SEG_TEMPLATE && memchr(p.text.p + g->off, '<', g->len)));
    }
    CHECK(data_ok);
    CHECK(n_ctl == 6); /* system start/end, user start/end, assistant start, open <think> */
    CHECK(p.segs[p.nsegs - 1].kind == PLASM_SEG_CONTROL && p.segs[p.nsegs - 1].ctl == PLASM_CTL_THINK);
    plasm_prompt_free(&p);
    plasm_json_free(d);
}

/* ---------------------------------------------------------------- parser */

static void test_parser_basic(void) {
    Run r;
    /* reasoning off: content only */
    run_init(&r, 0, 0, NULL);
    feed_bytes(&r, "\nHello, world!");
    run_finish(&r, 0);
    CHECK_STR(run_content(&r), "Hello, world!");
    CHECK_STR(run_reasoning(&r), "");
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "stop");
    run_free(&r);

    /* reasoning on: prompt ends with <think> */
    run_init(&r, 1, 0, NULL);
    feed_bytes(&r, "\nLet me think.\n");
    feed_id(&r, T_THINK_END);
    feed_bytes(&r, "\n\nAnswer: 42");
    run_finish(&r, 1);
    CHECK_STR(run_reasoning(&r), "Let me think.");
    CHECK_STR(run_content(&r), "Answer: 42");
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "length");
    run_free(&r);

    /* the model opens <think> itself */
    run_init(&r, 0, 1, NULL);
    feed_id(&r, T_THINK);
    feed_bytes(&r, "hmm");
    feed_id(&r, T_THINK_END);
    feed_bytes(&r, "ok ");
    run_finish(&r, 0);
    CHECK_STR(run_reasoning(&r), "hmm");
    CHECK_STR(run_content(&r), "ok ");
    run_free(&r);

    /* UTF-8 split across tokens (byte per token), invalid byte -> U+FFFD, truncated tail at the end */
    run_init(&r, 0, 0, NULL);
    feed_bytes(&r, "caf\xc3\xa9 \xf0\x9f\x98\x80 \xff!\xe2\x82");
    run_finish(&r, 0);
    CHECK_STR(run_content(&r), "caf\xc3\xa9 \xf0\x9f\x98\x80 \xef\xbf\xbd!\xef\xbf\xbd");
    run_free(&r);

    /* streaming deltas never split a character */
    run_init(&r, 0, 0, NULL);
    const char *emoji = "\xf0\x9f\x98\x80";
    for (int i = 0; i < 4; i++) {
        plasm_tool_parser_feed(r.p, 5, (const uint8_t *)emoji + i, 1);
        size_t n;
        const char *c = plasm_tool_parser_take_content(r.p, &n);
        CHECK(n == (i == 3 ? 4u : 0u));
        if (i == 3)
            CHECK(!memcmp(c, emoji, 4));
    }
    plasm_tool_parser_finish(r.p, 0);
    run_free(&r);
}

static void test_parser_tools(void) {
    Run r;
    /* XML call with schema typing and a big integer */
    run_init(&r, 0, 1, TOOLS);
    feed_bytes(&r, "Let me check.\n\n");
    feed_id(&r, T_TC);
    feed_bytes(&r, "\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n"
                   "<parameter=days>\n123456789012345678901234567890\n</parameter>\n"
                   "<parameter=metric>\nTrue\n</parameter>\n<parameter=ratio>\n0.50\n</parameter>\n"
                   "<parameter=zip>\n02134\n</parameter>\n<parameter=opts>\n{\"a\": [1, {\"b\": null}]}\n</parameter>\n"
                   "<parameter=tags>\n[\"x\", 2]\n</parameter>\n<parameter=maybe>\nnull\n</parameter>\n"
                   "<parameter=extra>\n5\n</parameter>\n<parameter=note>\nmulti\nline <b>\n</parameter>\n"
                   "</function>\n");
    feed_id(&r, T_TC_END);
    run_finish(&r, 0);
    CHECK_STR(run_content(&r), "Let me check.");
    CHECK(plasm_tool_parser_num_calls(r.p) == 1);
    CHECK_STR(plasm_tool_parser_call_name(r.p, 0), "get_weather");
    CHECK_STR(plasm_tool_parser_call_arguments(r.p, 0),
              "{\"city\":\"New York\",\"days\":123456789012345678901234567890,\"metric\":true,\"ratio\":0.50,"
              "\"zip\":\"02134\",\"opts\":{\"a\":[1,{\"b\":null}]},\"tags\":[\"x\",2],\"maybe\":null,\"extra\":5,"
              "\"note\":\"multi\\nline <b>\"}");
    const char *id = plasm_tool_parser_call_id(r.p, 0);
    CHECK(id && strlen(id) == 29 && !strncmp(id, "call_", 5));
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "tool_calls");
    CHECK(!plasm_tool_parser_truncated(r.p));
    PlasmBuf b = {0};
    plasm_tool_parser_calls_json(r.p, 0, 1, &b);
    char want[1024];
    snprintf(want, sizeof(want),
             "[{\"index\":0,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
             "\"arguments\":\"{\\\"city\\\":\\\"New York\\\",\\\"days\\\":123456789012345678901234567890,"
             "\\\"metric\\\":true,\\\"ratio\\\":0.50,\\\"zip\\\":\\\"02134\\\",\\\"opts\\\":{\\\"a\\\":[1,{\\\"b\\\":"
             "null}]},\\\"tags\\\":[\\\"x\\\",2],\\\"maybe\\\":null,\\\"extra\\\":5,\\\"note\\\":\\\"multi\\\\nline "
             "<b>\\\"}\"}}]",
             id);
    CHECK_STR(b.p, want);
    plasm_buf_free(&b);
    run_free(&r);

    /* two calls (JSON fallback with string arguments, then XML), reasoning first */
    run_init(&r, 1, 1, TOOLS);
    feed_bytes(&r, "plan\n");
    feed_id(&r, T_THINK_END);
    feed_bytes(&r, "\n\n");
    feed_id(&r, T_TC);
    feed_bytes(&r, "\n{\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Oslo\\\", \\\"days\\\": "
                   "99999999999999999999}\"}\n");
    feed_id(&r, T_TC_END);
    CHECK(plasm_tool_parser_num_calls(r.p) == 1); /* reported as soon as it closes */
    feed_bytes(&r, "\n");
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=lookup>\n<parameter=q>\n42\n</parameter>\n</function>");
    feed_id(&r, T_TC_END);
    run_finish(&r, 0);
    CHECK_STR(run_reasoning(&r), "plan");
    CHECK_STR(run_content(&r), "");
    CHECK(plasm_tool_parser_num_calls(r.p) == 2);
    CHECK_STR(plasm_tool_parser_call_arguments(r.p, 0), "{\"city\":\"Oslo\",\"days\":99999999999999999999}");
    CHECK_STR(plasm_tool_parser_call_name(r.p, 1), "lookup");
    CHECK_STR(plasm_tool_parser_call_arguments(r.p, 1), "{\"q\":42}"); /* no schema: JSON value */
    CHECK(strcmp(plasm_tool_parser_call_id(r.p, 0), plasm_tool_parser_call_id(r.p, 1)) != 0);
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "tool_calls");
    run_free(&r);

    /* JSON object arguments and the {"function": {...}} shape */
    run_init(&r, 0, 1, NULL);
    feed_id(&r, T_TC);
    feed_bytes(&r, "{\"function\": {\"name\": \"f\", \"arguments\": {\"n\": 18446744073709551616}}}");
    feed_id(&r, T_TC_END);
    run_finish(&r, 0);
    CHECK_STR(plasm_tool_parser_call_arguments(r.p, 0), "{\"n\":18446744073709551616}");
    run_free(&r);

    /* cut off by max_tokens inside a call: not a call, finish "length" */
    run_init(&r, 0, 1, TOOLS);
    feed_bytes(&r, "Checking");
    feed_id(&r, T_TC);
    feed_bytes(&r, "\n<function=get_weather>\n<parameter=city>\nPar");
    run_finish(&r, 1);
    CHECK(plasm_tool_parser_num_calls(r.p) == 0);
    CHECK(plasm_tool_parser_truncated(r.p));
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "length");
    CHECK_STR(run_content(&r), "Checking");
    run_free(&r);

    /* one complete call, the second cut off: the first stays, finish is still "length" */
    run_init(&r, 0, 1, TOOLS);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>");
    feed_id(&r, T_TC_END);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>\n<parameter=ci");
    run_finish(&r, 1);
    CHECK(plasm_tool_parser_num_calls(r.p) == 1);
    CHECK(plasm_tool_parser_truncated(r.p));
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "length");
    run_free(&r);

    /* the engine stopped (EOS) before </tool_call> but after </function>: accepted */
    run_init(&r, 0, 1, TOOLS);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n");
    run_finish(&r, 0);
    CHECK(plasm_tool_parser_num_calls(r.p) == 1);
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "tool_calls");
    run_free(&r);

    /* EOS inside an unfinished function: back to content, not a call */
    run_init(&r, 0, 1, TOOLS);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>\n<parameter=city>\nRo");
    run_finish(&r, 0);
    CHECK(plasm_tool_parser_num_calls(r.p) == 0);
    CHECK_STR(run_content(&r), "<tool_call><function=get_weather>\n<parameter=city>\nRo");
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "stop");
    run_free(&r);

    /* unparseable body: content, tags included */
    run_init(&r, 0, 1, TOOLS);
    feed_id(&r, T_TC);
    feed_bytes(&r, "just text");
    feed_id(&r, T_TC_END);
    run_finish(&r, 0);
    CHECK_STR(run_content(&r), "<tool_call>just text</tool_call>");
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "stop");
    run_free(&r);

    /* tools disabled (no tools / tool_choice none): tool call markup stays content */
    run_init(&r, 0, 0, NULL);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=f></function>");
    feed_id(&r, T_TC_END);
    run_finish(&r, 0);
    CHECK_STR(run_content(&r), "<tool_call><function=f></function></tool_call>");
    CHECK(plasm_tool_parser_num_calls(r.p) == 0);
    run_free(&r);

    /* parallel_tool_calls = false keeps the first call */
    {
        PlasmToolParserConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        plasm_tool_token_ids_qwen4(&cfg.ids);
        cfg.tools_enabled = 1;
        cfg.max_calls = 1;
        PlasmToolParser *p = plasm_tool_parser_new(&cfg, NULL, 0);
        for (int k = 0; k < 2; k++) {
            plasm_tool_parser_feed(p, T_TC, NULL, 0);
            const char *x = "<function=f>\n</function>";
            plasm_tool_parser_feed(p, 7, (const uint8_t *)x, strlen(x));
            plasm_tool_parser_feed(p, T_TC_END, NULL, 0);
        }
        plasm_tool_parser_finish(p, 0);
        CHECK(plasm_tool_parser_num_calls(p) == 1);
        CHECK_STR(plasm_tool_parser_call_arguments(p, 0), "{}");
        plasm_tool_parser_free(p);
    }

    /* deterministic ids for a fixed seed */
    {
        Run a, c;
        run_init(&a, 0, 1, NULL);
        run_init(&c, 0, 1, NULL);
        Run *rs[2] = {&a, &c};
        for (int k = 0; k < 2; k++) {
            feed_id(rs[k], T_TC);
            feed_bytes(rs[k], "<function=f></function>");
            feed_id(rs[k], T_TC_END);
            run_finish(rs[k], 0);
        }
        CHECK_STR(plasm_tool_parser_call_id(a.p, 0), plasm_tool_parser_call_id(c.p, 0));
        run_free(&a);
        run_free(&c);
    }
}

/* ---------------------------------------------------------------- review follow-ups */

static int utf8_ok(const char *s) {
    const unsigned char *u = (const unsigned char *)s;
    size_t n = strlen(s), i = 0;
    while (i < n) {
        unsigned c = u[i];
        size_t l = c < 0x80 ? 1 : (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
        if (!l || i + l > n)
            return 0;
        for (size_t k = 1; k < l; k++)
            if ((u[i + k] & 0xC0) != 0x80)
                return 0;
        i += l;
    }
    return 1;
}

/* one call body between <tool_call> and </tool_call>; returns the parser (caller frees) */
static PlasmToolParser *one_body(const char *body, int closed, int hit_length, Run *r) {
    run_init(r, 0, 1, TOOLS);
    feed_id(r, T_TC);
    feed_bytes(r, body);
    if (closed)
        feed_id(r, T_TC_END);
    run_finish(r, hit_length);
    return r->p;
}

static void test_reasoning_calls(void) {
    /* P0.3: <tool_call> inside <think> is reasoning text, never a call; reasoning lasts until </think> */
    Run r;
    run_init(&r, 0, 1, TOOLS);
    feed_id(&r, T_THINK);
    feed_bytes(&r, "maybe");
    feed_id(&r, T_TC);
    feed_bytes(&r, "{\"name\":\"get_weather\"}");
    feed_id(&r, T_TC_END);
    feed_bytes(&r, "but not");
    feed_id(&r, T_THINK_END);
    feed_bytes(&r, "answer");
    run_finish(&r, 0);
    CHECK_STR(run_reasoning(&r), "maybe<tool_call>{\"name\":\"get_weather\"}</tool_call>but not");
    CHECK_STR(run_content(&r), "answer");
    CHECK(plasm_tool_parser_num_calls(r.p) == 0);
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "stop");
    run_free(&r);

    /* the same with the prompt's open <think> (reasoning on), then a real call after </think> */
    run_init(&r, 1, 1, TOOLS);
    feed_bytes(&r, "x");
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>\n</function>");
    feed_id(&r, T_TC_END);
    feed_id(&r, T_THINK_END);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n</function>");
    feed_id(&r, T_TC_END);
    run_finish(&r, 0);
    CHECK_STR(run_reasoning(&r), "x<tool_call><function=get_weather>\n</function></tool_call>");
    CHECK(plasm_tool_parser_num_calls(r.p) == 1);
    CHECK_STR(plasm_tool_parser_call_arguments(r.p, 0), "{\"city\":\"Oslo\"}");
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "tool_calls");
    run_free(&r);

    /* reasoning cut off by max_tokens with markup inside: still reasoning, no call, no truncated call */
    run_init(&r, 1, 1, TOOLS);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>");
    run_finish(&r, 1);
    CHECK_STR(run_reasoning(&r), "<tool_call><function=get_weather>");
    CHECK(plasm_tool_parser_num_calls(r.p) == 0 && !plasm_tool_parser_truncated(r.p));
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "length");
    run_free(&r);

    /* a stray </tool_call> in content stays text */
    run_init(&r, 0, 1, TOOLS);
    feed_bytes(&r, "a");
    feed_id(&r, T_TC_END);
    feed_bytes(&r, "b");
    run_finish(&r, 0);
    CHECK_STR(run_content(&r), "a</tool_call>b");
    run_free(&r);
}

static void test_malformed_calls(void) {
    Run r;
    /* P0.4: a second <tool_call> does not close the first; the later one is cut off: nothing is a call */
    run_init(&r, 0, 1, TOOLS);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=f><parameter=x>Par\n");
    CHECK(plasm_tool_parser_num_calls(r.p) == 0);
    feed_id(&r, T_TC);
    CHECK(plasm_tool_parser_num_calls(r.p) == 0); /* not streamed as a call */
    feed_bytes(&r, "<function=g><parameter=x>partial");
    run_finish(&r, 1);
    CHECK(plasm_tool_parser_num_calls(r.p) == 0);
    CHECK(plasm_tool_parser_truncated(r.p));
    CHECK_STR(plasm_tool_parser_finish_reason(r.p), "length");
    CHECK_STR(run_content(&r), "<tool_call><function=f><parameter=x>Par\n");
    run_free(&r);

    /* a nested opener, then a complete call: only the complete one counts */
    run_init(&r, 0, 1, TOOLS);
    feed_id(&r, T_TC);
    feed_bytes(&r, "junk");
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>\n</function>");
    feed_id(&r, T_TC_END);
    run_finish(&r, 0);
    CHECK(plasm_tool_parser_num_calls(r.p) == 1);
    CHECK_STR(run_content(&r), "<tool_call>junk");
    run_free(&r);

    /* structurally incomplete bodies are content, even when </tool_call> closes them */
    static const char *bad[] = {
        "<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n",           /* no </function> */
        "<function=get_weather>\n<parameter=city>\nRome\n</function>",              /* no </parameter> */
        "<function=get_weather>\n<parameter=city>\nRo<parameter=days>\n3\n</parameter>\n</function>",
        "<function=get_weather>\n<parameter=>\nx\n</parameter>\n</function>",        /* empty key */
        "<function=get_weather>\nstray text\n</function>",                          /* text between tags */
        "<function=get_weather>\n</function>\ntrailing",                            /* text after the call */
        "<function=get_weather>\n<function=g>\n</function>",                        /* nested function */
        "<function=>\n</function>",                                                 /* empty name */
        "<function=a\x01b>\n</function>",                                           /* control byte in name */
        "text <function=get_weather>\n</function>",                                 /* not at the start */
        "{\"text\": \"<function=get_weather></function>\"}",                        /* JSON, not a call */
        "{\"name\": \"get_weather\", \"arguments\": [1]}",                          /* arguments not an object */
        "{\"name\": \"get_weather\", \"arguments\": \"{oops\"}",                    /* bad argument string */
        "{\"name\": \"f\\u0000ake\", \"arguments\": {}}",                           /* NUL in the name (P1.5) */
        "{\"name\": \"\", \"arguments\": {}}",
        "[{\"name\": \"get_weather\"}, {\"nope\": 1}]",                             /* one bad element */
        "[]",
        "{\"name\": \"get_weather\"",                                               /* incomplete JSON */
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        one_body(bad[i], 1, 0, &r);
        CHECK(plasm_tool_parser_num_calls(r.p) == 0);
        if (plasm_tool_parser_num_calls(r.p))
            fprintf(stderr, "  accepted malformed body %zu: %s\n", i, bad[i]);
        CHECK_STR(plasm_tool_parser_finish_reason(r.p), "stop");
        CHECK(!strncmp(run_content(&r), "<tool_call>", 11));
        run_free(&r);
    }

    /* well-formed bodies */
    struct {
        const char *body, *name, *args;
        size_t ncalls;
    } good[] = {
        {"  <function=get_weather>\n<parameter=city>\nA\n</parameter>\n<parameter=city>\nB\n</parameter>\n</function>\n",
         "get_weather", "{\"city\":\"B\"}", 1},
        {"<function=get_weather></function>\n<function=lookup>\n<parameter=q>\n7\n</parameter>\n</function>", "lookup",
         "{\"q\":7}", 2},
        {"[{\"name\": \"a\", \"arguments\": null}, {\"function\": {\"name\": \"b\", \"parameters\": {\"k\": 1}}}]", "b",
         "{\"k\":1}", 2},
        {"{\"name\": \"caf\xc3\xa9\", \"arguments\": \"\\n{\\\"n\\\": 18446744073709551616}\"}", "caf\xc3\xa9",
         "{\"n\":18446744073709551616}", 1},
        {"<function=get_weather>\n<parameter=city>\nuses <b> and </b>\n</parameter>\n</function>", "get_weather",
         "{\"city\":\"uses <b> and </b>\"}", 1},
    };
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
        one_body(good[i].body, 1, 0, &r);
        CHECK(plasm_tool_parser_num_calls(r.p) == good[i].ncalls);
        size_t last = good[i].ncalls - 1;
        CHECK_STR(plasm_tool_parser_call_name(r.p, last), good[i].name);
        CHECK_STR(plasm_tool_parser_call_arguments(r.p, last), good[i].args);
        CHECK_STR(run_content(&r), "");
        run_free(&r);
    }

    /* <think> markup inside a call body is body text */
    run_init(&r, 0, 1, TOOLS);
    feed_id(&r, T_TC);
    feed_bytes(&r, "<function=get_weather>\n<parameter=city>\n");
    feed_id(&r, T_THINK);
    feed_bytes(&r, "\n</parameter>\n</function>");
    feed_id(&r, T_TC_END);
    run_finish(&r, 0);
    CHECK(plasm_tool_parser_num_calls(r.p) == 1);
    CHECK_STR(plasm_tool_parser_call_arguments(r.p, 0), "{\"city\":\"<think>\"}");
    run_free(&r);
}

static void test_review_options(void) {
    char err[512];
    /* P1.3: only model options in chat_template_kwargs */
    static const char *bad_kw[] = {
        "{\"chat_template_kwargs\": {\"chat_template\": \"x\"}}",
        "{\"tool_choice\": \"none\", \"chat_template_kwargs\": {\"tools\": [{\"type\": \"function\", \"function\": "
        "{\"name\": \"f\", \"strict\": true}}]}}",
        "{\"chat_template_kwargs\": {\"tokenize\": true}}",
        "{\"chat_template_kwargs\": {\"tokenizer_kwargs\": {}}}",
        "{\"chat_template_kwargs\": {\"return_tensors\": \"pt\"}}",
        "{\"chat_template_kwargs\": {\"add_generation_prompt\": false}}",
    };
    for (size_t i = 0; i < sizeof(bad_kw) / sizeof(bad_kw[0]); i++) {
        CHECK(validate(bad_kw[i], err) == 400 && strstr(err, "not supported"));
        CHECK(plasm_tool_validate_request(bad_kw[i], strlen(bad_kw[i]), 0, err, sizeof(err)) == 400);
    }
    CHECK(validate("{\"chat_template_kwargs\": {\"enable_thinking\": true, \"reasoning_effort\": \"high\", "
                   "\"preserve_thinking\": false}}",
                   err) == 0);
    CHECK(validate("{\"preserve_thinking\": 1}", err) == 400);
    CHECK(validate("{\"reasoning_effort\": 3}", err) == 400);
    CHECK(validate("{\"reasoning_effort\": \"minimal\"}", err) == 400);
    /* P1.5: names */
    CHECK(validate("{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"f\\u0000ake\"}}]}", err) == 400);
    CHECK(validate("{\"tools\": [{\"type\": \"function\", \"function\": {\"name\": \"a<b\"}}]}", err) == 400);
    CHECK(plasm_tool_name_valid("get_weather.v2-x", 16) && !plasm_tool_name_valid("a\0b", 3) &&
          !plasm_tool_name_valid("", 0) && !plasm_tool_name_valid("a\nb", 3));

    /* P1.1: one resolution: default high, none -> off, kwargs respected */
    struct {
        const char *req;
        int effort, preserve;
    } cases[] = {
        {"{}", PLASM_EFFORT_HIGH, 1},
        {"{\"reasoning_effort\": \"none\"}", PLASM_EFFORT_OFF, 1},
        {"{\"chat_template_kwargs\": {\"reasoning_effort\": \"low\"}}", PLASM_EFFORT_LOW, 1},
        {"{\"reasoning_effort\": \"xhigh\", \"chat_template_kwargs\": {\"reasoning_effort\": \"xhigh\"}}",
         PLASM_EFFORT_XHIGH, 1},
        {"{\"enable_thinking\": true, \"preserve_thinking\": false}", PLASM_EFFORT_HIGH, 0},
        {"{\"chat_template_kwargs\": {\"preserve_thinking\": false}}", PLASM_EFFORT_HIGH, 0},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int eff = -1, pt = -1;
        CHECK(plasm_tool_request_options(cases[i].req, strlen(cases[i].req), &eff, &pt, err, sizeof(err)) == 0);
        CHECK(eff == cases[i].effort && pt == cases[i].preserve);
    }
    int eff;
    CHECK(plasm_tool_request_options("{\"reasoning_effort\": \"medium\"}", 31, &eff, NULL, err, sizeof(err)) == 400);

    /* P2: an error message never ends inside a UTF-8 character */
    char role[128];
    memset(role, 'r', 63);
    memcpy(role + 63, "\xc3\xa9", 3);
    char req[512];
    snprintf(req, sizeof(req), "{\"messages\": [{\"role\": \"%s\", \"content\": \"x\"}]}", role);
    int st;
    char *s = render(req, &st, err);
    CHECK(s == NULL && st == 400 && utf8_ok(err));
    CHECK(strstr(err, "unsupported role") != NULL);
    plasm_tool_free(s);
    snprintf(req, sizeof(req), "{\"chat_template_kwargs\": {\"%s\": 1}}", role);
    CHECK(validate(req, err) == 400 && utf8_ok(err));
    /* role comparisons are length-aware */
    s = render("{\"messages\": [{\"role\": \"user\\u0000junk\", \"content\": \"x\"}]}", &st, err);
    CHECK(s == NULL && st == 400);
    plasm_tool_free(s);
}

static void test_review_render(void) {
    char err[512];
    int st;
    /* P1.4: Python str.strip() (Unicode whitespace), as PR #104's renderer and the template's trim do */
    char *s = render("{\"enable_thinking\": false, \"messages\": [{\"role\": \"assistant\", \"content\": \"\\u00a0yo\\u3000\","
                     " \"reasoning_content\": \"\\u2003r\\u2028\\u0085\"}]}",
                     &st, err);
    CHECK_STR(s, "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                 "<|im_start|>assistant\n<think>r</think>yo<|im_end|>\n<|im_start|>assistant\n<think></think>");
    plasm_tool_free(s);
    /* non-whitespace format characters are kept (U+200B is not str.isspace()) */
    s = render("{\"messages\": [{\"role\": \"assistant\", \"content\": \"\\u200byo\"}]}", &st, err);
    CHECK(s && strstr(s, "</think>\xe2\x80\x8byo<|im_end|>"));
    plasm_tool_free(s);
    /* an explicit null reasoning_content is no reasoning (m.get("reasoning_content", m.get("reasoning"))) */
    s = render("{\"messages\": [{\"role\": \"assistant\", \"content\": \"yo\", \"reasoning_content\": null,"
               " \"reasoning\": \"thought\"}]}",
               &st, err);
    CHECK(s && strstr(s, "<|im_start|>assistant\n<think></think>yo<|im_end|>"));
    plasm_tool_free(s);
    s = render("{\"messages\": [{\"role\": \"assistant\", \"content\": \"yo\", \"reasoning\": \"thought\"}]}", &st,
               err);
    CHECK(s && strstr(s, "<think>thought</think>yo"));
    plasm_tool_free(s);
    /* non-string, non-list content: json.dumps (", ", ": ", ASCII escapes) */
    s = render("{\"messages\": [{\"role\": \"user\", \"content\": {\"a\": [1, \"\\u00e9\"]}}]}", &st, err);
    CHECK(s && strstr(s, "user\n{\"a\": [1, \"\\u00e9\"]}<|im_end|>"));
    plasm_tool_free(s);
    /* preserve_thinking false: reasoning only on and after the last user turn */
    const char *hist = "\"messages\": [{\"role\": \"user\", \"content\": \"a\"},"
                       " {\"role\": \"assistant\", \"content\": \"A\", \"reasoning_content\": \"ra\"},"
                       " {\"role\": \"user\", \"content\": \"b\"},"
                       " {\"role\": \"assistant\", \"content\": \"B\", \"reasoning_content\": \"rb\"}]";
    char req[1024];
    snprintf(req, sizeof(req), "{%s}", hist);
    s = render(req, &st, err);
    CHECK(s && strstr(s, "<think>ra</think>A") && strstr(s, "<think>rb</think>B"));
    plasm_tool_free(s);
    snprintf(req, sizeof(req), "{\"chat_template_kwargs\": {\"preserve_thinking\": false}, %s}", hist);
    s = render(req, &st, err);
    CHECK(s && strstr(s, "<think></think>A") && strstr(s, "<think>rb</think>B"));
    plasm_tool_free(s);

    /* P1.9: reordering many tool results is O(n log n) and exact */
    enum { NP = 8000 };
    PlasmBuf b = {0};
    plasm_buf_puts(&b, "{\"messages\": [{\"role\": \"user\", \"content\": \"go\"}, {\"role\": \"assistant\", \"tool_calls\": [");
    for (int i = 0; i < NP; i++)
        plasm_buf_printf(&b, "%s{\"id\": \"c%d\", \"function\": {\"name\": \"f\", \"arguments\": {}}}", i ? ", " : "", i);
    plasm_buf_puts(&b, "]}");
    for (int i = NP - 1; i >= 0; i--)
        plasm_buf_printf(&b, ", {\"role\": \"tool\", \"tool_call_id\": \"c%d\", \"content\": \"r%d\"}", i, i);
    plasm_buf_puts(&b, "]}");
    s = plasm_render_qwen4_chat_flat(b.p, b.n, &st, err, sizeof(err));
    CHECK(s != NULL);
    int in_order = s != NULL;
    const char *q = s;
    for (int i = 0; i < NP && in_order; i++) {
        char want[48];
        snprintf(want, sizeof(want), "tool\nr%d\n<|im_end|>", i);
        const char *f = strstr(q, want);
        if (!f)
            in_order = 0;
        else
            q = f + strlen(want);
    }
    CHECK(in_order);
    plasm_tool_free(s);
    plasm_buf_free(&b);
}

/* a tool spec with "function" but no (or a null) type renders as the Qwen4 template writes it: {"type":
   "function", "function": <its function>} (other keys dropped), the same as the full spec */
static void test_tool_type_default(void) {
    static const char *const specs[] = {
        "{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"x\":1.50}}}",
        "{\"function\":{\"name\":\"f\",\"parameters\":{\"x\":1.5}}}",
        "{\"type\":null,\"function\":{\"name\":\"f\",\"parameters\":{\"x\":15e-1}},\"extra\":1}",
        "{\"name\":\"f\",\"parameters\":{\"x\":1.5}}",
    };
    char *first = NULL;
    for (size_t k = 0; k < sizeof(specs) / sizeof(specs[0]); k++) {
        char body[512], err[512];
        snprintf(body, sizeof(body), "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[%s]}", specs[k]);
        int st = 0;
        char *s = render(body, &st, err);
        CHECK(s && st == 0);
        if (!s)
            continue;
        CHECK(strstr(s, "{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"x\": 1.5}}}\n"));
        if (!first)
            first = s;
        else {
            CHECK_STR(s, first);
            plasm_tool_free(s);
        }
    }
    plasm_tool_free(first);
}

/* ---------------------------------------------------------------- review 3: JSON budget, GGUF metadata */

/* string-encoded assistant arguments share one JSON value budget: an embedded document past it is a 413 before
   its excess is allocated, and the budget is cumulative over every call */
static void test_json_budget(void) {
    PlasmBuf b = {0};
    char err[512];
    for (int round = 0; round < 3; round++) {
        size_t n_elems = round == 0 ? 65537 : 100; /* round 1: fits; round 2: two calls, 100 + 100 > 150 */
        size_t budget = round == 0 ? 65536 : round == 1 ? 1000 : 150;
        b.n = 0;
        plasm_buf_puts(&b, "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\","
                           "\"content\":\"\",\"tool_calls\":[");
        for (int k = 0; k < (round == 2 ? 2 : 1); k++) {
            plasm_buf_puts(&b, k ? "," : "");
            plasm_buf_puts(&b, "{\"type\":\"function\",\"function\":{\"name\":\"f\",\"arguments\":\"{\\\"a\\\":[");
            for (size_t i = 0; i < n_elems; i++)
                plasm_buf_puts(&b, i ? ",0" : "0");
            plasm_buf_puts(&b, "]}\"}}");
        }
        plasm_buf_puts(&b, "]}]}");
        PlasmJsonDoc *d = plasm_json_parse(b.p, b.n, err, sizeof(err));
        CHECK(d != NULL);
        PlasmPrompt p = {0};
        int rc = plasm_render_qwen4_chat_max(plasm_json_root(d), &p, NULL, budget, err, sizeof(err));
        CHECK(rc == (round == 1 ? 0 : 413));
        if (rc == 413)
            CHECK(strstr(err, "too many JSON values") != NULL);
        /* no budget: the same document renders (the cap is the front's) */
        PlasmPrompt q = {0};
        CHECK(plasm_render_qwen4_chat(plasm_json_root(d), &q, NULL, err, sizeof(err)) == 0);
        plasm_prompt_free(&p);
        plasm_prompt_free(&q);
        plasm_json_free(d);
    }
    /* a zero budget refuses any non-empty argument string; object arguments are not parsed again */
    const char *obj = "{\"messages\":[{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"type\":\"function\","
                      "\"function\":{\"name\":\"f\",\"arguments\":{\"a\":1}}}]}]}";
    const char *str = "{\"messages\":[{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"type\":\"function\","
                      "\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}]}";
    for (int k = 0; k < 2; k++) {
        const char *j = k ? str : obj;
        PlasmJsonDoc *d = plasm_json_parse(j, strlen(j), err, sizeof(err));
        PlasmPrompt p = {0};
        CHECK(d && plasm_render_qwen4_chat_max(plasm_json_root(d), &p, NULL, 0, err, sizeof(err)) == (k ? 413 : 0));
        plasm_prompt_free(&p);
        plasm_json_free(d);
    }
    /* plasm_json_values counts every value */
    PlasmJsonDoc *d = plasm_json_parse("{\"a\":[1,2,{\"b\":null}]}", strlen("{\"a\":[1,2,{\"b\":null}]}"), err, sizeof(err));
    CHECK(d && plasm_json_values(d) == 6);
    plasm_json_free(d);
    plasm_buf_free(&b);
}

static void gg_str(PlasmBuf *b, const char *s, size_t n) {
    uint64_t l = n;
    plasm_buf_put(b, (const char *)&l, 8);
    plasm_buf_put(b, s, n);
}
static void gg_u32(PlasmBuf *b, uint32_t v) { plasm_buf_put(b, (const char *)&v, 4); }
static void gg_u64(PlasmBuf *b, uint64_t v) { plasm_buf_put(b, (const char *)&v, 8); }

static void gg_eos(PlasmBuf *b, uint32_t type, uint64_t eos) {
    gg_str(b, "tokenizer.ggml.eos_token_id", 27);
    gg_u32(b, type);
    if (type == 10)
        gg_u64(b, eos);
    else
        gg_u32(b, (uint32_t)eos);
}

/* eos_type: 0 = absent, else the GGUF value type (4 UINT32, 5 INT32, 6 FLOAT32, 10 UINT64) with raw bits eos;
   eos2_type: 0, or a second eos_token_id entry after it */
static PlasmVocab *gguf_vocab(const char *merge, uint32_t eos_type, uint64_t eos, uint32_t eos2_type, uint64_t eos2,
                              char *err, size_t errn) {
    /* the 256 GPT-2 byte tokens, then "hi" and an empty token */
    enum { NT = 258 };
    char toks[NT][4];
    size_t tl[NT];
    unsigned extra = 0;
    for (unsigned c = 0; c < 256; c++) {
        unsigned cp = ((c >= 33 && c <= 126) || (c >= 161 && c <= 172) || c >= 174) ? c : 256 + extra++;
        if (cp < 0x80) {
            toks[c][0] = (char)cp;
            tl[c] = 1;
        } else {
            toks[c][0] = (char)(0xC0 | (cp >> 6));
            toks[c][1] = (char)(0x80 | (cp & 0x3F));
            tl[c] = 2;
        }
    }
    memcpy(toks[256], "hi", 2);
    tl[256] = 2;
    tl[257] = 0;
    PlasmBuf b = {0};
    plasm_buf_put(&b, "GGUF", 4);
    gg_u32(&b, 3);
    gg_u64(&b, 0);
    gg_u64(&b, 5 + (eos_type != 0) + (eos2_type != 0));
    gg_str(&b, "tokenizer.ggml.model", 20);
    gg_u32(&b, 8);
    gg_str(&b, "gpt2", 4);
    gg_str(&b, "tokenizer.ggml.pre", 18);
    gg_u32(&b, 8);
    gg_str(&b, "qwen4", 5);
    gg_str(&b, "tokenizer.ggml.tokens", 21);
    gg_u32(&b, 9);
    gg_u32(&b, 8);
    gg_u64(&b, NT);
    for (int i = 0; i < NT; i++)
        gg_str(&b, toks[i], tl[i]);
    gg_str(&b, "tokenizer.ggml.token_type", 25);
    gg_u32(&b, 9);
    gg_u32(&b, 5);
    gg_u64(&b, NT);
    for (int i = 0; i < NT; i++)
        gg_u32(&b, i < 256 ? 6 : 1); /* BYTE, NORMAL */
    gg_str(&b, "tokenizer.ggml.merges", 21);
    gg_u32(&b, 9);
    gg_u32(&b, 8);
    gg_u64(&b, 1);
    gg_str(&b, merge, strlen(merge));
    if (eos_type)
        gg_eos(&b, eos_type, eos);
    if (eos2_type)
        gg_eos(&b, eos2_type, eos2);
    char path[] = "/tmp/plasm_test_vocab_XXXXXX";
    int fd = mkstemp(path);
    PlasmVocab *v = NULL;
    if (fd >= 0) {
        ssize_t w = write(fd, b.p, b.n);
        close(fd);
        if (w == (ssize_t)b.n)
            v = plasm_vocab_load(path, err, errn);
        unlink(path);
    }
    plasm_buf_free(&b);
    return v;
}

/* the metadata the vocabulary check rejects before it looks at the control tokens (the small vocabulary here
   always fails that later check, with a message about <|endoftext|>) */
static void test_gguf_metadata(void) {
    float f65 = 65.0f;
    uint32_t f65_bits;
    memcpy(&f65_bits, &f65, 4);
    static const struct {
        const char *merge;
        uint32_t type;
        uint64_t eos;
        const char *want; /* in the check's error */
        uint32_t type2;   /* a second eos_token_id entry */
        uint64_t eos2;
    } cases[] = {
        {"h i", 0, 0, "<|endoftext|>", 0, 0},                 /* absent EOS metadata is fine */
        {"h i", 4, 248046, "<|endoftext|>", 0, 0},            /* UINT32 <|im_end|> */
        {"h i", 5, 248044, "<|endoftext|>", 0, 0},            /* INT32 <|endoftext|> */
        {"h i", 4, 0x80000000u, "eos_token_id", 0, 0},        /* high bit: negative once narrowed */
        {"h i", 4, 0xffffffffu, "eos_token_id", 0, 0},        /* -1 once narrowed: looked absent */
        {"h i", 5, (uint32_t)-3, "eos_token_id", 0, 0},       /* negative INT32 */
        {"h i", 6, 0, "eos_token_id", 0, 0},                  /* FLOAT32 (bits set below) */
        {"h i", 10, 65, "eos_token_id", 0, 0},                /* UINT64 */
        {"h i", 10, 248046, "eos_token_id", 0, 0},            /* UINT64, even with a valid value */
        {"h", 4, 248046, "no usable tokenizer.ggml.merges", 0, 0},  /* "h" + "" (an empty token): not a usable merge */
        {" i", 4, 248046, "no usable tokenizer.ggml.merges", 0, 0}, /* "" + "i" */
        /* a duplicate key is ambiguous: an invalid entry is never overridden by a later valid one */
        {"h i", 5, 65, "appears more than once", 4, 248046},
        {"h i", 4, 248046, "appears more than once", 4, 248046},
        {"h i", 4, 248046, "appears more than once", 10, 248046},
        {"h i", 6, 0, "appears more than once", 5, 248044},
    };
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        char err[512] = "";
        uint64_t eos = cases[k].type == 6 ? f65_bits : cases[k].eos;
        PlasmVocab *v = gguf_vocab(cases[k].merge, cases[k].type, eos, cases[k].type2, cases[k].eos2, err, sizeof(err));
        CHECK(v != NULL);
        if (!v) {
            fprintf(stderr, "  case %zu: %s\n", k, err);
            continue;
        }
        err[0] = 0;
        CHECK(plasm_vocab_check_qwen4(v, err, sizeof(err)) == -1);
        if (!strstr(err, cases[k].want)) {
            fprintf(stderr, "  case %zu: [%s] lacks [%s]\n", k, err, cases[k].want);
            CHECK(0);
        }
        plasm_vocab_free(v);
    }
}

/* one entry of a consumed tokenizer key (0 model, 1 pre, 2 tokens, 3 token_type, 4 merges, 5 chat_template),
   valid or not (a wrong value, an empty array or a wrong type) */
static void gg_entry(PlasmBuf *b, int key, int valid, char (*toks)[4], const size_t *tl, int nt) {
    static const char *const names[] = {"tokenizer.ggml.model",      "tokenizer.ggml.pre",
                                        "tokenizer.ggml.tokens",     "tokenizer.ggml.token_type",
                                        "tokenizer.ggml.merges",     "tokenizer.chat_template"};
    gg_str(b, names[key], strlen(names[key]));
    if (key <= 1 || key == 5) {
        const char *val = key == 0 ? (valid ? "gpt2" : "llama") : key == 1 ? (valid ? "qwen4" : "llama-bpe")
                                                                           : (valid ? "{{ 1 }}" : "{{ 2 }}");
        if (!valid && key == 0) { /* a wrong type, not just a wrong value */
            gg_u32(b, 4);
            gg_u32(b, 7);
            return;
        }
        gg_u32(b, 8);
        gg_str(b, val, strlen(val));
        return;
    }
    gg_u32(b, 9);
    gg_u32(b, key == 3 ? 5 : 8);
    int n = !valid ? 0 : key == 4 ? 1 : nt;
    gg_u64(b, (uint64_t)n);
    for (int i = 0; i < n; i++) {
        if (key == 2)
            gg_str(b, toks[i], tl[i]);
        else if (key == 3)
            gg_u32(b, i < 256 ? 6 : 1);
        else
            gg_str(b, "h i", 3);
    }
}

/* the vocabulary of gguf_vocab (with a chat template), consumed key dup written twice: order 0 invalid then
   valid, 1 valid twice, 2 valid then invalid; dup -1 writes each key once */
static PlasmVocab *gguf_vocab_dup(int dup, int order, char *err, size_t errn) {
    enum { NT = 258 };
    char toks[NT][4];
    size_t tl[NT];
    unsigned extra = 0;
    for (unsigned c = 0; c < 256; c++) {
        unsigned cp = ((c >= 33 && c <= 126) || (c >= 161 && c <= 172) || c >= 174) ? c : 256 + extra++;
        if (cp < 0x80) {
            toks[c][0] = (char)cp;
            tl[c] = 1;
        } else {
            toks[c][0] = (char)(0xC0 | (cp >> 6));
            toks[c][1] = (char)(0x80 | (cp & 0x3F));
            tl[c] = 2;
        }
    }
    memcpy(toks[256], "hi", 2);
    tl[256] = 2;
    tl[257] = 0;
    PlasmBuf b = {0};
    plasm_buf_put(&b, "GGUF", 4);
    gg_u32(&b, 3);
    gg_u64(&b, 0);
    gg_u64(&b, 6 + (dup >= 0));
    for (int key = 0; key < 6; key++) {
        if (key == dup)
            gg_entry(&b, key, order != 0, toks, tl, NT);
        gg_entry(&b, key, key != dup || order != 2, toks, tl, NT);
    }
    char path[] = "/tmp/plasm_test_vocab_XXXXXX";
    int fd = mkstemp(path);
    PlasmVocab *v = NULL;
    if (fd >= 0) {
        ssize_t w = write(fd, b.p, b.n);
        close(fd);
        if (w == (ssize_t)b.n)
            v = plasm_vocab_load(path, err, errn);
        unlink(path);
    }
    plasm_buf_free(&b);
    return v;
}

/* a duplicate of any consumed tokenizer key is refused, whichever entry is valid: the engine's metadata reader
   takes the first entry, so "the last wins" here could approve a vocabulary the engine reads differently */
static void test_gguf_duplicate_keys(void) {
    static const char *const names[] = {"tokenizer.ggml.model",  "tokenizer.ggml.pre",   "tokenizer.ggml.tokens",
                                        "tokenizer.ggml.token_type", "tokenizer.ggml.merges", "tokenizer.chat_template"};
    char err[512] = "";
    PlasmVocab *v = gguf_vocab_dup(-1, 0, err, sizeof(err)); /* the reference: loads, and fails only later */
    CHECK(v != NULL);
    if (v) {
        err[0] = 0;
        CHECK(plasm_vocab_check_qwen4(v, err, sizeof(err)) == -1 && strstr(err, "<|endoftext|>") != NULL);
        plasm_vocab_free(v);
    }
    for (int key = 0; key < 6; key++)
        for (int order = 0; order < 3; order++) {
            err[0] = 0;
            v = gguf_vocab_dup(key, order, err, sizeof(err));
            char want[96];
            snprintf(want, sizeof(want), "%s appears more than once", names[key]);
            CHECK(v == NULL);
            if (v || !strstr(err, want)) {
                fprintf(stderr, "  duplicate %s order %d: [%s]\n", names[key], order, err);
                CHECK(0);
            }
            if (v)
                plasm_vocab_free(v);
        }
}

/* ---------------------------------------------------------------- floats as Python's repr() */

/* style 1 of one JSON number */
static void py_num(const char *num, char *out, size_t outn) {
    char err[128];
    PlasmJsonDoc *d = plasm_json_parse(num, strlen(num), err, sizeof(err));
    out[0] = 0;
    if (!d)
        return;
    PlasmBuf b = {0};
    plasm_json_write(&b, plasm_json_root(d), 1);
    snprintf(out, outn, "%.*s", (int)b.n, b.p);
    plasm_buf_free(&b);
    plasm_json_free(d);
}

/* a decimal string as (significant digits without leading / trailing zeros, scientific exponent) */
static void canon(const char *s, char *dig, int *x) {
    char all[64];
    int n = 0, point = -1;
    if (*s == '-')
        s++;
    for (; *s && *s != 'e' && *s != 'E'; s++) {
        if (*s == '.')
            point = n;
        else if (n < 63)
            all[n++] = *s;
    }
    if (point < 0)
        point = n;
    int e = *s ? atoi(s + 1) : 0, lz = 0;
    while (lz < n - 1 && all[lz] == '0')
        lz++;
    while (n > lz + 1 && all[n - 1] == '0')
        n--;
    memcpy(dig, all + lz, (size_t)(n - lz));
    dig[n - lz] = 0;
    *x = point - lz + e - 1;
}

/* the reference: the shortest decimal that reads back as d, the nearest such digits first (glibc's %.*e is
   correctly rounded), else the other neighbor at the same length; independent of the formatter under test */
static void shortest_ref(double d, char *out, size_t outn) {
    for (int p = 1; p <= 17; p++) {
        char s[64];
        snprintf(s, sizeof(s), "%.*e", p - 1, d);
        double r = strtod(s, NULL);
        if (r == d) {
            snprintf(out, outn, "%s", s);
            return;
        }
        /* s as integer digits m * 10^(x - p + 1); step one unit of its last digit toward d */
        char dig[32];
        int x;
        canon(s, dig, &x);
        uint64_t m = 0;
        int nd = 0;
        for (const char *q = s + (s[0] == '-'); *q && *q != 'e'; q++)
            if (*q != '.') {
                m = m * 10 + (uint64_t)(*q - '0');
                nd++;
            }
        int e = atoi(strchr(s, 'e') + 1) - (nd - 1);
        int toward_zero = (r > d) == (d > 0);
        m = toward_zero ? m - 1 : m + 1;
        snprintf(s, sizeof(s), "%s%llue%d", d < 0 ? "-" : "", (unsigned long long)m, e);
        if (m && strtod(s, NULL) == d) {
            snprintf(out, outn, "%s", s);
            return;
        }
    }
    snprintf(out, outn, "%.16e", d);
}

static double bits_double(uint64_t bits) {
    double d;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

static int g_float_bad;

/* plasm's style-1 output for d (given as %.17e input text) is the reference value, in Python's layout */
static void check_float(double d) {
    char in[64], got[64], ref[64], gd[32], rd[32];
    snprintf(in, sizeof(in), "%.17e", d);
    py_num(in, got, sizeof(got));
    shortest_ref(d, ref, sizeof(ref));
    int gx, rx;
    canon(got, gd, &gx);
    canon(ref, rd, &rx);
    /* layout: fixed for exponents in [-4, 16) with a fraction, else d[.ddd]e+XX / e-XX */
    int fixed = rx >= -4 && rx < 16, has_e = strchr(got, 'e') != NULL;
    int ok = strtod(got, NULL) == d && strcmp(gd, rd) == 0 && gx == rx && fixed == !has_e &&
             (has_e ? (strstr(got, "e+") || strstr(got, "e-")) && strlen(strchr(got, 'e')) >= 4 : strchr(got, '.') != NULL);
    g_checks++;
    if (!ok) {
        g_fail++;
        if (g_float_bad++ < 10)
            fprintf(stderr, "FAIL float %s: got [%s], shortest [%s]\n", in, got, ref);
    }
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

static void test_py_floats(void) {
    static const char *known[][2] = {
        {"5.960464477539063e-08", "5.960464477539063e-08"}, /* 2^-24: the tie-free shortest, not 17 digits */
        {"5.9604644775390625e-08", "5.960464477539063e-08"},
        {"5.684341886080802e-14", "5.684341886080802e-14"}, /* 2^-44 */
        {"5e-324", "5e-324"},
        {"4.9406564584124654e-324", "5e-324"},
        {"2.2250738585072014e-308", "2.2250738585072014e-308"},
        {"2.225073858507201e-308", "2.225073858507201e-308"},
        {"1.7976931348623157e308", "1.7976931348623157e+308"},
        {"1.234567890123456e-300", "1.234567890123456e-300"},
        {"1e3", "1000.0"},
        {"1.00", "1.0"},
        {"1E-5", "1e-05"},
        {"0.0001", "0.0001"},
        {"1e16", "1e+16"},
        {"9999999999999998.0", "9999999999999998.0"},
        {"123456789012345678.0", "1.2345678901234568e+17"},
        {"0.1", "0.1"},
        {"-0.0", "-0.0"},
        {"0e5", "0.0"},
        {"-2.5e-3", "-0.0025"},
        {"1e22", "1e+22"},
        {"1e23", "1e+23"},
        {"2e+400", "Infinity"},
        {"-1e400", "-Infinity"},
        {"1e100000", "Infinity"},
        {"1e0000000000000000000000000000005", "100000.0"}, /* leading exponent zeros are not digits to drop */
        {"1e-400", "0.0"},
        {"123", "123"},
        {"-0", "0"},
    };
    for (size_t i = 0; i < sizeof(known) / sizeof(known[0]); i++) {
        char got[64];
        py_num(known[i][0], got, sizeof(got));
        CHECK_STR(got, known[i][1]);
    }
    /* every power of two (2^-1074 .. 2^1023: 2,098 values) and both neighbors of each */
    for (int e = -1074; e <= 1023; e++) {
        uint64_t bits = e < -1022 ? 1ull << (e + 1074) : (uint64_t)(e + 1023) << 52;
        check_float(bits_double(bits));
        if (bits > 1)
            check_float(bits_double(bits - 1));
        if (bits < 0x7FEFFFFFFFFFFFFFull)
            check_float(bits_double(bits + 1));
    }
    /* 40,000 random finite doubles: random bit patterns and random short decimals */
    uint64_t st = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < 40000; i++) {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        double d = bits_double(st);
        if (i & 1) {
            char s[40];
            snprintf(s, sizeof(s), "%.*e", (int)(st % 17), bits_double((st >> 12) | 0x3FF0000000000000ull));
            d = strtod(s, NULL) * bits_double((uint64_t)(1023 + (int)(st % 200) - 100) << 52);
        }
        if (d == d && d - d == 0)
            check_float(d);
    }
    /* speed: 56,000 hard values (17 significant digits, extreme exponents) render in milliseconds */
    for (int k = 0; k < 2; k++) {
        const char *one = k ? "1.7976931348623157e308" : "1.234567890123456e-300";
        PlasmBuf src = {0};
        plasm_buf_putc(&src, '[');
        for (int i = 0; i < 56000; i++) {
            if (i)
                plasm_buf_putc(&src, ',');
            plasm_buf_puts(&src, one);
        }
        plasm_buf_putc(&src, ']');
        char err[128];
        PlasmJsonDoc *d = plasm_json_parse(src.p, src.n, err, sizeof(err));
        CHECK(d != NULL);
        if (d) {
            PlasmBuf out = {0};
            double t0 = now_ms();
            plasm_json_write(&out, plasm_json_root(d), 1);
            double ms = now_ms() - t0;
            printf("py_floats: 56000 x %s in %.2f ms\n", one, ms);
            CHECK(ms < 100.0); /* ~2 ms unsanitized; the old %%.*e search took 300-440 ms */
            plasm_buf_free(&out);
            plasm_json_free(d);
        }
        plasm_buf_free(&src);
    }
}

/* a long fractional digit run brings an exponent the fast path would truncate back into its range: such numbers
   go to strtod ("0.<99,999 zeros>1e1000000" is 1e900000, Infinity as Python's json.dumps prints it) */
static void test_extreme_exponents(void) {
    static const struct {
        const char *sign, *exp, *want;
    } cases[] = {
        {"", "1e1000000", "Infinity"},   {"-", "1e1000000", "-Infinity"}, {"", "1e100005", "100000.0"},
        {"-", "1e100005", "-100000.0"},   {"", "1e-1000000", "0.0"},       {"-", "1e-1000000", "-0.0"},
        {"", "1e99999", "0.1"},     {"", "1E+1000000", "Infinity"},
    };
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        PlasmBuf src = {0};
        plasm_buf_puts(&src, cases[k].sign);
        plasm_buf_puts(&src, "0.");
        for (int i = 0; i < 99999; i++)
            plasm_buf_putc(&src, '0');
        plasm_buf_puts(&src, cases[k].exp);
        char err[128];
        PlasmJsonDoc *d = plasm_json_parse(src.p, src.n, err, sizeof(err));
        CHECK(d != NULL);
        if (d) {
            PlasmBuf out = {0};
            plasm_json_write(&out, plasm_json_root(d), 1);
            plasm_buf_putc(&out, 0);
            CHECK_STR(out.p, cases[k].want);
            plasm_buf_free(&out);
            plasm_json_free(d);
        }
        plasm_buf_free(&src);
    }
}

int main(void) {
    test_json();
    test_options();
    test_render();
    test_parser_basic();
    test_parser_tools();
    test_reasoning_calls();
    test_malformed_calls();
    test_review_options();
    test_review_render();
    test_json_budget();
    test_tool_type_default();
    test_gguf_metadata();
    test_gguf_duplicate_keys();
    test_py_floats();
    test_extreme_exponents();
    if (g_fail) {
        fprintf(stderr, "test_tool_call: %d of %d checks FAILED\n", g_fail, g_checks);
        return 1;
    }
    printf("TOOL_CALL_TESTS_OK: %d checks\n", g_checks);
    return 0;
}
