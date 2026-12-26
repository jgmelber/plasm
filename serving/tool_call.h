// Copyright (C) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// See LICENSE.

/*
 * serving/tool_call.h - Qwen4 tool calling and reasoning for the OpenAI-compatible fronts (C11, libc only).
 *
 * Three parts, shared by serving/plasm_openai_serve.c (linked as tool_call.o) and serving/openai_proxy.py
 * (through libplasm_tool_call.so and ctypes):
 *
 *   1. A small JSON DOM. Numbers keep their source text, so integers beyond 2^53 (or 2^64) pass through
 *      tool arguments without float64 loss. Objects keep key order; lookups take the last duplicate key
 *      (what Python's json module does).
 *   2. plasm_render_qwen4_chat: the Qwen4-35B-A3B GGUF chat template (tools, tool_calls, tool results,
 *      reasoning effort). It returns segments instead of one string: CONTROL (a control token, emitted as
 *      its id), TEMPLATE (literal template text, tokenized with special-token parsing, as llama-server does
 *      for the rendered template) and DATA (request text: message content, tool definitions, tool call
 *      arguments; tokenized with allow_special = false, so user or tool text can never forge <tool_call>
 *      or <|im_end|>). A request without tools or reasoning renders to the same token ids as before.
 *   3. PlasmToolParser: a token-level streaming state machine that runs before control tokens are dropped.
 *      <think>..</think> becomes reasoning_content, <tool_call>..</tool_call> becomes tool_calls (Qwen4
 *      XML <function=NAME><parameter=K>V</parameter></function>, or a JSON {"name", "arguments"} object),
 *      everything else is content. Text is buffered to whole UTF-8 characters across token boundaries.
 *      Only a <tool_call> opened in content is a call: inside <think> the markup stays reasoning text until
 *      </think>. A body becomes calls only when it is complete under the grammar its first character
 *      selects (JSON for '{' / '[', XML for <function=), with every tag closed; a second <tool_call> before
 *      </tool_call> does not close the first one (that body goes back to content). A tool call cut off by
 *      max_tokens is never reported as a call (truncated = 1, finish "length").
 */
#ifndef PLASM_TOOL_CALL_H
#define PLASM_TOOL_CALL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---------------------------------------------------------------- growable byte buffer */
typedef struct {
    char *p;
    size_t n;
    size_t cap;
} PlasmBuf;

void plasm_buf_reserve(PlasmBuf *b, size_t extra); /* aborts on out of memory */
void plasm_buf_put(PlasmBuf *b, const void *s, size_t n);
void plasm_buf_puts(PlasmBuf *b, const char *s);
void plasm_buf_putc(PlasmBuf *b, char c);
void plasm_buf_printf(PlasmBuf *b, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void plasm_buf_free(PlasmBuf *b);
/* Append s as a JSON string literal (quotes included). ascii = 1 escapes non-ASCII as \uXXXX. */
void plasm_buf_json_str(PlasmBuf *b, const char *s, size_t n, int ascii);

/* ---------------------------------------------------------------- JSON DOM */
typedef enum {
    PLASM_JSON_NULL = 0,
    PLASM_JSON_FALSE,
    PLASM_JSON_TRUE,
    PLASM_JSON_NUMBER, /* str = source literal, e.g. "18446744073709551617" */
    PLASM_JSON_STRING, /* str = decoded UTF-8 (may hold NUL bytes; use len) */
    PLASM_JSON_ARRAY,
    PLASM_JSON_OBJECT,
} PlasmJsonType;

typedef struct PlasmJson PlasmJson;
struct PlasmJson {
    PlasmJsonType type;
    char *str;  /* NUMBER / STRING, NUL-terminated */
    size_t len;
    size_t n;   /* ARRAY / OBJECT element count */
    PlasmJson **items;
    char **keys; /* OBJECT keys, NUL-terminated */
    size_t *key_lens;
};

typedef struct PlasmJsonDoc PlasmJsonDoc;

/* Parse one JSON value (surrounding whitespace allowed). NULL on error, with a message in err. */
PlasmJsonDoc *plasm_json_parse(const char *s, size_t n, char *err, size_t errn);
/* plasm_json_parse with at most max_values values (scalars, arrays and objects; 0 = no limit): a document
 * with more fails with *too_many = 1 (it never allocates more than the limit allows). */
PlasmJsonDoc *plasm_json_parse_max(const char *s, size_t n, size_t max_values, int *too_many, char *err, size_t errn);
PlasmJson *plasm_json_root(PlasmJsonDoc *d);
/* the number of values in a parsed document (what plasm_json_parse_max counts against its limit) */
size_t plasm_json_values(const PlasmJsonDoc *d);
void plasm_json_free(PlasmJsonDoc *d);
const PlasmJson *plasm_json_get(const PlasmJson *obj, const char *key); /* NULL if absent or not an object */
int plasm_json_is_str(const PlasmJson *v, const char *s);
/* Serialize. style 0: compact (",", ":"), numbers as given; style 1: Python json.dumps default (", ", ": "), as
 * the chat template's tojson filter writes it, numbers as json.dumps writes what json.loads made of them
 * (integers exact, other numbers as Python floats: 1e3 -> 1000.0, 1.00 -> 1.0). Strings are written as raw
 * UTF-8 (ensure_ascii = False). */
void plasm_json_write(PlasmBuf *b, const PlasmJson *v, int style);

/* ---------------------------------------------------------------- request options */
enum { PLASM_EFFORT_OFF = 0, PLASM_EFFORT_LOW, PLASM_EFFORT_HIGH, PLASM_EFFORT_XHIGH };
extern const char *const plasm_effort_names[4];
/* the chat_template_kwargs keys a request may set (NULL-terminated); others are a 400 */
extern const char *const plasm_template_kwargs[];

typedef struct {
    int effort;              /* PLASM_EFFORT_* */
    int tools_active;        /* tools non-empty and tool_choice != "none": render tools, parse tool calls */
    int parallel_tool_calls; /* 0: keep only the first tool call */
    int preserve_thinking;   /* 0: drop reasoning of assistant turns before the last user turn */
} PlasmChatOptions;

/* Validate tools / tool_choice / parallel_tool_calls / chat_template_kwargs and resolve the reasoning effort
 * from reasoning_effort and enable_thinking (top level or chat_template_kwargs; both places must agree).
 * Effort: "off", "low", "high" (default), "xhigh"; "none" means "off"; enable_thinking alone means "high";
 * anything else is a 400. Returns 0, or 400 with a message in err: tool_choice "required", a named
 * tool_choice and strict schemas need constrained decoding, which the engine does not do yet.
 * check_effort = 0 accepts any reasoning_effort string (non-"off" maps to "high"); both fronts pass 1. */
int plasm_chat_resolve_options(const PlasmJson *body, PlasmChatOptions *o, int check_effort, char *err,
                               size_t errn);
/* The same check on raw JSON (ctypes entry point). */
int plasm_tool_validate_request(const char *json, size_t n, int check_effort, char *err, size_t errn);
/* ctypes entry point: validate (check_effort = 1) and return the resolved effort (PLASM_EFFORT_*) and
 * preserve_thinking, so the proxy passes the template the same options the native front renders. */
int plasm_tool_request_options(const char *json, size_t n, int *effort, int *preserve_thinking, char *err,
                               size_t errn);

/* Function names (tool definitions, history, generated calls): non-empty, no control bytes (NUL included),
 * no '<' or '>'. */
int plasm_tool_name_valid(const char *s, size_t n);
/* Longest prefix of s[0..n) of at most max bytes that does not split a UTF-8 character. */
size_t plasm_utf8_prefix(const char *s, size_t n, size_t max);

/* ---------------------------------------------------------------- chat template */
enum {
    PLASM_CTL_IM_START = 0,
    PLASM_CTL_IM_END,
    PLASM_CTL_THINK,
    PLASM_CTL_THINK_END,
    PLASM_CTL_TOOL_CALL,
    PLASM_CTL_TOOL_CALL_END,
    PLASM_CTL_N
};
extern const char *const plasm_ctl_text[PLASM_CTL_N]; /* "<|im_start|>", ... */

typedef enum { PLASM_SEG_CONTROL = 0, PLASM_SEG_TEMPLATE, PLASM_SEG_DATA } PlasmSegKind;

typedef struct {
    PlasmSegKind kind;
    int ctl;    /* CONTROL: PLASM_CTL_* */
    size_t off; /* into PlasmPrompt.text */
    size_t len;
} PlasmSeg;

typedef struct {
    PlasmBuf text; /* the rendered template as one string (control tokens as their text) */
    PlasmSeg *segs;
    size_t nsegs;
    size_t cap;
} PlasmPrompt;

void plasm_prompt_free(PlasmPrompt *p);

/* Render body.messages (+ tools) with the Qwen4 template and the generation prompt. Returns 0, or 400
 * with a message in err. opts may be NULL; on success it receives the resolved options. */
int plasm_render_qwen4_chat(const PlasmJson *body, PlasmPrompt *out, PlasmChatOptions *opts, char *err,
                            size_t errn);
/* plasm_render_qwen4_chat with a JSON value budget for the documents it parses itself (string-encoded
 * assistant tool call arguments): together they may hold at most json_budget values (SIZE_MAX = no limit);
 * more is a 413 with a message in err, before the excess is allocated. A front passes what its body's value cap
 * leaves (cap - plasm_json_values(body document)). */
int plasm_render_qwen4_chat_max(const PlasmJson *body, PlasmPrompt *out, PlasmChatOptions *opts, size_t json_budget,
                                char *err, size_t errn);
/* ctypes entry point: the rendered string, malloc'd (free with plasm_tool_free); NULL with *status = 400
 * and a message in err on a bad request. */
char *plasm_render_qwen4_chat_flat(const char *json, size_t n, int *status, char *err, size_t errn);
void plasm_tool_free(void *p);

/* ---------------------------------------------------------------- streaming parser */
typedef struct {
    int32_t think;         /* <think>       Qwen4: 248068; -1 = none */
    int32_t think_end;     /* </think>      248069 */
    int32_t tool_call;     /* <tool_call>   248058 */
    int32_t tool_call_end; /* </tool_call>  248059 */
} PlasmToolTokenIds;

void plasm_tool_token_ids_qwen4(PlasmToolTokenIds *ids);

typedef struct {
    PlasmToolTokenIds ids;
    int start_in_reasoning; /* the prompt ends with an open <think> */
    int tools_enabled;      /* 0: tool call spans stay content, tags included */
    int max_calls;          /* 0: no limit (parallel_tool_calls = false -> 1) */
    uint64_t id_seed;       /* seeds the call_<24 alnum> ids */
} PlasmToolParserConfig;

typedef struct PlasmToolParser PlasmToolParser;

/* tools_json: the request's "tools" array (for schema-aware argument types); may be NULL / empty. */
PlasmToolParser *plasm_tool_parser_new(const PlasmToolParserConfig *cfg, const char *tools_json,
                                       size_t tools_len);
void plasm_tool_parser_free(PlasmToolParser *p);
/* One generated token: its id and its decoded bytes (empty for control tokens). */
void plasm_tool_parser_feed(PlasmToolParser *p, int32_t token_id, const uint8_t *piece, size_t len);
/* End of generation. hit_length = the engine stopped at max_tokens. */
void plasm_tool_parser_finish(PlasmToolParser *p, int hit_length);

/* Text produced since the last take. The pointer stays valid until the next feed / finish / take of the
 * same kind. Always whole UTF-8 characters. */
const char *plasm_tool_parser_take_reasoning(PlasmToolParser *p, size_t *len);
const char *plasm_tool_parser_take_content(PlasmToolParser *p, size_t *len);
/* Completed, valid tool calls so far (a streaming front emits calls [emitted, num_calls)). */
size_t plasm_tool_parser_num_calls(const PlasmToolParser *p);
const char *plasm_tool_parser_call_id(const PlasmToolParser *p, size_t i);
const char *plasm_tool_parser_call_name(const PlasmToolParser *p, size_t i);
const char *plasm_tool_parser_call_arguments(const PlasmToolParser *p, size_t i); /* compact JSON object */
/* After finish: "tool_calls" when >= 1 valid call completed and none was cut off, "length" at max_tokens
 * (always when a call was cut off), otherwise "stop". */
const char *plasm_tool_parser_finish_reason(const PlasmToolParser *p);
int plasm_tool_parser_truncated(const PlasmToolParser *p);

/* Append the OpenAI-style tool_calls array for calls [from, to) to b: [{"index", "id", "type", "function"}]. */
void plasm_tool_parser_calls_json(const PlasmToolParser *p, size_t from, size_t to, PlasmBuf *b);

#ifdef __cplusplus
}
#endif
#endif
