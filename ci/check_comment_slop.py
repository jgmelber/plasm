#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ci/check_comment_slop.py - flag comment slop in a diff.

Two kinds of slop are flagged:

  * shape: one concept re-explained at many sites, oversized comment blocks;
  * claims: a comment that asserts a performance number or comparison, how the hardware,
    driver or compiler behaves, hype, or the history of the change, with no pointer to the
    evidence. A claim in a comment is never re-measured, so it outlives the code it described.
    A claim that cites its evidence (`see <file|doc>`, a PR or issue number, a URL, an ISA
    section) passes.

It reads a diff rather than whole files, so it never complains about comments a contributor
did not write, and it flags; it never rewrites. Adapted from lemonade-sdk/lemonade
tools/check_comment_slop.py.

Usage:
    python3 ci/check_comment_slop.py                            # staged diff
    python3 ci/check_comment_slop.py --from-ref origin/main     # what HEAD adds over main
    python3 ci/check_comment_slop.py --all-files                # claims anywhere in the tree
As a pre-push hook, pre-commit passes the pushed range in PRE_COMMIT_FROM_REF/PRE_COMMIT_TO_REF.
"""

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field

# A concept re-explained at N sites is the dominant shape failure: the model restates it at
# every site it touches. The restatements are reworded, so prose similarity misses them; what
# they share is distinctive vocabulary.
SHARED_TERMS_THRESHOLD = 4
MIN_TERM_LEN = 5
MIN_SITES = 3
MAX_BLOCK_LINES = 12
# The first comment of a new file is its header (kernarg layout, register map, grid), which in
# hand-written assembly is the reference a reader needs, so it gets a larger budget.
MAX_HEADER_LINES = 40
DENSITY_WARN_PCT = 50

# Third-party sources kept verbatim; their comments are upstream's, not ours to rewrite.
VENDORED_RE = re.compile(r"(^|/)opus_src/inc/")
# A licence notice is legal text: it cannot be reworded ("substantial portions of the Software").
LICENSE_RE = re.compile(
    r"Permission is hereby granted|THE SOFTWARE IS PROVIDED|portions of the Software|copyright notice|"
    r"Licensed under the Apache",
    re.IGNORECASE,
)

TEST_PATH_RE = re.compile(r"(^|/)tests?(/|_|\.)|(^|/)testing(/|_)|_tests?\.|(^|/)test_")
# The same kernel ported to several arch/<gfx>/ trees carries the same header in each port.
ARCH_RE = re.compile(r"^arch/[^/]+/")
LICENSE_LINE_RE = re.compile(r"(Copyright \(C\) .*Advanced Micro Devices|SPDX-License-Identifier:)")

# ---------------------------------------------------------------------------------------------
# Claim rules. Each is (category, advice, pattern); the pattern is matched against the text of
# a whole comment block, so a phrase broken across lines still matches. What each rule must and
# must not match: see test_check_comment_slop.py.

NUM = r"~?\d+(?:,\d{3})*(?:\.\d+)?"
HW = (
    r"(?:hardware|hw|gpu|cu|wgp|simd|sq|sqc|lds|l0|l1|l2|mall|infinity\s+cache|tlb|caches?|dram|hbm|vram|"
    r"gddr\d?|pcie|xgmi|driver|kfd|firmware|fw|cp|mes|scheduler|compiler|assembler|llvm|hipcc|"
    r"memory\s+controller|dma|sdma|wave\s+scheduler)"
)
PERF_NOUN = (
    r"(?:stalls?|bank\s+conflicts?|round\s*-?trips?|serializ\w+|contention|thrash\w*|spills?|"
    r"(?:cache|tlb)\s+miss\w*|occupancy|bandwidth|latency|coalesc\w+|(?:launch|dispatch|sync)\s+overhead|"
    r"overhead|bubbles?)"
)

CITE_ADVICE = "cite the measurement (see <bench|doc|PR #N>) or move it to the PR description"
MECH_ADVICE = "cite the source (see <ISA section|doc|PR #N>) or state only what the code does"

CLAIM_RULES = [
    (
        "performance claim",
        CITE_ADVICE,
        re.compile(
            # time, rate and throughput figures; signed per-step deltas
            rf"(?<![\w.]){NUM}\s?(?:ns|us|µs|μs|ms|sec|GB/s|GiB/s|TB/s|MB/s|tok/s|tokens?/s|t/s|it/s|"
            rf"TFLOPS?|TFLOP/s|TOPS|GFLOPS?)(?!\w)"
            rf"|(?<![\w.])[-+−]{NUM}\s?(?:%|/(?:step|tok(?:en)?|iter|layer|call))"
            # speed ratios and percentages
            rf"|(?<![\w.]){NUM}\s?(?:x|×|%)\s+(?:faster|slower|speed-?ups?|fewer|less|more|lower|higher|better|"
            rf"worse|throughput|bandwidth|improvement|gain|win|of\s+(?:peak|roofline|the\s+roofline))\b"
            rf"|(?<![\w.]){NUM}\s?(?:x|×)/(?:step|tok(?:en)?|iter|layer)"
            rf"|\b(?:speed-?ups?|faster|slower|saves?|saving|cuts?|shaves?|costs?)\s+(?:of\s+|by\s+)?{NUM}\s?(?:x|×|%)?"
            # comparatives and peak-relative vocabulary
            r"|\b(?:faster|slower|speed-?ups?|sped\s+up|bottleneck\w*|roofline|"
            r"(?:near|at|of)\s+peak|peak\s+(?:bandwidth|throughput|flops)|"
            # "saturate" alone is also numeric clamping; a saturated resource is the claim
            r"saturat\w*\s+(?:the\s+|all\s+)?(?:\w+\s+)?(?:bandwidth|bus|link|pcie|xgmi|hbm|dram|vram|cus?|alus?|memory|pipes?)|"
            r"(?:bandwidth|latency|memory|compute|launch|issue)[- ]bound|optimal(?:ly)?|"
            r"zero[- ]overhead|for\s+free|perf(?:ormance)?\s+(?:win|gain|boost|improvement)|"
            r"improves?\s+(?:perf\w*|throughput|latency|occupancy|bandwidth))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mechanism claim",
        MECH_ADVICE,
        re.compile(
            # the hardware/driver/compiler as the subject of a behaviour
            rf"\b(?:the\s+)?{HW}\s+(?:will|does|doesn't|does\s+not|always|never|automatically|silently|"
            r"internally|coalesces|serializes|stalls|prefetches|merges|reorders|evicts|flushes|caches|"
            r"broadcasts|guarantees|ensures|drops|batches|pipelines|overlaps|hides|splits|fuses|"
            r"keeps|can't|cannot|won't)\b"
            # a cause attributed to the hardware, driver or compiler
            rf"|\b(?:because|since)\s+(?:the\s+|of\s+the\s+)?{HW}\b"
            # an effect claimed on a stall, conflict, round trip or overhead
            rf"|\b(?:avoids?|eliminates?|removes?|prevents?|hides?|unlocks?|amortiz\w+|kills?)\b"
            rf"[^.;:]{{0,40}}?\b{PERF_NOUN}\b"
            r"|\bunder\s+the\s+hood\b|\bthis\s+works\s+by\b|\bthe\s+trick\s+is\b|\bkey\s+insight\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hype",
        "state the fact plainly",
        re.compile(
            r"(?i:\b(?:massive(?:ly)?|huge(?:ly)?(?![- ]pages?)|dramatic(?:ally)?|significant(?:ly)?(?!\s+(?:digits?|bits?|figures?))|substantial(?:ly)?|"
            r"blazing(?:ly)?|insanely|crucial(?:ly)?|game[- ]chang\w+|perfect(?:ly)?|seamless(?:ly)?|"
            r"elegant(?:ly)?|state[- ]of[- ]the[- ]art|best[- ]in[- ]class|world[- ]class)\b)"
            # emphasis by exclamation or by shouting a plain word
            r"|[\w)\]]!+(?=[\s)\]]|$)"
            r"|\b(?:NEVER|ALWAYS|MUST|ONLY|EXACTLY|STRAIGHT|DIRECTLY|ENTIRELY|COMPLETELY|HUGE|ZERO)\b",
        ),
    ),
    (
        "change narration",
        "the history of the change belongs in the commit message",
        re.compile(
            r"\b(?:previously|used\s+to|no\s+longer|was\s+changed|we\s+changed|"
            r"now\s+(?:uses|does|runs|goes|takes|issues|lands|skips|reads|writes)|"
            r"(?:this|the)\s+(?:fix|patch|commit)\b|fix(?:es|ed)?\s+(?:the\s+|a\s+)?(?:bug|regression)|"
            r"replac(?:es|ed|ing)\s+(?:the\s+)?(?:old|previous|former|\d+\s?(?:x|×)\b)|"
            r"(?:the\s+)?(?:old|previous|former)\s+(?:code|path|version|kernel|approach|implementation)|"
            r"(?:before|after)\s+this\s+(?:change|pr|patch|commit)|fix(?:es|ed)?\b[^.;]{0,30}\bbug)\b",
            re.IGNORECASE,
        ),
    ),
]

# A claim that points at its evidence is not slop: the reader can go and check it.
CITATION_RE = re.compile(
    r"\bsee\s+\S|https?://|\b(?:PR|pull|issue)\s*#?\d+|\(#\d{1,6}\)|§|"
    r"\b(?:section|table|figure)\s+\d|\bISA\b[^.;]{0,30}\d+\.\d+",
    re.IGNORECASE,
)


@dataclass
class Block:
    path: str
    line: int
    lines: list = field(default_factory=list)
    trailing: bool = False  # a comment after code on the same line
    header: bool = False  # the first comment of a file the diff creates
    removed: list = field(default_factory=list)  # lines the same hunk removed

    @property
    def edited(self):
        """A rewording of a comment the hunk removed, no longer than it: the shape it has (its size,
        a concept it repeats elsewhere) was already there, so only its claims are this change's."""
        if self.trailing or len(self.lines) > len(self.removed):
            return False
        old = Block(self.path, 0, self.removed).terms
        return 2 * len(self.terms & old) >= len(self.terms)

    @property
    def text(self):
        return " ".join(self.lines)

    @property
    def terms(self):
        """Distinctive vocabulary. Identifiers are split (k_gqa_paged and kGqaPaged both
        contribute their parts) so a concept is recognised however it is spelled."""
        words = []
        for part in re.split(r"[^A-Za-z]+", self.text):
            words += re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", part)
        return {w.lower() for w in words if len(w) >= MIN_TERM_LEN and w.lower() not in STOPWORDS}

    def line_of(self, offset):
        """Source line of a character offset into `text`."""
        pos = 0
        for i, line in enumerate(self.lines):
            pos += len(line) + 1
            if offset < pos:
                return self.line + i
        return self.line + len(self.lines) - 1


STOPWORDS = {
    "about",
    "after",
    "again",
    "against",
    "already",
    "always",
    "another",
    "because",
    "before",
    "being",
    "below",
    "between",
    "cannot",
    "could",
    "doing",
    "during",
    "either",
    "every",
    "first",
    "found",
    "from",
    "given",
    "hence",
    "however",
    "instead",
    "into",
    "itself",
    "later",
    "least",
    "leave",
    "makes",
    "might",
    "must",
    "never",
    "other",
    "rather",
    "same",
    "should",
    "since",
    "still",
    "such",
    "than",
    "that",
    "their",
    "them",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "under",
    "until",
    "using",
    "value",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
    "your",
}

# ---------------------------------------------------------------------------------------------
# Comment syntax. A dialect is (line-comment tokens, /* */ blocks, quote chars, # at word start).

DIALECTS = {
    # NASM: `;` comments. `//` is NASM's signed division, so it is a comment only at line start.
    "nasm": ((";",), False, "'\"`", False),
    # LLVM AMDGPU assembly (.s): `//`, `;` and /* */.
    "gas": (("//", ";"), True, '"', False),
    "c": (("//",), True, "'\"", False),
    "py": (("#",), False, "'\"", False),
    # shell: `#` opens a comment only at the start of a word ($#, ${#a} and a#b are code).
    "sh": (("#",), False, "'\"", True),
}
SUFFIX_DIALECT = {
    ".asm": "nasm",
    ".nasm": "nasm",
    ".mac": "nasm",
    ".s": "gas",
    ".S": "gas",
    ".c": "c",
    ".cc": "c",
    ".cpp": "c",
    ".cxx": "c",
    ".cu": "c",
    ".cuh": "c",
    ".hip": "c",
    ".h": "c",
    ".hh": "c",
    ".hpp": "c",
    ".hxx": "c",
    ".py": "py",
    ".pyi": "py",
    ".sh": "sh",
    ".bash": "sh",
}
# .inc is NASM, LLVM assembly or C in this repo; the file's own lines decide (see inc_dialect).
INC_NASM_RE = re.compile(r"^\s*(;|%\w)")
INC_C_RE = re.compile(r"^\s*(#\s*(include|define|if|pragma)\b|/\*|\*)|[{}]\s*$")


def dialect_of(path):
    _, ext = os.path.splitext(path)
    return SUFFIX_DIALECT.get(ext) or ("inc" if ext == ".inc" else None)


def inc_dialect(lines):
    if any(INC_NASM_RE.match(t) for t in lines):
        return "nasm"
    if any(INC_C_RE.search(t) for t in lines):
        return "c"
    return "gas"


def _raw_string_at(text, i):
    """The C++ raw string literal R"delim(...)delim" starting at i, or None. It takes no escapes
    and may hold bare quotes, so the ordinary string scanner would leave it early."""
    if text[i] != "R" or text[i + 1 : i + 2] != '"':
        return None
    open_paren = text.find("(", i + 2)
    if open_paren == -1:
        return None
    delim = text[i + 2 : open_paren]
    if len(delim) > 16 or re.search(r'[\s()\\"]', delim):
        return None
    close = ")" + delim + '"'
    end = text.find(close, open_paren)
    return None if end == -1 else text[i : end + len(close)]


def scan_line(text, was_open, dialect):
    """Split one line into code and comment.

    Returns (block comment still open after the line, the line has code, comment text or None).
    `/* note */ x = 1;` has code; a string literal is code even when it holds `;` or `//`.
    """
    tokens, blocks, quotes, word_start = DIALECTS[dialect]
    if dialect == "nasm" and re.match(r"\s*//", text):
        return False, False, text
    i, open_, quote, has_code, comment = 0, was_open, "", False, None

    def add(s):
        nonlocal comment
        comment = s if comment is None else comment + " " + s

    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = ""
        elif open_:
            end = text.find("*/", i)
            add(text[i:] if end == -1 else text[i:end])
            if end == -1:
                break
            open_ = False
            i = end + 2
            continue
        elif dialect == "c" and (raw := _raw_string_at(text, i)) is not None:
            has_code = True
            i += len(raw)
            continue
        elif ch in quotes:
            has_code = True
            quote = ch
        elif any(text.startswith(t, i) for t in tokens) and not (word_start and i > 0 and not text[i - 1].isspace()):
            add(text[i:])
            break
        elif blocks and text.startswith("/*", i):
            open_ = True
            i += 2
            continue
        elif not ch.isspace():
            has_code = True
        i += 1
    if open_ and comment is None:
        comment = ""
    return open_, has_code, comment


def strip_comment_markers(text):
    return re.sub(r"^\s*(//+|#+|;+|/\*+|\*+/?)\s?", "", text).strip()


# ---------------------------------------------------------------------------------------------
# Diff parsing.


class GitError(RuntimeError):
    pass


def git(*args, allow_fail=False):
    """Run git, or raise. A failed command that returned "" would be indistinguishable from a
    clean diff, so the check would pass on a comparison that never ran."""
    p = subprocess.run(["git", *args], capture_output=True, check=False)
    if p.returncode != 0:
        if allow_fail:
            return None
        msg = p.stderr.decode("utf-8", "replace").strip()
        raise GitError(f"git {' '.join(args)} failed ({p.returncode}): {msg}")
    # surrogateescape keeps invalid bytes distinct; no text=True, so a raw CR stays content.
    return p.stdout.decode("utf-8", "surrogateescape")


HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def added_lines(diff):
    """Yield (path, lineno, text, new_file, removed) for every added line; `removed` holds the lines
    its hunk removed so far (a unified diff lists a hunk's removals before its additions).

    The @@ header declares how many lines the hunk body holds, and exactly that many are
    consumed: telling body from header by prefix cannot be correct, since an added `++i;`
    arrives as `+++i;` and a removed `-- x` as `--- x`.
    """
    path, new_file, lineno, old_left, new_left, removed = None, False, 0, 0, 0, []
    for raw in diff.splitlines():
        # A bare @@ or `diff --git` can only be a header; resyncing on one confines a hunk whose
        # counts do not match its body to that hunk.
        if HUNK_RE.match(raw) or raw.startswith("diff --git "):
            old_left = new_left = 0
        if old_left <= 0 and new_left <= 0:
            if raw.startswith("diff --git "):
                path, new_file = None, False
            elif raw.startswith("new file mode"):
                new_file = True
            elif raw.startswith("+++ "):
                path = raw[6:] if raw.startswith("+++ b/") else None
            elif m := HUNK_RE.match(raw):
                old_left = int(m.group(1) or 1)
                lineno = int(m.group(2))
                new_left = int(m.group(3) or 1)
                removed = []
            continue
        if raw.startswith("\\"):  # "\ No newline at end of file"
            continue
        if raw.startswith("+"):
            if path:
                yield path, lineno, raw[1:], new_file, removed
            lineno += 1
            new_left -= 1
        elif raw.startswith("-"):
            removed.append(raw[1:])
            old_left -= 1
        else:
            lineno += 1
            old_left -= 1
            new_left -= 1


def collect(diff):
    """Group added full-line comments into contiguous blocks; trailing comments become one-line
    blocks of their own. Returns (blocks, number of added code lines)."""
    by_file = {}
    for path, lineno, text, new_file, removed in added_lines(diff):
        if dialect_of(path) and not VENDORED_RE.search(path):
            by_file.setdefault(path, []).append((lineno, text, new_file, removed))

    blocks, code = [], 0
    for path, rows in by_file.items():
        dialect = dialect_of(path)
        if dialect == "inc":
            dialect = inc_dialect([r[1] for r in rows])
        current, in_block, expected, seen_comment, seen_code = None, False, None, False, False
        for lineno, text, new_file, removed in rows:
            # Whether a line sits inside /* */ depends on the lines before it, which is only
            # known across contiguous added lines; over a gap the comment may have closed.
            if expected != lineno:
                in_block = False
            expected = lineno + 1
            if dialect in ("py", "sh") and lineno == 1 and text.startswith("#!"):
                continue
            in_block, has_code, comment = scan_line(text, in_block, dialect)
            if comment is not None and not has_code:
                stripped = strip_comment_markers(comment)
                if not stripped and not seen_comment and not seen_code:
                    continue
                if LICENSE_LINE_RE.match(stripped):
                    # tools/license_headers.py adds this to every file a PR touches; it is not prose.
                    current = None
                    continue
                if current and current.line + len(current.lines) == lineno:
                    current.lines.append(stripped)
                else:
                    header = new_file and not seen_comment and not seen_code
                    current = Block(path, lineno, [stripped], header=header, removed=removed)
                    blocks.append(current)
                seen_comment = True
                continue
            current = None
            if has_code:
                code += 1
                seen_code = True
            if comment is not None and (stripped := strip_comment_markers(comment)):
                blocks.append(Block(path, lineno, [stripped], trailing=True))
    return blocks, code


# ---------------------------------------------------------------------------------------------
# Checks.


def find_claims(block):
    """[(category, advice, line, matched text)] for every claim rule the block trips, once per
    rule. A block that cites its evidence makes no unsupported claims."""
    text = block.text
    if CITATION_RE.search(text) or LICENSE_RE.search(text):
        return []
    found = []
    for category, advice, pattern in CLAIM_RULES:
        if m := pattern.search(text):
            found.append((category, advice, block.line_of(m.start()), m.group(0).strip()))
    return found


def find_duplicates(blocks):
    """Group blocks that explain the same concept at different sites.

    A block joins a group only if it shares enough vocabulary with what the WHOLE group already
    has in common. Matching a single member chains unrelated blocks (A-B, B-C, so A and C group
    despite sharing nothing).
    """
    candidates = [
        b
        for b in blocks
        # A family of new kernels shares its file headers' vocabulary (engine, layout, grid).
        if not b.trailing
        and not b.header
        and not b.edited
        and len(b.terms) >= SHARED_TERMS_THRESHOLD
        and not TEST_PATH_RE.search(b.path)
        and not re.search(r"\bsee\s+\S", b.text, re.IGNORECASE)
    ]
    groups = []  # [members, terms common to every member]
    for block in candidates:
        for group in groups:
            shared = group[1] & block.terms
            if len(shared) >= SHARED_TERMS_THRESHOLD:
                group[0].append(block)
                group[1] = shared
                break
        else:
            groups.append([[block], set(block.terms)])

    def sites(members):
        # One kernel ported to several arch/<gfx>/ trees is one site, not one per port.
        return {(ARCH_RE.sub("arch/*/", b.path), b.text) for b in members}

    return [(g, sorted(t)) for g, t in groups if len(sites(g)) >= MIN_SITES]


def resolve_base(from_ref, to_ref):
    """The commit to diff `to_ref` against.

    The merge-base with `from_ref`, unless the upstream default branch has a newer one: after a
    rebase and force-push, the old remote tip's merge-base would hand this author every commit
    the rebase pulled in from main.
    """
    bases = [git("merge-base", from_ref, to_ref).strip()]
    for upstream in ("origin/HEAD", "origin/main"):
        if mb := git("merge-base", upstream, to_ref, allow_fail=True):
            bases.append(mb.strip())
            break
    best = bases[0]
    for b in bases[1:]:
        if git("merge-base", "--is-ancestor", best, b, allow_fail=True) is not None:
            best = b
    return best


def check(diff, out=None, shape=True):
    """Print the findings for a diff; return the number of problems.

    `shape` checks how a change adds comments (repeats, block size, density); over a whole tree
    every file restates its own context, so --all-files runs the claim rules only.
    """
    out = out or sys.stdout
    blocks, code = collect(diff)
    problems = 0

    for group, shared in find_duplicates(blocks) if shape else ():
        problems += 1
        print(f"This concept is explained at {len(group)} sites ({', '.join(shared[:5])}):", file=out)
        for b in group:
            print(f"    {b.path}:{b.line}: {b.text[:70]}", file=out)
        print("    Explain it once, where the surprising thing happens; point at that site from the others.", file=out)

    for b in blocks if shape else ():
        limit = MAX_HEADER_LINES if b.header else MAX_BLOCK_LINES
        if len(b.lines) > limit and not b.edited:
            problems += 1
            print(f"{b.path}:{b.line}: {len(b.lines)}-line comment block (limit {limit}).", file=out)
            print("    Design notes belong in the PR description or docs/, not the source.", file=out)

    for b in blocks:
        for category, advice, line, snippet in find_claims(b):
            problems += 1
            print(f'{b.path}:{line}: {category}: "{snippet[:60]}"', file=out)
            print(f"    {advice}.", file=out)

    comment_lines = sum(len(b.lines) for b in blocks if not b.trailing and not b.edited)
    if shape and code and comment_lines:
        density = comment_lines * 100 // (comment_lines + code)
        if density > DENSITY_WARN_PCT:
            print(f"note: {comment_lines} added comment lines to {code} of code ({density}%).", file=out)

    if problems:
        print(
            f"\n{problems} issue(s). See CONTRIBUTING.md#comments: comment the non-obvious WHY, never the WHAT;"
            " a claim needs its evidence.",
            file=out,
        )
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-ref", help="diff what --to-ref adds over its merge-base with this ref")
    p.add_argument("--to-ref", default="HEAD")
    p.add_argument("--all-files", action="store_true", help="check the claims in every file of --to-ref")
    p.add_argument("filenames", nargs="*", help="ignored; pre-commit passes these")
    args = p.parse_args(argv)

    # pre-commit exports these for pre-push hooks and for `pre-commit run --from-ref/--to-ref`.
    from_ref = os.environ.get("PRE_COMMIT_FROM_REF") or args.from_ref
    to_ref = os.environ.get("PRE_COMMIT_TO_REF") or args.to_ref
    diff_opts = ["--no-color", "--no-ext-diff", "--find-renames", "--unified=0"]
    try:
        if args.all_files:
            empty_tree = git("hash-object", "-t", "tree", "/dev/null").strip()
            diff = git("diff", *diff_opts, empty_tree, to_ref)
        elif from_ref:
            diff = git("diff", *diff_opts, resolve_base(from_ref, to_ref), to_ref)
        else:
            diff = git("diff", "--cached", *diff_opts)
    except GitError as e:
        print(f"check_comment_slop: {e}", file=sys.stderr)
        return 2
    return 1 if check(diff, shape=not args.all_files) else 0


if __name__ == "__main__":
    sys.exit(main())
