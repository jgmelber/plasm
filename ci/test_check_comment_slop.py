# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ci/check_comment_slop.py: python3 -m unittest discover -s ci -p 'test_*.py'"""

import io
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_comment_slop as slop


def diff_of(path, lines, start=10, new_file=False):
    """A unified=0 diff that adds `lines` to `path` at line `start`."""
    head = [f"diff --git a/{path} b/{path}"]
    if new_file:
        head.append("new file mode 100644")
    head += [f"--- a/{path}", f"+++ b/{path}", f"@@ -0,0 +{start},{len(lines)} @@"]
    return "\n".join(head + ["+" + t for t in lines]) + "\n"


def claims(path, *lines):
    blocks, _ = slop.collect(diff_of(path, list(lines)))
    return [(c, s) for b in blocks for c, _, _, s in slop.find_claims(b)]


def categories(path, *lines):
    return sorted({c for c, _ in claims(path, *lines)})


class CommentSyntax(unittest.TestCase):
    def comments(self, path, *lines):
        blocks, code = slop.collect(diff_of(path, list(lines)))
        return [(b.text, b.trailing) for b in blocks], code

    def test_nasm_full_line_and_trailing(self):
        got, code = self.comments("a/k.asm", "; header", "    v_add_f32 v0, v1, v2 ; tail")
        self.assertEqual(got, [("header", False), ("tail", True)])
        self.assertEqual(code, 1)

    def test_nasm_semicolon_in_string_is_code(self):
        got, _ = self.comments("a/k.asm", "db 'a;b', 0")
        self.assertEqual(got, [])

    def test_nasm_double_slash_is_division_mid_line(self):
        got, _ = self.comments("a/k.asm", "%assign x a // b", "// a line comment")
        self.assertEqual(got, [("a line comment", False)])

    def test_gas_slashes_and_semicolons(self):
        got, _ = self.comments("a/k.s", "// note", "s_nop 0 ; why")
        self.assertEqual(got, [("note", False), ("why", True)])

    def test_c_block_comment_and_deref(self):
        got, code = self.comments("a/x.c", "/* one", " * two */", "*p = 1;")
        self.assertEqual(got, [("one two", False)])
        self.assertEqual(code, 1)

    def test_shell_hash_only_at_word_start(self):
        got, _ = self.comments("a/x.sh", 'echo "$#" ${#a} a#b', "# real")
        self.assertEqual(got, [("real", False)])

    def test_inc_dialect_from_its_lines(self):
        self.assertEqual(slop.inc_dialect(["; nasm", "%define X 1"]), "nasm")
        self.assertEqual(slop.inc_dialect(["/* c */", "int x;"]), "c")
        self.assertEqual(slop.inc_dialect(["// llvm", ".macro M"]), "gas")

    def test_unknown_suffix_ignored(self):
        got, code = self.comments("README.md", "# heading that is 10x faster")
        self.assertEqual((got, code), ([], 0))


class Claims(unittest.TestCase):
    def test_performance_numbers(self):
        for text in (
            "; phase 1 = 58 of 102 us",
            "; ~0.18 ms per dispatch",
            "; vs ~17 GB/s for scattered stores",
            "; ~60x faster than serial LDS dedup",
            "; 30% faster on R9700",
            "; (replaces 8x launches: -868/step)",
            "; 40x/step fewer dispatches",
            "; saves 12% of decode time",
        ):
            with self.subTest(text=text):
                self.assertIn("performance claim", categories("a/k.asm", text))

    def test_performance_words(self):
        for text in ("; memory-bound loop", "; this is the bottleneck", "; near peak", "; comes for free"):
            with self.subTest(text=text):
                self.assertIn("performance claim", categories("a/k.asm", text))

    def test_mechanism(self):
        for text in (
            "; the L2 coalesces these writes",
            "; because the CP reorders packets",
            "; avoids LDS bank conflicts",
            "; this hides the global load latency",
            "; the compiler will hoist this",
        ):
            with self.subTest(text=text):
                self.assertIn("mechanism claim", categories("a/k.asm", text))

    def test_hype(self):
        for text in ("; ZERO barriers", "; (interleaved!)", "; a massively parallel walk", "; NEVER touch s5"):
            with self.subTest(text=text):
                self.assertIn("hype", categories("a/k.asm", text))

    def test_change_narration(self):
        for text in (
            "# previously this used two passes",
            "# no longer needed",
            "# the old kernel read W twice",
            "# fixes v3's latent softmax bug",
        ):
            with self.subTest(text=text):
                self.assertIn("change narration", categories("a/x.py", text))

    def test_plain_comments_pass(self):
        for text in (
            "; 64 x 64 BF16 sub-tile in a private 8 KiB slot",
            "; Kernarg (24 bytes): +0 u64 x, +8 u64 y",
            "; saturate, then round to nearest even",
            "; column tile fastest: WGs in flight share rows",
            "; s_nop 4: VALU write -> SGPR read hazard",
            "; one WG per token, 256 threads",
            "; 2048, used as the ring size",
            "; x != 0",
            "; 2 MiB huge page leaf",
            "/* 17 significant digits */",
        ):
            with self.subTest(text=text):
                self.assertEqual(claims("a/k.asm", text), [])

    def test_license_text_and_vendored_files_exempt(self):
        self.assertEqual(claims("a/k.asm", "; included in all copies or substantial portions of the Software."), [])
        self.assertEqual(claims("x/opus_src/inc/opus/opus.hpp", "// previously we used __umulhi()"), [])

    def test_citation_exempts_claim(self):
        for text in (
            "; ~60x faster (see docs/OPTIMIZATION_PLAYBOOK.md)",
            "; 17 GB/s, measured in PR #125",
            "; the L2 coalesces these writes, RDNA4 ISA section 9",
            "; 30% faster, https://example.com/bench",
        ):
            with self.subTest(text=text):
                self.assertEqual(claims("a/k.asm", text), [])

    def test_bare_hash_number_is_not_a_citation(self):
        self.assertIn("performance claim", categories("a/k.asm", "; Pair #1: 2x fewer loads"))
        self.assertEqual(claims("a/k.asm", "; 2x fewer loads (#125)"), [])

    def test_claim_across_lines(self):
        blocks, _ = slop.collect(diff_of("a/k.asm", ["; issue all loads first to", "; hide the", "; latency"]))
        found = slop.find_claims(blocks[0])
        self.assertEqual([c for c, *_ in found], ["mechanism claim"])
        self.assertEqual(found[0][2], 11)  # reported at the line where the claim starts


class Shape(unittest.TestCase):
    def test_repeated_explanation(self):
        text = "; prefetch superblock headers into scalar registers group"
        diff = "".join(diff_of(f"a/k{i}.asm", [text], start=10 * i + 1) for i in range(3))
        self.assertEqual(len(slop.find_duplicates(slop.collect(diff)[0])), 1)

    def test_license_header_is_not_a_repeated_explanation(self):
        header = [
            "# Copyright (C) 2026 Advanced Micro Devices, Inc.",
            "# SPDX-License-Identifier: MIT",
            "# prefetch superblock headers into scalar registers group",
        ]
        diff = "".join(diff_of(f"tools/g{i}.py", header, start=1) for i in range(5))
        blocks, _ = slop.collect(diff)
        self.assertEqual(len(blocks), 5)  # only the third line of each file is a comment block
        self.assertEqual(len(slop.find_duplicates(blocks)), 1)  # which still repeats

    def test_arch_ports_are_one_site(self):
        text = "; prefetch superblock headers into scalar registers group"
        diff = "".join(diff_of(f"arch/gfx{g}/k.asm", [text]) for g in (1100, 1151, 1201))
        self.assertEqual(slop.find_duplicates(slop.collect(diff)[0]), [])

    def test_oversized_block_and_header_budget(self):
        body = ["; line %d" % i for i in range(20)]
        out = io.StringIO()
        self.assertEqual(slop.check(diff_of("a/k.asm", body), out), 1)
        self.assertEqual(slop.check(diff_of("a/new.asm", body, start=1, new_file=True), io.StringIO()), 0)

    def test_header_after_shebang_and_license(self):
        top = [
            "#!/usr/bin/env bash",
            "# Copyright (C) 2026 Advanced Micro Devices, Inc.",
            "# SPDX-License-Identifier: MIT",
            "",
        ]
        body = ["# line %d" % i for i in range(20)]
        self.assertEqual(slop.check(diff_of("tools/new.sh", top + body, start=1, new_file=True), io.StringIO()), 0)

    def test_c_header_after_license_block_markers(self):
        license_lines = [
            "/*",
            " * Copyright (C) 2026 Advanced Micro Devices, Inc.",
            " * SPDX-License-Identifier: MIT",
        ]
        prose = [f" * line {i}" for i in range(20)]
        for separator in ([" *"], [" */", "", "/*"]):
            with self.subTest(separator=separator):
                lines = [*license_lines, *separator, *prose, " */"]
                diff = diff_of("a/new.c", lines, start=1, new_file=True)
                self.assertEqual(slop.check(diff, io.StringIO()), 0)

    def test_comment_after_code_is_not_a_header(self):
        body = ["# line %d" % i for i in range(20)]
        self.assertEqual(
            slop.check(diff_of("tools/new.py", ["x = 1", *body], start=1, new_file=True), io.StringIO()), 1
        )

    def test_rewording_an_existing_block_is_not_a_shape_change(self):
        old = ["; line %d of a long design note" % i for i in range(20)]
        new = ["; line %d of a long design note." % i for i in range(20)]
        hunk = "diff --git a/k.asm b/k.asm\n--- a/k.asm\n+++ b/k.asm\n@@ -1,20 +1,20 @@\n"
        diff = hunk + "".join("-%s\n" % x for x in old) + "".join("+%s\n" % x for x in new)
        self.assertEqual(slop.check(diff, io.StringIO()), 0)
        grown = diff.replace("@@ -1,20 +1,20 @@", "@@ -1,20 +1,21 @@") + "+; and one more line\n"
        self.assertEqual(slop.check(grown, io.StringIO()), 1)

    def test_plus_prefixed_code_is_not_a_header(self):
        # an added `++i;` arrives as `+++i;`; the hunk count, not the prefix, says it is body
        diff = "diff --git a/x.c b/x.c\n--- a/x.c\n+++ b/x.c\n@@ -0,0 +1,2 @@\n+++i;\n+// 10x faster\n"
        blocks, code = slop.collect(diff)
        self.assertEqual((code, [b.text for b in blocks]), (1, ["10x faster"]))


class EndToEnd(unittest.TestCase):
    """main() on a real repository: only what the branch adds is checked."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        env = {
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        }
        self.env = {**os.environ, **env}
        self.git("init", "-q", "-b", "main")
        self.commit("k.asm", "; old comment: 10x faster\n")
        self.git("checkout", "-q", "-b", "topic")

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def git(self, *args):
        subprocess.run(["git", "-c", "commit.gpgsign=false", *args], check=True, env=self.env)

    def commit(self, path, text):
        with open(path, "a") as f:
            f.write(text)
        self.git("add", path)
        self.git("commit", "-q", "-m", "c")

    def run_main(self, *argv):
        out = io.StringIO()
        old, sys.stdout = sys.stdout, out
        saved = {k: os.environ.pop(k, None) for k in ("PRE_COMMIT_FROM_REF", "PRE_COMMIT_TO_REF")}
        try:
            return slop.main(list(argv)), out.getvalue()
        finally:
            sys.stdout = old
            os.environ.update({k: v for k, v in saved.items() if v is not None})

    def test_existing_comments_are_not_checked(self):
        self.commit("k.asm", "; plain note\n")
        self.assertEqual(self.run_main("--from-ref", "main")[0], 0)

    def test_added_claim_fails(self):
        self.commit("k.asm", "; hides the latency\n")
        rc, out = self.run_main("--from-ref", "main")
        self.assertEqual(rc, 1)
        self.assertIn("k.asm:2: mechanism claim", out)

    def test_all_files_checks_claims_in_existing_code(self):
        rc, out = self.run_main("--all-files")
        self.assertEqual(rc, 1)
        self.assertIn("k.asm:1: performance claim", out)

    def test_bad_ref_is_an_error_not_a_pass(self):
        self.assertEqual(self.run_main("--from-ref", "no-such-ref")[0], 2)


if __name__ == "__main__":
    unittest.main()
