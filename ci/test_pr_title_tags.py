# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ci/pr_title_tags.py: python3 -m unittest discover -s ci -p 'test_*.py'"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pr_title_tags as tags

ENGINES = {"muse_spark", "qwen4", "ergo"}


def files(*paths, changes=10):
    return [{"filename": p, "previous_filename": None, "changes": changes} for p in paths]


def user(login, kind="User"):
    return {"login": login, "type": kind}


class ComputeTest(unittest.TestCase):
    def test_one_engine(self):
        result = tags.compute(files("arch/gfx1250/engines/muse_spark/serving/muse_batch_816b.asm"))
        self.assertEqual(result, ("gfx1250", "muse_spark", ["gfx1250"]))

    def test_several_arches_give_all(self):
        result = tags.compute(
            files(
                "arch/gfx950/engines/qwen4/main.asm",
                "arch/gfx942/engines/qwen4/main.asm",
                "arch/gfx90a/engines/qwen4/main.asm",
            )
        )
        self.assertEqual(result, ("all", "qwen4", ["gfx90a", "gfx942", "gfx950"]))

    def test_shared_folder_only_gives_all(self):
        self.assertEqual(tags.compute(files("serving/scheduler.asm")), ("all", "serving", ["serving"]))

    def test_ties_go_by_area_order(self):
        arch_tag, area_tag, labels = tags.compute(
            files("serving/scheduler.asm", "arch/gfx1250/engines/muse_spark/x.asm", "toolchain/isa/a.inc")
        )
        self.assertEqual((arch_tag, area_tag), ("gfx1250", "muse_spark"))
        self.assertEqual(labels, ["gfx1250", "serving", "toolchain"])

    def test_area_with_most_lines_wins(self):
        big = files("ci/check_comment_slop.py", changes=500)
        small = files("toolchain/verify/amdgpu.py", changes=1)
        self.assertEqual(tags.compute(big + small)[1], "ci")

    def test_small_engine_edit_does_not_name_a_ci_pr(self):
        result = tags.compute(
            files(".github/workflows/build.yml", changes=144)
            + files("arch/gfx1201/engines/qwen4-dflash2/cpu_drafter/Makefile", changes=8)
        )
        self.assertEqual(result, ("gfx1201", "ci", ["ci", "gfx1201"]))

    def test_pure_renames_count_zero_lines(self):
        renames = [
            {"filename": f"ci/r{i}.py", "previous_filename": f"ci/old/r{i}.py", "changes": 0} for i in range(101)
        ]
        self.assertEqual(tags.compute(renames + files("serving/scheduler.asm", changes=100))[1], "serving")

    def test_engines_count_together_against_other_areas(self):
        result = tags.compute(
            files("arch/gfx1250/engines/ergo/a.asm", changes=30)
            + files("arch/gfx1250/engines/muse_spark/b.asm", changes=40)
            + files("arch/gfx1250/tests/smoke/t.py", changes=50)
        )
        self.assertEqual(result[1], "muse_spark")

    def test_engine_tests_count_for_the_engine_they_test(self):
        result = tags.compute(
            files("arch/gfx1151/engines/muse_glimmer/k.s", changes=40)
            + files("arch/gfx1151/tests/muse_glimmer/t.py", changes=50)
            + files("arch/gfx1151/tests/smoke/s.py", changes=60)
        )
        self.assertEqual(result, ("gfx1151", "muse_glimmer", ["gfx1151", "tests"]))

    def test_tests_of_an_unchanged_engine_stay_tests(self):
        result = tags.compute(files("arch/gfx1151/tests/muse_glimmer/t.py", changes=50))
        self.assertEqual(result, ("gfx1151", "tests", ["gfx1151", "tests"]))

    def test_engine_with_most_lines_wins(self):
        result = tags.compute(
            files("arch/gfx1250/engines/ergo/a.asm", changes=5)
            + files("arch/gfx1250/engines/muse_spark/b.asm", changes=50)
        )
        self.assertEqual(result[1], "muse_spark")

    def test_arch_subfolders(self):
        self.assertEqual(tags.compute(files("arch/gfx950/runtime/kfd.asm"))[:2], ("gfx950", "runtime"))
        self.assertEqual(
            tags.compute(files("arch/gfx950/tests/ktest/ktest.py")), ("gfx950", "tests", ["gfx950", "tests"])
        )
        self.assertEqual(tags.compute(files("arch/gfx1100/translate/plasm_isa.py"))[1], "translate")

    def test_docs_only(self):
        self.assertEqual(tags.compute(files("docs/ARCHITECTURE.md", "README.md")), ("all", "docs", ["docs"]))
        self.assertEqual(tags.compute(files("arch/gfx950/AGENTS.md")), ("gfx950", "docs", ["docs", "gfx950"]))

    def test_md_file_does_not_set_the_area_of_a_code_pr(self):
        result = tags.compute(files("serving/README.md", "arch/gfx1250/engines/ergo/a.asm"))
        self.assertEqual(result, ("gfx1250", "ergo", ["gfx1250"]))

    def test_repo_root_files_are_ci(self):
        self.assertEqual(tags.compute(files(".github/workflows/build.yml", "Makefile")), ("all", "ci", ["ci"]))

    def test_unmapped_top_level_folder_is_tools(self):
        self.assertEqual(tags.compute(files("formal/Audit.lean", changes=500) + files("Makefile"))[1], "tools")

    def test_rename_counts_both_arches(self):
        moved = [{"filename": "arch/gfx942/runtime/kfd.asm", "previous_filename": "arch/gfx950/runtime/kfd.asm"}]
        self.assertEqual(tags.compute(moved)[0], "all")

    def test_rename_takes_the_area_it_moves_to(self):
        moved = [
            {
                "filename": "arch/gfx1151/tests/pf_gemm/pf_ref.c",
                "previous_filename": "arch/gfx1151/engines/qwen4ctx/pf_gemm/tests/pf_ref.c",
            }
        ]
        self.assertEqual(tags.compute(moved), ("gfx1151", "tests", ["gfx1151", "tests"]))


class TouchedAreasTest(unittest.TestCase):
    def test_areas_engines_and_docs(self):
        touched = tags.touched_areas(files("arch/gfx1250/engines/Ergo/a.asm", "ci/x.py", "README.md"))
        self.assertEqual(touched, {"ergo", "ci", "docs"})

    def test_no_docs_without_md(self):
        self.assertEqual(tags.touched_areas(files("serving/scheduler.asm")), {"serving"})


def rename(old, new, login="alice", kind="User"):
    return {"from": old, "to": new, "actor": user(login, kind)}


BOT = ("github-actions[bot]", "Bot")


class AreaOwnerTest(unittest.TestCase):
    def test_title_area(self):
        self.assertEqual(tags.title_area("[WIP] [gfx950][CI] Fix X", ENGINES), "ci")
        self.assertEqual(tags.title_area("[all][qwen4] Fix X", ENGINES), "qwen4")
        self.assertIsNone(tags.title_area("[gfx950] Fix [ci] X", ENGINES))

    def test_opening_title_is_the_authors(self):
        self.assertTrue(tags.area_set_by_person([], ENGINES))

    def test_area_the_bot_wrote_is_recomputed(self):
        renames = [rename("Fix X", "[all][ergo] Fix X", *BOT)]
        self.assertFalse(tags.area_set_by_person(renames, ENGINES))

    def test_person_who_changed_the_bots_area_owns_it(self):
        renames = [rename("Fix X", "[all][ergo] Fix X", *BOT), rename("[all][ergo] Fix X", "[all][ci] Fix X")]
        self.assertTrue(tags.area_set_by_person(renames, ENGINES))

    def test_subject_edits_do_not_change_the_owner(self):
        renames = [rename("Fix X", "[all][ergo] Fix X", *BOT), rename("[all][ergo] Fix X", "[all][ergo] Fix Y")]
        self.assertFalse(tags.area_set_by_person(renames, ENGINES))

    def test_bot_keeping_the_area_does_not_take_it_over(self):
        renames = [rename("[gfx950][ci] Fix X", "[all][ci] Fix X", *BOT)]
        self.assertTrue(tags.area_set_by_person(renames, ENGINES))


class RetitleTest(unittest.TestCase):
    def test_plain_title(self):
        self.assertEqual(
            tags.retitle("perf(gfx1250): add X", "gfx1250", "muse_spark", ENGINES, {"muse_spark"}),
            "[gfx1250][muse_spark] perf(gfx1250): add X",
        )

    def test_replaces_stale_managed_tags(self):
        self.assertEqual(
            tags.retitle("[gfx950][qwen4] Fix X", "gfx1250", "muse_spark", ENGINES, {"muse_spark"}),
            "[gfx1250][muse_spark] Fix X",
        )

    def test_keeps_other_leading_tags(self):
        self.assertEqual(
            tags.retitle("[WIP] [all][docs] Fix X", "gfx950", "qwen4", ENGINES, {"qwen4"}),
            "[gfx950][qwen4] [WIP] Fix X",
        )

    def test_keeps_tags_after_the_subject_starts(self):
        self.assertEqual(
            tags.retitle("Fix [gfx950] offsets", "all", "ci", ENGINES, {"ci"}), "[all][ci] Fix [gfx950] offsets"
        )

    def test_in_sync_title_is_unchanged(self):
        title = "[gfx1250][muse_spark] Pack FP8 prefill64 scores"
        self.assertEqual(tags.retitle(title, "gfx1250", "muse_spark", ENGINES, {"muse_spark"}), title)

    def test_keeps_an_author_area_the_pr_touches(self):
        self.assertEqual(
            tags.retitle("[gfx950][CI] Fix every ruff finding", "all", "ergo", ENGINES, {"ci", "ergo", "toolchain"}),
            "[all][ci] Fix every ruff finding",
        )

    def test_replaces_an_author_area_the_pr_does_not_touch(self):
        self.assertEqual(
            tags.retitle("[gfx950][serving] Fix X", "gfx950", "qwen4", ENGINES, {"qwen4"}), "[gfx950][qwen4] Fix X"
        )


class LabelTest(unittest.TestCase):
    def test_adds_wanted_and_removes_only_managed(self):
        add, remove = tags.label_changes(["gfx950", "serving", "bug", "arch:gfx950"], ["gfx1250", "serving"])
        self.assertEqual(add, ["gfx1250"])
        self.assertEqual(remove, ["gfx950"])

    def test_in_sync(self):
        self.assertEqual(tags.label_changes(["gfx950", "ci"], ["ci", "gfx950"]), ([], []))


class AssigneeTest(unittest.TestCase):
    def test_author_then_commit_authors(self):
        commits = [{"author": user("bob")}, {"author": user("alice")}, {"author": user("carol")}]
        self.assertEqual(tags.assignees_to_add(user("alice"), commits, []), ["alice", "bob", "carol"])

    def test_skips_bots_unknown_authors_and_current_assignees(self):
        commits = [
            {"author": user("dependabot[bot]", "Bot")},
            {"author": None},
            {"author": user("bob")},
        ]
        self.assertEqual(tags.assignees_to_add(user("alice"), commits, ["alice"]), ["bob"])

    def test_limit(self):
        commits = [{"author": user(f"u{i}")} for i in range(20)]
        self.assertEqual(len(tags.assignees_to_add(user("alice"), commits, ["x", "y"])), tags.MAX_ASSIGNEES - 2)


class EventTest(unittest.TestCase):
    def test_label_events(self):
        self.assertTrue(tags.should_run({"action": "labeled", "label": {"name": "gfx950"}}))
        self.assertFalse(tags.should_run({"action": "labeled", "label": {"name": "bug"}}))

    def test_edit_events(self):
        self.assertTrue(tags.should_run({"action": "edited", "changes": {"title": {"from": "x"}}}))
        self.assertFalse(tags.should_run({"action": "edited", "changes": {"body": {"from": "x"}}}))

    def test_push_events(self):
        self.assertTrue(tags.should_run({"action": "synchronize"}))


if __name__ == "__main__":
    unittest.main()
