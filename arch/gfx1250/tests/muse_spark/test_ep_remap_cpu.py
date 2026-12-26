# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run the actual Muse argv parser without linking a loader or a device runtime."""

import platform
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ARCH = ROOT / "arch/gfx1250"
ENGINE = ARCH / "engines/muse_spark"


@unittest.skipUnless(
    platform.system() == "Linux" and platform.machine() == "x86_64" and shutil.which("nasm") and shutil.which("ld"),
    "needs Linux x86-64, NASM and ld",
)
class TestEpRemap(unittest.TestCase):
    def test_cli(self):
        main = (ENGINE / "muse_main.asm").read_text()
        # Keep only the parser, its data and string routines. Replace everything
        # from the first shard calculation onward with a distinct success marker.
        src = main[: main.index("section .text")].replace("extern g_st_dry_run", "")
        src += """
g_st_dry_run: resd 1
section .text
global _start
"""
        src += main[main.index("muse_print_str:") : main.index("muse_print_stderr:")]
        src += main[main.index("m_parse_u32:") : main.index("m_verify_loaded_weights:")]
        # Keep argc and argv setup, skipping environment and trace initialization.
        start = main.index("\n_start:")
        after_argv = main.index("\n", main.index("lea r12,[rsp + 8]", start))
        src += main[start : after_argv + 1]
        src += main[main.index("    lea rdi,[m_banner]", start) : main.index("    ; Compute derived TP/EP shard sizes")]
        src += """
    xor edi,edi
    cmp qword [g_ep_remap_path],0
    setne dil
    shl edi,4
    add edi,[g_n_gpus]
    mov eax,SYS_exit
    syscall
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "cli.asm").write_text(src)
            subprocess.run(
                [
                    "nasm",
                    "-f",
                    "elf64",
                    "-I",
                    str(ENGINE) + "/",
                    "-I",
                    str(ARCH / "runtime") + "/",
                    "-I",
                    str(ROOT / "tools/prof") + "/",
                    "cli.asm",
                    "-o",
                    "cli.o",
                ],
                cwd=path,
                check=True,
            )
            subprocess.run(["ld", "-o", "cli", "cli.o"], cwd=path, check=True)
            opt = ["--ep-remap", "unused.map"]
            for argv, rc, error in [
                (["model", "65", "4", *opt], 1, "exactly 8 GPUs"),
                ([*opt, "model", "65", "4"], 1, "exactly 8 GPUs"),
                (["model", "65", "0", *opt], 1, "exactly 8 GPUs"),
                (["model", "65", "4", "--dry-run", *opt], 1, "exactly 8 GPUs"),
                (["model", "65", "8", *opt], 24, None),
                (["model", *opt], 24, None),
                (["model", "65", "4"], 4, None),
                (["model", "65", "8"], 8, None),
                (["model", "--ep-remap"], 1, "a map file path"),
            ]:
                with self.subTest(argv=argv):
                    run = subprocess.run(["./cli", *argv], cwd=path, text=True, stdout=subprocess.PIPE, timeout=3)  # noqa: PLW1510
                    self.assertEqual(run.returncode, rc, run.stdout)
                    if error:
                        self.assertIn("--ep-remap requires " + error, run.stdout)
                    else:
                        self.assertNotIn("FATAL", run.stdout)


if __name__ == "__main__":
    unittest.main()
