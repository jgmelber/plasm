# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Check or add the AMD copyright + SPDX header on Plasm source files.

Every source file carries, in its first lines:

    # Copyright (C) 2026 Advanced Micro Devices, Inc.
    # SPDX-License-Identifier: MIT

with the comment leader of the file's language (`#`, `//`, `;` or a `/* */` block).

    tools/license_headers.py [--fix] [--from-ref REF] [files...]

With no files it walks `git ls-files`; with --from-ref it checks only the files added or modified
since the merge-base with REF (what a PR touches). Without --fix it only reports (exit 1 if any file is
missing a header); with --fix it rewrites those files in place (exit 1 if it changed anything,
so it works as a pre-commit hook). Files that already name an AMD copyright holder keep their
own year range; only the missing line is added.
"""

import argparse
import os
import re
import subprocess
import sys

COPYRIGHT = "Copyright (C) 2026 Advanced Micro Devices, Inc."
SPDX = "SPDX-License-Identifier: MIT"

# extension -> comment style. "sniff" files (assembly) follow whatever leader the file already uses.
STYLES = {
    ".py": "#",
    ".sh": "#",
    ".mk": "#",
    ".yaml": "#",
    ".yml": "#",
    ".toml": "#",
    ".c": "//",
    ".h": "//",
    ".cpp": "//",
    ".hpp": "//",
    ".cu": "//",
    ".hip": "//",
    ".cl": "//",
    ".s": "sniff",
    ".asm": "sniff",
    ".inc": "sniff",
    ".ld": "block",
}
BASENAME_STYLES = (("Makefile", "#"),)  # Makefile, Makefile.gdn, Makefile_e2e ...

# Third-party code that keeps its upstream license notice.
EXCLUDE = re.compile(r"(^|/)(opus_src|nasm-dl)/")

HAS_SPDX = re.compile(r"SPDX-License-Identifier:\s*MIT\b")
HAS_COPYRIGHT = re.compile(r"Copyright.*(Advanced Micro Devices|@amd\.com)", re.IGNORECASE)
HEAD_LINES = 15


def style_for(path, lines):
    base = os.path.basename(path)
    style = STYLES.get(os.path.splitext(base)[1])
    if style is None:
        style = next((s for p, s in BASENAME_STYLES if base.startswith(p)), None)
    if style != "sniff":
        return style
    for line in lines:
        s = line.strip()
        if s.startswith(";"):
            return ";"
        if s.startswith("//"):
            return "//"
        if s.startswith("/*"):
            return "//"
        if s.startswith("#"):
            return "#"
    return ";" if path.endswith((".asm", ".inc")) else "//"


def header_lines(style, parts):
    if style == "block":
        return ["/* " + parts[0]] + [" * " + p for p in parts[1:-1]] + [" * " + parts[-1] + " */"]
    return [style + " " + p for p in parts]


def fix_text(path, text):
    """Return the text with a compliant header, or None when it is already compliant."""
    eol = "\r\n" if "\r\n" in text else "\n"
    lines = text.split(eol)
    head = "\n".join(lines[:HEAD_LINES])
    has_spdx, has_cr = bool(HAS_SPDX.search(head)), bool(HAS_COPYRIGHT.search(head))
    if has_spdx and has_cr:
        return None
    style = style_for(path, lines[:HEAD_LINES])
    if style is None:
        return None
    if has_spdx:
        # Existing MIT tag without a copyright line: put the copyright right above it.
        for i, line in enumerate(lines[:HEAD_LINES]):
            if not HAS_SPDX.search(line):
                continue
            m = re.match(r"^(\s*(?:/\*+|//+|;+|#+|\*)?\s*)SPDX", line)
            lead = m.group(1) if m else ""
            if lead.lstrip().startswith("/*") and not line.rstrip().endswith("*/"):
                # "/* SPDX-..." opens a multi-line block: keep the block open
                lines[i : i + 1] = [lead + COPYRIGHT, " * " + line[len(lead) :]]
            elif lead.lstrip().startswith("/*"):
                body = line[len(lead) :].rstrip()[:-2].rstrip()
                lines[i : i + 1] = header_lines("//", [COPYRIGHT, body])
            else:
                lines[i : i + 1] = [lead + COPYRIGHT, line]
            return eol.join(lines)
    new = header_lines(style, [COPYRIGHT, SPDX])
    at = 1 if lines and lines[0].startswith("#!") else 0
    if has_cr:
        # copyright already present, add only the SPDX tag after it
        new = header_lines(style, [SPDX])
    elif at < len(lines) and lines[at] != "":
        new.append("")  # blank line between the header and the original first line
    lines[at:at] = new
    return eol.join(lines)


def tracked_files():
    out = subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True, text=True).stdout
    return [f for f in out.split("\0") if f]


def changed_files(ref):
    base = subprocess.run(["git", "merge-base", ref, "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    out = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=AM", "-z", base, "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [f for f in out.split("\0") if f]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fix", action="store_true", help="add the missing headers in place")
    ap.add_argument("--from-ref", help="check only files changed since the merge-base with this ref")
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    bad = []
    files = args.files or (changed_files(args.from_ref) if args.from_ref else tracked_files())
    for path in files:
        if EXCLUDE.search(path.replace(os.sep, "/")) or not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8", newline="") as f:
                text = f.read()
        except UnicodeDecodeError:
            continue
        new = fix_text(path, text)
        if new is None:
            continue
        bad.append(path)
        if args.fix:
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(new)
    for p in bad:
        print(("fixed: " if args.fix else "missing license header: ") + p)
    if bad and not args.fix:
        print(f"\n{len(bad)} file(s) lack the header; run: tools/license_headers.py --fix", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
