#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ci/migrate_layout.py - move a Plasm checkout from kernels/<arch>/ to the arch/<arch>/ layout.

Run it from the repo root on a clean tree that still uses the old layout, for example a branch
opened before the move, then merge main (both sides now have the same moves and rewrites):

    git show origin/main:ci/migrate_layout.py > /tmp/migrate_layout.py
    python3 /tmp/migrate_layout.py && git commit -m "move to the arch/ layout"
    git merge origin/main

It moves every tracked file by the prefix rules in new_path(), so files added later under a moved
folder move too, then rewrites the paths the move breaks:

  * asm: %include / incbin of the toolchain ISA files, the per-arch runtime, the profiler and the
    serving constants become bare names, found through nasm -I search paths;
  * Makefiles: every path that resolves into the repo and changes is written from $(ROOT), and
    every nasm call gets $(NASM_INC) (toolchain/isa, this arch's runtime, tools/prof, serving);
  * shell scripts: repo-root detection depth and "$PORT/...", "$HERE/..." paths;
  * comments, docstrings, docs and .gitignore: repo-root path mentions;
  * a few scripts with their own path logic: see EDITS.
"""

import os
import posixpath
import re
import subprocess
import sys

OLD_TOP = ("kernels", "toolchain", "shim")
ARCH_RE = re.compile(r"^gfx[0-9]+$")
RUNTIME = {"kfd.asm", "kfd_consts.inc", "model_paths.inc", "kfd_mgpu.asm"}
SMOKE = {"k_smoke.asm", "kfd_smoke.asm", "Makefile", "build", "kfd_smoke"}
VERIFY_TOOLS = {"amdgpu.py", "rdna.py", "cdna4_verify.py"}
# include files that become bare names (found through NASM_INC)
BARE = {
    "rdna4_gfx12.inc",
    "gfx1250_strict.inc",
    "cdna4_gfx950.inc",
    "plasm_prof.inc",
    "plasm_prof.asm",
    "serving_consts.inc",
    "scheduler_consts.inc",
    "kfd_consts.inc",
    "model_paths.inc",
    "kfd.asm",
    "kfd_mgpu.asm",
}
TEXT_EXT = {
    ".asm",
    ".inc",
    ".s",
    ".S",
    ".py",
    ".sh",
    ".md",
    ".txt",
    ".tsv",
    ".c",
    ".h",
    ".cpp",
    ".hip",
    ".cl",
    ".ld",
    ".service",
    ".json",
    ".svg",
}


# ----------------------------------------------------------------------------- path rules
def new_path(p, build=False):
    """Old repo-relative posix path (file, dir or not yet built) -> new path.

    build=True maps the bare folders that were include/search roots to the folder that now holds
    those files: kernels/<arch> -> its runtime, toolchain -> toolchain/isa, kernels/common -> tools/prof.
    """
    p = posixpath.normpath(p)
    parts = p.split("/")
    top = parts[0]
    if top == "toolchain":
        if len(parts) == 1:
            return "toolchain/isa" if build else "toolchain"
        name = "/".join(parts[1:])
        if name in VERIFY_TOOLS:
            return "toolchain/verify/" + name
        if name == "cdna4_gfx950_tests.asm":
            return "toolchain/isa/tests/" + name
        return "toolchain/isa/" + name
    if top == "shim":
        if len(parts) == 1:
            return "arch/gfx1151"
        sub = parts[1]
        rest = parts[2:]
        if sub == "host":
            return "/".join(["arch/gfx1151/runtime"] + rest)
        if sub == "isa":
            return "/".join(["arch/gfx1151/translate"] + rest)
        if sub in ("p1", "p3", "ctx"):
            return "/".join(["arch/gfx1151/tests", sub] + rest)
        if sub in ("engines", "tools"):
            return "/".join(["arch/gfx1151/tools"] + rest)
        if sub == "serve":
            return "/".join(["arch/gfx1151/tools/serve"] + rest)
        return "/".join(["arch/gfx1151"] + parts[1:])
    if top != "kernels":
        return p
    if len(parts) == 1:
        return "arch"
    sub = parts[1]
    if sub == "common":
        rest = parts[2:]
        if rest[:1] == ["tools"]:
            rest = rest[1:]
        return "/".join(["tools/prof"] + rest)
    if not ARCH_RE.match(sub):
        return "/".join(["arch"] + parts[1:])
    arch, rest = sub, parts[2:]
    base = "arch/" + arch
    if not rest:
        return base + "/runtime" if build else base
    head = rest[0]
    if len(rest) == 1 and head in RUNTIME:
        return f"{base}/runtime/{head}"
    if head in SMOKE:
        return "/".join([base, "tests/smoke"] + rest)
    if head == "k_wmma_probe.asm":
        return f"{base}/tools/{head}"
    if head == "ktest":
        return "/".join([base, "tests"] + rest)
    if head == "bench":
        return "/".join([base] + rest)
    if head == "dflash-fp4":
        return "/".join([base, "bench"] + rest)
    if arch == "gfx1151" and rest[:2] == ["qwen4ctx", "test"]:
        return "/".join([base, "tests/qwen4ctx"] + rest[2:])
    if arch == "gfx1201" and rest[:3] == ["qwen4", "tests", "tok"]:
        return "/".join([base, "tests/tok"] + rest[3:])
    if arch == "gfx950" and rest[:2] == ["qwen4", "test"]:
        return "/".join([base, "tests/qwen4"] + rest[2:])
    return "/".join([base, "engines"] + rest)


def rel(target, start):
    return posixpath.relpath(target, start or ".")


# ----------------------------------------------------------------------------- rewriters
INCLUDE_RE = re.compile(r'^(\s*(?:%include|incbin)\s+")([^"]+)(")', re.IGNORECASE | re.MULTILINE)


def fix_asm_includes(text):
    def sub(m):
        path = m.group(2)
        if (
            "/" in path
            and posixpath.basename(path) in BARE
            and (path.startswith("..") or path.split("/")[0] in ("toolchain", "kernels", "serving"))
        ):
            return m.group(1) + posixpath.basename(path) + m.group(3)
        return m.group(0)

    return INCLUDE_RE.sub(sub, text)


# root-relative mentions (docs, comments, docstrings): kernels/..., toolchain/..., shim/...
DOC_RE = re.compile(r"(?<![\w/.$-])((?:kernels|toolchain|shim)/[\w.*%+-]*(?:/[\w.*%+-]+)*/?)")


def is_root_path(tok, tree):
    """tok names a real place in the old tree, not an engine-local kernels/ subfolder."""
    parts = tok.rstrip("/").split("/")
    if parts[0] == "kernels" and (len(parts) < 2 or not (ARCH_RE.match(parts[1]) or parts[1] == "common")):
        return False
    if tree is None:
        return True
    p = "/".join(parts)
    while p.count("/") >= 1:  # some prefix of at least two segments must exist
        if p in tree.files or p in tree.dirs:
            return True
        if "*" in p or "%" in p:
            p = posixpath.dirname(p)
            continue
        p = posixpath.dirname(p)
    return False


def fix_doc_paths(text, tree=None):
    def sub(m):
        tok = m.group(1)
        dots = len(tok) - len(tok.rstrip("."))  # sentence punctuation, not part of the path
        tok, tail = (tok[:-dots], tok[-dots:]) if dots else (tok, "")
        if not is_root_path(tok, tree):
            return tok + tail
        slash = tok.endswith("/")
        new = new_path(tok.rstrip("/"))
        return new + ("/" if slash and not new.endswith("/") else "") + tail

    out = []
    for line in text.split("\n"):
        if INCLUDE_RE.match(line):  # the path itself is fix_asm_includes' job; map only the comment
            code, sep, comment = line.partition(";")
            out.append(code + sep + DOC_RE.sub(sub, comment) if sep else line)
        else:
            out.append(DOC_RE.sub(sub, line))
    return "\n".join(out)


class Tree:
    def __init__(self, files):
        self.files = set(files)
        self.dirs = set()
        for f in files:
            d = posixpath.dirname(f)
            while d and d not in self.dirs:
                self.dirs.add(d)
                d = posixpath.dirname(d)

    def in_repo(self, p):
        """p resolves into the repo (an existing file/dir, or a path under an existing dir)."""
        while p not in ("", "."):
            if p in self.files or p in self.dirs:
                return True
            p = posixpath.dirname(p)
        return True


def nasm_inc_dirs(arch):
    """The folders whose files the kernels %include by bare name (NASM_INC of every nasm caller)."""
    return ["toolchain/isa"] + ([f"arch/{arch}/runtime"] if arch else []) + ["tools/prof", "serving"]


MK_TOKEN = re.compile(r"(?<![\w$(){}.%*+/-])(-[IL])?((?:\.\.?/)*[\w.%*+-]+(?:/[\w.%*+-]*)*/?)")


def fix_makefile(text, old_path, new_path_, tree):
    d_old, d_new = posixpath.dirname(old_path), posixpath.dirname(new_path_)
    root = rel(".", d_new)
    arch = d_new.split("/")[1] if d_new.startswith("arch/") else None
    changed = False
    out = []
    for line in text.split("\n"):
        if line.lstrip().startswith("#"):
            out.append(fix_doc_paths(line, tree))
            continue

        def sub(m):
            nonlocal changed
            flag, tok = m.group(1) or "", m.group(2)
            core = tok.rstrip("/")
            # `.` is the Makefile's own folder, which moves with it (`./$(BUILD)/x` stays put)
            if not core or core == "." or core.startswith("-") or "=" in core:
                return m.group(0)
            resolved = posixpath.normpath(posixpath.join(d_old, core))
            if resolved.startswith("..") or not tree.in_repo(resolved):
                return m.group(0)
            # a bare word is a path only if it names a file here: `test` in a recipe is the shell
            # command even when the folder has a test/ directory (. and .. are always paths)
            if "/" not in core and core not in (".", "..") and resolved not in tree.files:
                return m.group(0)
            target = new_path(resolved, build=True)
            if rel(target, d_new) == posixpath.normpath(core):
                return m.group(0)
            changed = True
            new = "$(ROOT)" if target == "." else "$(ROOT)/" + target
            return flag + new + ("/" if tok.endswith("/") else "")

        line = MK_TOKEN.sub(sub, line)
        if re.match(r"\t@?\s*(nasm|\$\(NASM\))(?=\s)", line) and "$(NASM_INC)" not in line:
            line = re.sub(r"(nasm|\$\(NASM\))", r"\1 $(NASM_INC)", line, count=1)
            changed = True
        out.append(line)
    text = "\n".join(out)
    if changed or "$(NASM_INC)" in text:
        inc = [f"-I$(ROOT)/{d}/" for d in nasm_inc_dirs(arch)]
        header = f"ROOT := {root}\nNASM_INC := {' '.join(inc)}\n"
        lines = text.split("\n")
        i = 0
        while i < len(lines) and lines[i].startswith("#"):
            i += 1
        text = "\n".join(lines[:i] + header.rstrip("\n").split("\n") + lines[i:])
    return text


ROOTVAR = r'(?:"?\$\{?PORT\}?"?)'


def fix_shell(text, old_path, new_path_, tree):
    d_old, d_new = posixpath.dirname(old_path), posixpath.dirname(new_path_)
    # HERE base: HERE="$(cd "$(dirname "$0")[/rel]" && pwd)"
    here_old, here_new = d_old, d_new
    m = re.search(r'HERE=\$?\(?\s*"?\$\(cd "\$\(dirname "\$0"\)(/[^"]*)?" && pwd\)', text)
    if m and m.group(1):
        here_old = posixpath.normpath(posixpath.join(d_old, m.group(1).lstrip("/")))
        here_new = posixpath.normpath(posixpath.join(d_new, m.group(1).lstrip("/")))

    # 1. $(cd "<base>/<path>" && pwd) where base is $HERE or $(dirname "$0")
    def cd_sub(m):
        var, path = m.group(1), m.group(2)
        b_old, b_new = (here_old, here_new) if "HERE" in var else (d_old, d_new)
        resolved = posixpath.normpath(posixpath.join(b_old, path))
        if resolved.startswith(".."):
            return m.group(0)
        new_rel = rel(new_path(resolved), b_new)
        return m.group(0).replace(var + "/" + path, var + "/" + new_rel, 1)

    text = re.sub(r'\$\(cd "(\$HERE|\$\(dirname "\$0"\))/([.\w/-]+)" && pwd\)', cd_sub, text)

    # 2. $PORT/<old repo path>
    def port_sub(m):
        var, path = m.group(1), m.group(2)
        if path.split("/")[0] not in OLD_TOP:
            return m.group(0)
        return var + "/" + new_path(path.rstrip("/")) + ("/" if path.endswith("/") else "")

    text = re.sub(ROOTVAR.replace("(?:", "(", 1) + r"/([\w./*-]+)", port_sub, text)

    # 3. $HERE/<relative path> (up the tree, or into a child folder that moved elsewhere)
    def here_sub(m):
        var, path = m.group(1), m.group(2)
        resolved = posixpath.normpath(posixpath.join(here_old, path.rstrip("/")))
        if resolved.startswith(".."):
            return m.group(0)
        new_rel = rel(new_path(resolved), here_new)
        if new_rel == posixpath.normpath(path.rstrip("/")):
            return m.group(0)
        return var + "/" + new_rel + ("/" if path.endswith("/") else "")

    # (not inside $(cd "$HERE/..." && pwd): step 1 already rewrote those against the new base)
    text = re.sub(r'(?<!cd )(?<!cd ")("?\$\{?HERE\}?"?)/([\w./*-]+)', here_sub, text)

    # comments
    def comment(l):
        if l.lstrip().startswith("#"):
            return fix_doc_paths(l, tree)
        code, sep, rest = l.partition(" #")  # trailing comment (not ${#x} or "#" in a string)
        if sep and rest.startswith(" ") and code.count('"') % 2 == 0 and code.count("'") % 2 == 0:
            return code + sep + fix_doc_paths(rest, tree)
        return l

    return "\n".join(comment(l) for l in text.split("\n"))


PY_FILEDIR = r"os\.path\.dirname\(os\.path\.abspath\(__file__\)\)"


def fix_python(text, old_path, new_path_):
    """os.path.join(<this file's folder>, '<lit>', ...) -> the same target from the new folder."""
    d_old, d_new = posixpath.dirname(old_path), posixpath.dirname(new_path_)
    bases = [PY_FILEDIR] + [
        re.escape(v) for v in re.findall(r"^(\w+)\s*=\s*" + PY_FILEDIR + r"\s*$", text, re.MULTILINE)
    ]
    join = re.compile(
        r"os\.path\.join\(\s*(?:" + "|".join(bases) + r")"
        r"((?:\s*,\s*(['\"])[^'\"]*\2)+)"
    )

    def sub(m):
        args = m.group(1)
        q = m.group(2)
        parts = re.findall(r"['\"]([^'\"]*)['\"]", args)
        resolved = posixpath.normpath(posixpath.join(d_old, *parts))
        if resolved.startswith(".."):
            return m.group(0)
        new_rel = rel(new_path(resolved), d_new)
        if new_rel == posixpath.normpath(posixpath.join(*parts)):
            return m.group(0)
        new_args = "".join(f", {q}{p}{q}" for p in new_rel.split("/"))
        return m.group(0)[: m.start(1) - m.start(0)] + new_args

    return join.sub(sub, text)


import ast

PATH_NODES = (ast.BinOp, ast.Attribute, ast.Subscript, ast.Call)


def _is_file_root(e):
    """Path(__file__) or Path(__file__).resolve()."""
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute) and e.func.attr == "resolve" and not e.args:
        e = e.func.value
    return (
        isinstance(e, ast.Call)
        and isinstance(e.func, ast.Name)
        and e.func.id == "Path"
        and len(e.args) == 1
        and isinstance(e.args[0], ast.Name)
        and e.args[0].id == "__file__"
    )


def path_eval(e, env, file):
    """Repo-relative posix path a pathlib expression denotes, or None (unknown / outside the repo)."""
    if _is_file_root(e):
        return file
    if isinstance(e, ast.Name):
        return env.get(e.id)
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id == "str" and len(e.args) == 1:
        return path_eval(e.args[0], env, file)
    if isinstance(e, ast.Attribute) and e.attr == "parent":
        v = path_eval(e.value, env, file)
        return None if v in (None, ".") else (posixpath.dirname(v) or ".")
    if (
        isinstance(e, ast.Subscript)
        and isinstance(e.value, ast.Attribute)
        and e.value.attr == "parents"
        and isinstance(e.slice, ast.Constant)
        and isinstance(e.slice.value, int)
    ):
        v = path_eval(e.value.value, env, file)
        for _ in range(e.slice.value + 1):
            if v in (None, "."):
                return None
            v = posixpath.dirname(v) or "."
        return v
    if (
        isinstance(e, ast.BinOp)
        and isinstance(e.op, ast.Div)
        and isinstance(e.right, ast.Constant)
        and isinstance(e.right.value, str)
    ):
        v = path_eval(e.left, env, file)
        return None if v is None else posixpath.normpath(posixpath.join(v, e.right.value))
    if (
        isinstance(e, ast.Call)
        and isinstance(e.func, ast.Attribute)
        and e.func.attr == "joinpath"
        and e.args
        and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in e.args)
    ):
        v = path_eval(e.func.value, env, file)
        return None if v is None else posixpath.normpath(posixpath.join(v, *[a.value for a in e.args]))
    return None


def _root(e):
    """The base of a pathlib expression: a Name or Path(__file__)[.resolve()]."""
    while True:
        if _is_file_root(e) or isinstance(e, ast.Name):
            return e
        if isinstance(e, ast.Attribute):
            e = e.value
        elif isinstance(e, ast.Subscript):
            e = e.value.value if isinstance(e.value, ast.Attribute) else e.value
        elif isinstance(e, ast.BinOp):
            e = e.left
        elif isinstance(e, ast.Call) and isinstance(e.func, ast.Attribute):
            e = e.func.value
        else:
            return None


def path_envs(tree, file_old, file_new):
    """Old and new values of every name assigned a pathlib path; names keep their meaning."""
    env_old, env_new = {}, {}
    assigns = sorted(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
        ),
        key=lambda n: (n.lineno, n.col_offset),
    )
    for a in assigns:
        v = path_eval(a.value, env_old, file_old)
        if v is not None:
            env_old[a.targets[0].id] = v
            env_new[a.targets[0].id] = new_path(v)
    return env_old, env_new


def fix_pathlib(text, old_path, new_path_):
    """Re-express pathlib paths (HERE.parents[2] / "ktest", ...) whose target moved differently."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    env_old, env_new = path_envs(tree, old_path, new_path_)
    cands = []
    for n in ast.walk(tree):
        if isinstance(n, PATH_NODES) and not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)):
            r = _root(n)
            if r is not None and n is not r and path_eval(n, env_old, old_path) is not None:
                cands.append(n)
    inner = {id(c) for p in cands for c in ast.walk(p) if c is not p}
    # a folder on sys.path is an import root: toolchain's modules now live in toolchain/verify
    on_syspath = set()
    for c in ast.walk(tree):
        if (
            isinstance(c, ast.Call)
            and isinstance(c.func, ast.Attribute)
            and c.func.attr in ("insert", "append")
            and isinstance(c.func.value, ast.Attribute)
            and c.func.value.attr == "path"
            and isinstance(c.func.value.value, ast.Name)
            and c.func.value.value.id == "sys"
        ):
            on_syspath.update(id(x) for a in c.args for x in ast.walk(a))
    lines = [ln + "\n" for ln in text.split("\n")]
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))

    def pos(lineno, col):
        return offs[lineno - 1] + len(lines[lineno - 1].encode("utf-8")[:col].decode("utf-8"))

    edits = []
    for n in cands:
        if id(n) in inner:
            continue
        v_old = path_eval(n, env_old, old_path)
        desired = new_path(v_old)
        if id(n) in on_syspath and v_old == "toolchain":
            desired = "toolchain/verify"
        if path_eval(n, env_new, new_path_) == desired:
            continue
        r = _root(n)
        r_text = ast.get_source_segment(text, r)
        r_new = new_path_ if _is_file_root(r) else env_new.get(r.id)
        if r_new is None:
            continue
        relp = posixpath.relpath(desired, r_new)
        parts = [] if relp == "." else relp.split("/")
        ups = 0
        while ups < len(parts) and parts[ups] == "..":
            ups += 1
        downs = parts[ups:]
        lits = [c.value for c in ast.walk(n) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
        seg = ast.get_source_segment(text, n)
        q = "'" if "'" in seg and '"' not in seg else '"'
        expr = r_text + ("" if ups == 0 else ".parent" if ups == 1 else f".parents[{ups - 1}]")
        if downs:
            if any("/" in s for s in lits):
                expr += f" / {q}{'/'.join(downs)}{q}"
            else:
                expr += "".join(f" / {q}{d}{q}" for d in downs)
        edits.append((pos(n.lineno, n.col_offset), pos(n.end_lineno, n.end_col_offset), expr))
    for s, e, t in sorted(edits, reverse=True):
        text = text[:s] + t + text[e:]
    return text


NASM_KDIR = re.compile(r'"-I", str\(KDIR\)|f"-I\{kdir\}"')


def fix_nasm_calls(text, new_path_):
    """Scripts that run nasm with only the kernel folder on the search path (the gfx950 ktest
    scripts): the kernels now %include toolchain and runtime files by bare name, so give the
    nasm calls the search path of the Makefiles, as a NASM_INC list defined after KDIR / Q4."""
    if '"nasm"' not in text or not NASM_KDIR.search(text):
        return text
    anchor = re.search(r"^KDIR = .*\n", text, re.MULTILINE) or re.search(r"^Q4 = .*\n", text, re.MULTILINE)
    assert anchor and not re.search(r"^(ROOT|NASM_INC) =", text, re.MULTILINE), new_path_
    d_new = posixpath.dirname(new_path_)
    arch = d_new.split("/")[1] if d_new.startswith("arch/") else None
    dirs = ", ".join(f'"{d}"' for d in nasm_inc_dirs(arch))
    block = (
        "# NASM search path, as NASM_INC in the Makefiles: the kernels %include these by bare name\n"
        f"ROOT = Path(__file__).resolve().parents[{d_new.count('/') + 1}]\n"
        f'NASM_INC = [f"-I{{ROOT / d}}/" for d in ({dirs})]\n'
    )
    text = text[: anchor.end()] + block + text[anchor.end() :]
    return NASM_KDIR.sub(lambda m: m.group(0) + ", *NASM_INC", text)


def rel_token(old_file, token, base_old_dir):
    """New text for a path token written relative to base_old_dir (a folder that moves)."""
    resolved = posixpath.normpath(posixpath.join(base_old_dir, token.rstrip("/")))
    new = rel(new_path(resolved), new_path(base_old_dir))
    return new + ("/" if token.endswith("/") else "")


# Explicit edits for scripts whose path logic the generic rewriters do not see.
# (new path, old text, new text); applied after the generic pass, each must match once.
def explicit_edits():
    q4c = "kernels/gfx1151/qwen4ctx"
    return [
        ("arch/gfx1151/translate/build_kernels.sh", 'KROOT="$PORT/arch/gfx1201"', 'KROOT="$PORT/arch/gfx1201/engines"'),
        (
            "arch/gfx1151/translate/build_kernels.sh",
            "path relative to arch/gfx1201>",
            "path relative to arch/gfx1201/engines>",
        ),
        (
            "arch/gfx1151/translate/build_kernels.sh",
            '"$NASM" -Wall -Werror -I "$sub" -f bin',
            '"$NASM" -Wall -Werror -I "$sub" -I "$PORT/toolchain/isa/" -f bin',
        ),
        (
            "arch/gfx1151/translate/build_kernels.sh",
            '"$sub/$k.asm" "$sub" --bin',
            '"$sub/$k.asm" "$sub:$PORT/toolchain/isa" --bin',
        ),
        (
            "arch/gfx1151/translate/nasm_lite.py",
            "a = assemble(path, [inc])",
            "a = assemble(path, inc.split(os.pathsep))",
        ),
        (
            "arch/gfx1151/translate/nasm_lite.py",
            "<kernel.asm> <include_dir>",
            "<kernel.asm> <include_dir[:include_dir...]>",
        ),
        (
            "arch/gfx1151/engines/qwen4ctx/pf_gemm/tests/run_cpu_checks.sh",
            "-I ../../../../shim/host/ ../../../../shim/host/kfd.asm",
            "-I {} {}".format(
                rel_token(None, "../../../../shim/host/", q4c + "/pf_gemm"),
                rel_token(None, "../../../../shim/host/kfd.asm", q4c + "/pf_gemm"),
            ),
        ),
        (
            "arch/gfx1151/tools/serve/plasm-qwen4.service",
            "/opt/plasm/src/shim/serve/",
            "/opt/plasm/src/arch/gfx1151/tools/serve/",
        ),
        # pf_gpu_test.asm used "../kfd_consts.inc" from $H = $W/harness; the bare name needs $W
        (
            "arch/gfx1151/tests/qwen4ctx/run_halo.sh",
            '-I"$H/" -f elf64 "$HERE/pf_gpu_test.asm"',
            '-I"$H/" -I"$W/" -f elf64 "$HERE/pf_gpu_test.asm"',
        ),
        # the tokenizer test lived in qwen4/tests/tok and found kfd_consts.inc in qwen4/..
        (
            "arch/gfx1201/tests/tok/run_tests.sh",
            "arch/gfx1201/engines/qwen4 (with ../kfd_consts.inc)",
            "arch/gfx1201/engines/qwen4",
        ),
        ("arch/gfx1201/tests/tok/run_tests.sh", "T=$Q/tests/tok\n", 'T=$(cd "$(dirname "$0")" && pwd)\n'),
        ("arch/gfx1201/tests/tok/run_tests.sh", "$3 -I.. -I. -f elf64", '$3 -I"$T/../../runtime/" -I. -f elf64'),
    ]


# ----------------------------------------------------------------------------- main
def git(*args, capture=True):
    return subprocess.run(["git"] + list(args), check=True, text=True, capture_output=capture).stdout


def main():
    if git("status", "--porcelain").strip():
        sys.exit("migrate_layout: the working tree is not clean")
    files = git("ls-files").split("\n")
    files = [f for f in files if f]
    if not any(f.startswith("kernels/") for f in files):
        sys.exit("migrate_layout: no kernels/ folder - already migrated?")
    tree = Tree(files)
    moves = {f: new_path(f) for f in files}
    moved = {o: n for o, n in moves.items() if o != n}

    # 1. contents (read at the source path, written after the move)
    contents = {}
    for old, new in moves.items():
        name = posixpath.basename(old)
        ext = posixpath.splitext(name)[1]
        is_mk = name.startswith("Makefile")
        if not (is_mk or ext in TEXT_EXT or name == ".gitignore"):
            continue
        with open(old, encoding="utf-8", errors="surrogateescape", newline="") as f:
            text = f.read()
        orig = text
        if ext in (".asm", ".inc", ".py"):  # .py: asm sources that test scripts write out
            text = fix_asm_includes(text)
        if is_mk:
            text = fix_makefile(text, old, new, tree)
        elif ext == ".sh":
            text = fix_shell(text, old, new, tree)
        elif ext == ".py":
            text = fix_nasm_calls(fix_pathlib(fix_python(text, old, new), old, new), new)
        if not is_mk and ext != ".sh":
            text = fix_doc_paths(text, tree)
        if text != orig:
            contents[new] = text

    # 2. moves (git mv keeps the file mode, e.g. the executable bit of the scripts)
    for old, new in sorted(moved.items()):
        os.makedirs(posixpath.dirname(new) or ".", exist_ok=True)
        git("mv", old, new)
    for old in sorted(moved, key=lambda p: -p.count("/")):
        d = posixpath.dirname(old)
        while d and os.path.isdir(d) and not os.listdir(d):
            os.rmdir(d)
            d = posixpath.dirname(d)

    # 3. write the rewritten contents, then the explicit edits
    for new, text in contents.items():
        with open(new, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write(text)
    missing = []
    for path, old_text, new_text in explicit_edits():
        if not os.path.exists(path):
            missing.append(f"{path} (file not present)")
            continue
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        if text.count(old_text) != 1:
            missing.append(f"{path}: {old_text!r} found {text.count(old_text)}x")
            continue
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text.replace(old_text, new_text))
    git("add", "-A")
    print(f"migrate_layout: moved {len(moved)} files, rewrote {len(contents)}")
    for m in missing:
        print(f"migrate_layout: explicit edit not applied: {m}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
