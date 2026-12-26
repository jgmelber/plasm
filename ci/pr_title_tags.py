# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Keep a pull request's title tags, labels and assignees in sync with its changed files.

Title: "[arch][area] subject" (AGENTS.md, PR-1). The arch tag is the one arch the PR touches, or
"all". The area tag is the area with the most changed lines of code, ties going to the one earlier
in AREA_ORDER; for an engine it is the folder name of the engine with the most changed lines. An
area tag a person put in the title stays when the PR touches that area; one the bot wrote is worked
out again on every run. A PR that changes only md files gets "docs".
Labels: one per arch touched, plus the shared areas in SHARED_AREAS. Only these labels are added
or removed; other labels belong to people.
Assignees: the PR author and every commit author with a GitHub login. Existing assignees stay.

Run by .github/workflows/pr-title-tags.yml with GH_TOKEN set. Unit tests: ci/test_pr_title_tags.py.
"""

import json
import os
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

ARCH_RE = re.compile(r"^gfx[0-9a-z]+$")
AREA_ORDER = [
    "engine",
    "runtime",
    "translate",
    "bench",
    "tools",
    "serving",
    "toolchain",
    "baremetal",
    "tests",
    "ci",
    "docs",
]
SHARED_AREAS = ["serving", "toolchain", "baremetal", "tests", "ci", "docs"]
ARCH_LABEL_COLOR = "1d76db"
AREA_LABEL_COLORS = {
    "serving": "0e8a16",
    "toolchain": "5319e7",
    "baremetal": "b60205",
    "tests": "fbca04",
    "ci": "bfdadc",
    "docs": "0075ca",
}
MAX_ASSIGNEES = 10  # GitHub's limit per issue or PR
MAX_LISTED_FILES = 3000  # GitHub lists at most this many changed files of a PR
TOP_LEVEL_AREAS = {
    "serving": "serving",
    "toolchain": "toolchain",
    "baremetal": "baremetal",
    "tests": "tests",
    "tools": "tools",
    ".github": "ci",
    "ci": "ci",
}
ARCH_SUBFOLDER_AREAS = {"runtime", "translate", "bench", "tools", "tests"}
LEADING_TAG_RE = re.compile(r"^\s*\[([^\]]*)\]")


def is_doc(path):
    return path.endswith(".md") or path.startswith("docs/")


def arch_of(path):
    parts = path.split("/")
    if len(parts) > 2 and parts[0] == "arch" and ARCH_RE.match(parts[1]):
        return parts[1]
    return None


def area_of(path):
    """(area, engine) of a non-doc path.

    Repo-root files (Makefile, pyproject.toml, ...) count as ci; a top-level folder with no area of its
    own counts as tools.
    """
    parts = path.split("/")
    if parts[0] == "arch" and len(parts) > 2:
        if parts[2] == "engines" and len(parts) > 4:
            return "engine", parts[3]
        if parts[2] in ARCH_SUBFOLDER_AREAS:
            return parts[2], None
        return "tools", None
    if len(parts) > 1 and parts[0] in TOP_LEVEL_AREAS:
        return TOP_LEVEL_AREAS[parts[0]], None
    return ("tools" if len(parts) > 1 else "ci"), None


def code_areas(files):
    """The areas the PR's code files sit in; md files are not code."""
    return {area_of(f["filename"])[0] for f in files if not is_doc(f["filename"])}


def line_counts(files):
    """(changed lines per area, changed lines per engine) of the PR's code; md files do not count.

    A renamed file counts for the area it moves to. A file in arch/<gfx>/tests/<engine>/ counts for that
    engine when the PR also changes the engine.
    """
    code = [(f, *area_of(f["filename"])) for f in files if not is_doc(f["filename"])]
    changed_engines = {engine for _, _, engine in code if engine}
    area_lines = {}
    engine_lines = {}
    for f, area, engine in code:
        parts = f["filename"].split("/")
        if area == "tests" and parts[0] == "arch" and len(parts) > 4 and parts[3] in changed_engines:
            area, engine = "engine", parts[3]
        lines = f.get("changes", 0)
        area_lines[area] = area_lines.get(area, 0) + lines
        if engine:
            engine_lines[engine] = engine_lines.get(engine, 0) + lines
    return area_lines, engine_lines


def compute(files):
    """Tags and labels for a list of {"filename", "previous_filename", "changes"} dicts.

    A renamed file counts for the arch it leaves and the arch it enters.
    Returns (arch_tag, area_tag, labels): labels is a sorted list.
    """
    paths = [p for f in files for p in (f["filename"], f.get("previous_filename")) if p]
    arches = sorted({a for a in map(arch_of, paths) if a})
    arch_tag = arches[0] if len(arches) == 1 else "all"

    area_lines, engine_lines = line_counts(files)
    if not area_lines:
        area_tag = "docs"
    else:
        area_tag = min(area_lines, key=lambda a: (-area_lines[a], AREA_ORDER.index(a)))
        if area_tag == "engine":
            area_tag = min(engine_lines, key=lambda e: (-engine_lines[e], e))

    labels = set(arches) | {a for a in SHARED_AREAS if a in code_areas(files)}
    if not area_lines:
        labels.add("docs")
    return arch_tag, area_tag, sorted(labels)


def touched_areas(files):
    """Every area tag the PR can carry: the areas and engines its code touches, and docs if it changes md."""
    touched = (code_areas(files) - {"engine"}) | {e.lower() for e in line_counts(files)[1]}
    if any(is_doc(f["filename"]) for f in files):
        touched.add("docs")
    return touched


def is_managed_tag(text, engines):
    word = text.strip().lower()
    return bool(ARCH_RE.match(word)) or word == "all" or word in AREA_ORDER or word in engines


def title_area(title, engines):
    """The first leading area tag of `title`, lowercased, or None. Arch tags and "all" are not area tags."""
    rest = title
    while match := LEADING_TAG_RE.match(rest):
        tag = match.group(1).strip().lower()
        if is_managed_tag(tag, engines) and not ARCH_RE.match(tag) and tag != "all":
            return tag
        rest = rest[match.end() :]
    return None


def area_set_by_person(renames, engines):
    """Whether a person, not a bot, chose the area tag the title has now.

    `renames` are the PR's title changes, oldest first, as {"from", "to", "actor"} dicts. The newest one
    that changed the area tag tells who chose it; with none, the tag came with the opening title.
    """
    for rename in reversed(renames):
        if title_area(rename["from"], engines) != title_area(rename["to"], engines):
            return not is_bot(rename.get("actor"))
    return True


def retitle(title, arch_tag, area_tag, engines, kept_areas):
    """Replace the leading managed tags of `title` with "[arch][area]". Other leading tags stay.

    The title's own area tag replaces `area_tag` when it is in `kept_areas`.
    """
    own_area = title_area(title, engines)
    rest = title
    kept = []
    while match := LEADING_TAG_RE.match(rest):
        if not is_managed_tag(match.group(1), engines):
            kept.append(f"[{match.group(1)}]")
        rest = rest[match.end() :]
    subject = " ".join([*kept, rest.strip()]).strip()
    area = own_area if own_area in kept_areas else area_tag
    return f"[{arch_tag}][{area}] {subject}".strip()


def is_managed_label(name):
    return bool(ARCH_RE.match(name)) or name in SHARED_AREAS


def label_changes(current, wanted):
    """(labels to add, managed labels to remove)."""
    add = [n for n in wanted if n not in current]
    remove = [n for n in current if is_managed_label(n) and n not in wanted]
    return add, remove


def is_bot(user):
    return not user or user.get("type") == "Bot" or user.get("login", "").endswith("[bot]")


def assignees_to_add(author, commits, current):
    """PR author first, then commit authors in commit order, without bots or people already assigned."""
    people = [author] + [c.get("author") for c in commits]
    logins = []
    for user in people:
        if is_bot(user):
            continue
        login = user["login"]
        if login not in logins and login not in current:
            logins.append(login)
    return logins[: max(MAX_ASSIGNEES - len(current), 0)]


def engine_names(root):
    return {p.name.lower() for p in Path(root).glob("arch/*/engines/*") if p.is_dir()}


def gh(*args, input_json=None, ok_status=()):
    """Run `gh api`; return stdout. A failure whose HTTP status is in ok_status returns None.

    With DRY_RUN=1, a write (`-X` call) is printed and not sent.
    """
    data = json.dumps(input_json) if input_json is not None else None
    if os.environ.get("DRY_RUN") == "1" and args[:1] == ("-X",):
        print(f"DRY_RUN: gh api {' '.join(args)} {data or ''}".rstrip())
        return ""
    cmd = ["gh", "api", *args] + (["--input", "-"] if data is not None else [])
    result = subprocess.run(cmd, input=data, capture_output=True, text=True, check=False)
    if result.returncode == 0:
        return result.stdout
    if any(f"(HTTP {status})" in result.stderr for status in ok_status):
        return None
    sys.exit(f"gh api {' '.join(args)} failed: {result.stderr.strip()}")


def gh_list(path, fields):
    """Every item of a paginated list endpoint, reduced to `fields`, one JSON object per output line."""
    out = gh("--paginate", path, "--jq", f".[] | {{{fields}}} | tojson")
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def should_run(event):
    action = event.get("action")
    if action in ("labeled", "unlabeled"):
        return is_managed_label(event.get("label", {}).get("name", ""))
    if action == "edited":
        return "title" in event.get("changes", {})
    return True


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repo = os.environ["GITHUB_REPOSITORY"]
    pr = event["pull_request"]
    if pr.get("draft") or not should_run(event):
        print("Nothing to do for this event.")
        return
    number = pr["number"]
    base = f"repos/{repo}"

    files = gh_list(f"{base}/pulls/{number}/files", "filename, previous_filename, changes")
    if len(files) != min(pr["changed_files"], MAX_LISTED_FILES):
        sys.exit(f"Incomplete file list: {len(files)} of {pr['changed_files']}")
    if len(files) < pr["changed_files"]:
        print(f"GitHub lists {len(files)} of the {pr['changed_files']} changed files; tagging from those.")
    commits = gh_list(f"{base}/pulls/{number}/commits", "author")

    arch_tag, area_tag, labels = compute(files)
    engines = engine_names(".") | {e for f in files for e in [area_of(f["filename"])[1]] if e}
    events = gh_list(f"{base}/issues/{number}/events", "event, rename, actor")
    renames = [{**e["rename"], "actor": e["actor"]} for e in events if e["event"] == "renamed"]
    if event.get("action") == "edited" and "title" in event.get("changes", {}):
        # The edit that started this run is the newest rename, whether or not the events list has it.
        renames.append({"from": event["changes"]["title"]["from"], "to": pr["title"], "actor": event.get("sender")})
    kept_areas = touched_areas(files) if area_set_by_person(renames, engines) else set()
    title = retitle(pr["title"], arch_tag, area_tag, engines, kept_areas)
    if title != pr["title"]:
        print(f"Title: {pr['title']!r} -> {title!r}")
        gh("-X", "PATCH", f"{base}/pulls/{number}", "-f", f"title={title}")

    current = [label["name"] for label in pr["labels"]]
    add, remove = label_changes(current, labels)
    for name in add:
        color = AREA_LABEL_COLORS.get(name, ARCH_LABEL_COLOR)
        gh("-X", "POST", f"{base}/labels", "-f", f"name={name}", "-f", f"color={color}", ok_status=(422,))
    if add:
        gh("-X", "POST", f"{base}/issues/{number}/labels", input_json={"labels": add})
    for name in remove:
        gh("-X", "DELETE", f"{base}/issues/{number}/labels/{urllib.parse.quote(name)}", ok_status=(404,))
    print(f"Labels: +{add} -{remove}")

    current_assignees = [user["login"] for user in pr["assignees"]]
    assignees = assignees_to_add(pr["user"], commits, current_assignees)
    if assignees:
        gh("-X", "POST", f"{base}/issues/{number}/assignees", input_json={"assignees": assignees})
    print(f"Assignees: +{assignees}")


if __name__ == "__main__":
    main()
