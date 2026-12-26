# Contributing to Plasm

## Hooks

```sh
pip install pre-commit && pre-commit install
```

This installs a pre-commit hook (ruff, shellcheck) and a pre-push hook (comment slop, below). CI runs
ruff on every Python file and the comment-slop check on every pull request. To skip it for one push: `SKIP=comment-slop git push`.

## Comments

Comment the non-obvious *why*, never the *what*: a register map, a kernarg layout, a hazard, or an
invariant the code relies on. `ci/check_comment_slop.py` checks the comments a push or PR adds and
fails on:

- **Repeated explanations**: one concept explained at three or more sites. Explain it once, where the
  surprising thing happens, and point there (`see k_gqa_wmma_pf.asm`) from the others.
- **Oversized blocks**: more than 12 comment lines (40 for the header of a new file). Design notes
  belong in the PR description or `docs/`.
- **Claims without evidence.** A comment is never re-measured, so a claim in one outlives the code it
  described:
  - *performance*: `58 us`, `17 GB/s`, `~60x faster`, `-868/step`, `bandwidth-bound`, `bottleneck`;
  - *mechanism*: `the L2 coalesces these`, `because the CP ...`, `avoids bank conflicts`,
    `hides the latency`;
  - *hype*: `ZERO barriers`, `(interleaved!)`, `massively`;
  - *change narration*: `previously`, `no longer`, `the old kernel`. That is the commit message.

  A claim that cites its evidence passes: `see docs/...`, `PR #125`, an issue, a URL, or an ISA
  section. Otherwise state only what the code does, and put the measurement in the PR description.

Run it by hand on a branch with `python3 ci/check_comment_slop.py --from-ref origin/main`.
