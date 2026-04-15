# Oracle critique (template)

Use this checklist when reviewing a change set or release candidate. Assign roles explicitly; capture findings per axis.

## Roles

- **Reviewer A — Correctness / scientific:** numerics, parity with references, sign conventions, edge cases.
- **Reviewer B — API / UX:** naming, defaults, error messages, CLI vs programmatic surfaces stay consistent.
- **Reviewer C — Operations:** dependencies, CI, docs build, optional extras (`io`, `upstream`, `docs`), reproducibility.

## Axes

1. **Correctness:** Are tensor layouts and solver paths documented and tested? Any silent symmetry assumptions?
2. **API:** Is there a single orchestration path (e.g. `psax.run.pipeline`) reused by the CLI?
3. **Ops:** Can a fresh clone install and test without undisclosed local-only steps?

## Output

- **Blocking issues** (must fix before merge)
- **Non-blocking notes** (follow-ups, tech debt)
- **Suggested tests** (one line each)

## Delegation

For large reviews, run separate passes per axis (or separate agents) **after** baseline tests pass; merge critiques into one decision.
