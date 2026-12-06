---
name: ite-docs
description: >-
  Documentation maintenance, benchmark recording, and repository governance role
  for imaginary_time_evo. Use when updating PROJECT.md, docs/benchmarks*.md,
  000_Index_MOC.md, or auditing links/naming with test/check_repo_hygiene.py.
---

# ITE Documentation & Governance Role

Project-local workflow for keeping `imaginary_time_evo` documentation single-source, concise, and cache-friendly.

## 1. Single-Source Ownership Map
Never create duplicate notes, `linked_docs/`, or status summaries outside these canonical homes:
- `PROJECT.md`: project plan, §3 current baseline, §8 milestones, §10 open decisions, §11 immediate next actions.
- `000_Index_MOC.md`: single index of all canonical notes in `docs/` and `ref/`.
- `docs/benchmarks.md`: benchmark hub; `docs/benchmarks_pilot_L16.md` ($L = 16$ workstation); `docs/benchmarks_paper_L100.md` ($L = 100$ cluster). Do not duplicate tables in `test/**/README.md`.
- `docs/<method>.md`: formula-level method notes (`trapezoid.md`, `heun.md`, `spectral.md`, `telum_migration.md`).
- `reports/<kebab-case>.md`: immutable dated audit snapshots, always registered in `reports/README.md`.

## 2. Large-Doc Read Discipline (Prevent Context Bloat)
- `docs/benchmarks_paper_L100.md` (~44 KB), `docs/spectral.md` (~43 KB), and `docs/trapezoid.md` (~31 KB) must **never** be blind-read in full.
- Always locate target sections first via `grep -n "^##" <file>`, then `read_file` only the relevant line range (≤ 150 lines per call).
- When ingesting `cluster_results/` metrics, summarize CSVs with a short Python script instead of reading raw CSV files verbatim.

## 3. Handoff Anchor Hygiene
- At the end of any milestone or benchmark sync, update `PROJECT.md` §3 (baseline table) and §11 (next actions) in ≤ 20 lines so future conversations can boot cleanly in ~35k–45k tokens without reading chat history.
- Keep `AGENTS.md` lean; do not add transient status or role runbooks to `AGENTS.md`.

## 4. Mandatory Exit Gate
Before finishing any doc or layout edit, run:
```bash
uv run python test/check_repo_hygiene.py
```
Confirm zero errors (naming regex, `cluster_results/` required files, `000_Index_MOC.md` coverage, and relative Markdown link resolution).
