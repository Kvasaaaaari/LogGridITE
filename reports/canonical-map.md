# Canonical map: one document per topic

Written 2026-11-03, after the audit of `reports/audit-2026-11-02.md` and the
documentation pass `529cb53` + `1370d94`.

## 1. The map

| Topic | Canonical document | Owns |
|---|---|---|
| entry, environment, build | [`README.md`](../README.md) | setup, library checkouts, short algorithm summaries |
| plan, baseline, milestones, decisions | [`PROJECT.md`](../PROJECT.md) | everything that is planned or in progress |
| coding and layout rules | [`AGENTS.md`](../AGENTS.md) | library-first rule, layout table, conventions |
| navigation | [`000_Index_MOC.md`](../000_Index_MOC.md) | index and reading paths only |
| implicit trapezoid | [`docs/trapezoid.md`](../docs/trapezoid.md) | Eq. (4), shift, delegated `linsolve`, QN path, cost |
| spectral Gauss–Legendre | [`docs/spectral.md`](../docs/spectral.md) | order-`2p` system, stage MPO, `p=1` reduction, dense-only limit |
| explicit Heun | [`docs/heun.md`](../docs/heun.md) | predictor–corrector, `R(z)`, `h_crit`, failure experiment |
| Fig. 1 pilot results | [`docs/benchmarks.md`](../docs/benchmarks.md) | model, reference, parameters, the five final numbers, caveats |
| small-system verification | [`test/mps_bench/README.md`](../test/mps_bench/README.md) | DMRG / trapezoid / Heun / spectral tables vs dense ED |
| Fig. 1 runner | [`test/fig/README.md`](../test/fig/README.md) | commands, files, artifacts, qualitative findings |
| test overview | [`test/README.md`](../test/README.md) | what each script checks, environment split |
| cluster execution | [`hpc/README.md`](../hpc/README.md) | paths, modules, `sbatch` scripts, validation gate |
| reference material | [`ref/README.md`](../ref/README.md), [`ref/docs/custom_linsolver.md`](../ref/docs/custom_linsolver.md), [`ref/itensor_symmetry.md`](../ref/itensor_symmetry.md) | removed solver and its history, QN/symmetry investigation |
| this audit | [`reports/audit-2026-11-02.md`](../reports/audit-2026-11-02.md) | findings, evidence, what was fixed |

## 2. Duplicates and contradictions: which copy won

| Content | Copies before | Authoritative now | Other copies |
|---|---|---|---|
| Fig. 1 final numbers | `docs/baseline.md`, `test/fig/README.md`, `PROJECT.md` §3 | `docs/benchmarks.md` | `PROJECT.md` keeps a one-line status row; `test/fig/README.md` keeps qualitative findings and the image |
| trapezoid verification numbers | `docs/trapezoid.md` §11, `test/mps_bench/README.md` | `test/mps_bench/README.md` | §11 keeps the check description and interpretation |
| spectral verification numbers | `docs/spectral.md` §8, `test/mps_bench/README.md` | `test/mps_bench/README.md` | §8 keeps A–E definitions and interpretation |
| custom-solver comparison | `ref/docs/custom_linsolver.md`, `ref/docs/custom_linsolver_to_delegated.md` | `ref/docs/custom_linsolver.md` §11 (merged) | none |
| plan and status | `PROJECT.md`, MOC prose | `PROJECT.md` | MOC links only |
| document inventory | MOC table, `AGENTS.md` layout | MOC | `AGENTS.md` describes roles, not files |

Contradictions removed: index count (12 → 15), `10^-13` vs `1.0e-12`
(now 1e-12), `p=6` in a driver header that loops over `(4,5)`, `P=8` in a
header whose code defaults to `P=4`, shift missing from the README formula,
`PROJECT.md:144` cited for a model caveat, "reproduction of Fig. 1" vs a
structural pilot, and an "only isolated note" claim that was false.

## 3. Rules that keep it this way

1. One canonical document per topic; a second copy must link, not restate.
2. Plan and status live only in `PROJECT.md`.
3. Result tables live in exactly one place: Fig. 1 in `docs/benchmarks.md`,
   small-system checks in `test/mps_bench/README.md`.
4. Reference or experimental code lives under `ref/` and says so.
5. A new note needs a genuinely new topic, a MOC entry and at least one
   inbound link from a topic note.
6. No new top-level folders for notes.

These rules are mirrored in `000_Index_MOC.md` (maintenance rules) and
`PROJECT.md` §6; the MOC copy is the one to edit if the policy changes.

## 4. Open items

- `docs/benchmarks.md` still records the run provenance as
  `aef2337 + uncommitted tree`; it should name the commit whose tree holds the
  CSVs (`529cb53`).
- `test/mps_bench` results remain print-only; the tables have no artifact.
- No single CI entry point.
