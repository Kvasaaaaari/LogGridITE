# Reports

Read-only analyses and design records that are inputs to the project rather
than part of its production documentation.  They are dated snapshots: they
describe the repository as it was when written and are not maintained
alongside the code.

| Report | Date | Contents |
|---|---|---|
| [`audit-2026-11-02.md`](audit-2026-11-02.md) | 2026-11-02 | full consistency audit (code, comments, documentation, recorded outputs vs Zima et al. arXiv:2606.02930): inventory, P1–P3 findings with evidence, claim matrix, recorded-output audit, list of items that need a rerun, top actions |
| [`canonical-map.md`](canonical-map.md) | 2026-11-03 | which document owns which topic after the documentation pass, which duplicate won, the rules that keep it that way, and the open items |
| [`paper-L100-dense-postmortem-2026-11-16.md`](paper-L100-dense-postmortem-2026-11-16.md) | 2026-11-16 | archived initial dense ($L = 100$) reproduction snapshot (`P16` Fig. 1 & `P8` Fig. 2) and full four-part root-cause postmortem comparing against the QN campaign |
| [`paper-L100-phase1-ablations-2026-12-04.md`](paper-L100-phase1-ablations-2026-12-04.md) | 2026-12-04 | archived `v1`/`v2` QN ablations, superseded `v3` Broadwell (`th-cl-hua27`) Fig. 1 timing baseline, and Phase 1/2 Spectral endpoint, interior & residual diagnostics |

Neither file is a source of truth for the code.  Where a report and a
canonical document disagree, the canonical document wins — see
[`canonical-map.md`](canonical-map.md) §1 for the map.
