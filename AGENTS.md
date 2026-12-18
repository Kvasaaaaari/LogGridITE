# Project instructions

- Plan, milestone state, document map and the Claude/Antigravity collaboration protocol live in `STATUS.md`; read it before starting and keep its Active work table current.
- Check `ITensors`/`ITensorMPS`/stdlib before writing nontrivial routines; put experimental code in `ref/`, not `src/`.
- Routing (STATUS.md §8): Mac for `L <= 16` / `L = 8` scans, pilots and tests; Colab High-RAM CPU (`hpc/colab_session.sh`) for non-timing probes that need memory (`L = 100`, `N_B = 29`); LMU `kng` SLURM for every timing cited in a report or COLLAB table (one `hpc/paper_samenode.sbatch` job) and for `x86_64` (and future `MKL.jl`) (`$WORK` depot, `$SCRATCH` outputs; never compute on login nodes).  No Mac or Colab walltime in tables.
- On the Mac, background or batch julia only through `scripts/jrun` (the `.claude/hooks/jrun_guard.py` hook blocks the rest), many points in one process, `JRUN_SLOTS` sized from measured peak RSS (<= ~50 % of RAM).  Long runs write outside `~/Documents` (Google Drive mirrors it and has overwritten files that were still being written).
- Verify before finishing:
  - `uv run python test/check_repo_hygiene.py`
  - `uv run pytest`
  - `julia --project=. test/runtests.jl`
