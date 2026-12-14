# Project instructions

- Plan, milestone state, document map and the Claude/Antigravity collaboration protocol live in `STATUS.md`; read it before starting and keep its Active work table current.
- Check `ITensors`/`ITensorMPS`/stdlib before writing nontrivial routines; put experimental code in `ref/`, not `src/`.
- Run `L <= 16` locally; run `L = 100` / `x86_64+MKL` on LMU `kng` SLURM (`$WORK` depot, `$SCRATCH` outputs; never compute on login nodes).
- Verify before finishing:
  - `uv run python test/check_repo_hygiene.py`
  - `uv run pytest`
  - `julia --project=. test/runtests.jl`
