# LogGridITE

Log-grid imaginary-time evolution (ITE): MPS imaginary-time evolution on logarithmic grids (Zima et al., arXiv:2606.02930).

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl
uv sync
uv run python test/check_repo_hygiene.py
uv run pytest
```
