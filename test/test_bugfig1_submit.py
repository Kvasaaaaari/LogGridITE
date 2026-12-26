"""Tests of hpc/bugfig1_submit.sh and the bugfig1 stage with stand-ins (nothing is submitted)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
OUT = "scratch/LogGridITE/runs/paper-itensor-L100-P16-bugfig1"
V4 = "scratch/LogGridITE/runs/paper-itensor-L100-P10-ref-c14/refs_cache_v4_n16.jls"


def script(path: Path, text: str) -> None:
    path.write_text("#!/bin/bash\n" + text, encoding="utf-8")
    path.chmod(0o755)


@pytest.fixture
def cluster(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A clean clone with the scripts, a v4 cache, and fake cluster tools on PATH."""
    repo, fake = tmp_path / "repo", tmp_path / "bin"
    for d in (repo / "hpc", repo / "env", fake, tmp_path / "work/.julia/packages", (tmp_path / V4).parent):
        d.mkdir(parents=True)
    for name in ("bugfig1_submit.sh", "paper_samenode.sbatch"):
        shutil.copy(ROOT / "hpc" / name, repo / "hpc")
    (repo / "env/init_modules.sh").write_text('export JULIA_DEPOT_PATH="$ITE_JULIA_DEPOT:"\n', encoding="utf-8")
    (repo / ".gitignore").write_text("logs/\n", encoding="utf-8")
    (tmp_path / V4).write_text("v4", encoding="utf-8")
    script(fake / "sbatch", '[ -z "${FAIL:-}" ] || exit 1\n'
           'echo "$ITE_STAGE|$ITE_BUG_ARMS|$N|$TAU_MAX|$P|$OUT|$REPO|$*" >> "$FAKE_DIR/calls"\necho 101\n')
    script(fake / "sinfo", "printf '%s\\n' met-cl-lx017 th-cl-rome01n3 th-cl-hua27\n")
    script(fake / "julia", '[ "$1" = --version ] || echo "$*" >> "$FAKE_DIR/julia"\n')
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run([*git, *args], cwd=repo, check=True)
    env = {
        "PATH": f"{fake}:{os.environ['PATH']}", "HOME": str(tmp_path), "FAKE_DIR": str(tmp_path),
        "SCRATCH": str(tmp_path / "scratch"), "WORK": str(tmp_path / "work"),
    }
    return repo, env


def run(repo: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([*args], cwd=repo, env=env, capture_output=True, text=True, check=False)


def test_print_submit_and_continue(cluster: tuple[Path, dict[str, str]], tmp_path: Path) -> None:
    repo, env = cluster
    submit = "hpc/bugfig1_submit.sh"
    proc = run(repo, env, submit)
    assert proc.returncode == 0, proc.stderr
    assert "sbatch --parsable --array=0-2 --mem=16G --time=12:00:00" in proc.stderr
    assert not (tmp_path / "calls").exists() and not (tmp_path / OUT).exists()

    assert run(repo, {**env, "ONLY": "1"}, submit, "submit").returncode == 1  # nothing to continue
    failed = run(repo, {**env, "FAIL": "1"}, submit, "submit")
    assert failed.returncode == 1 and not (tmp_path / OUT).exists()

    proc = run(repo, env, submit, "submit")
    assert proc.returncode == 0 and proc.stdout.splitlines()[-1] == "job=101"
    call = (tmp_path / "calls").read_text().strip().split("|")
    assert call[:5] == ["bugfig1", "bugF:4 bugF:8 bug:4", "100", "1024", "16"]
    assert Path(call[5]) == tmp_path / OUT and "--exclude=met-cl-lx017,th-cl-hua27 " in call[7]
    assert (tmp_path / OUT / "refs_cache_v4_n16.jls").readlink() == tmp_path / V4

    again = run(repo, env, submit, "submit")
    assert again.returncode == 1 and "exists" in again.stderr
    assert run(repo, {**env, "ONLY": "1"}, submit, "submit").returncode == 0
    assert "--array=1 " in (tmp_path / "calls").read_text().splitlines()[-1]


def test_refuses_dirty_checkout_and_missing_v4(cluster: tuple[Path, dict[str, str]], tmp_path: Path) -> None:
    repo, env = cluster
    proc = run(repo, {**env, "V4": str(tmp_path / "none.jls")}, "hpc/bugfig1_submit.sh", "submit")
    assert proc.returncode == 1 and "missing" in proc.stderr
    (repo / "new").write_text("x", encoding="utf-8")
    proc = run(repo, env, "hpc/bugfig1_submit.sh", "submit")
    assert proc.returncode == 1 and "not clean" in proc.stderr
    assert not (tmp_path / "calls").exists()


@pytest.mark.parametrize(("task", "arms"), [(None, ["bugF 4", "bugF 8", "bug 4"]), ("1", ["bugF 8"]), ("3", [])])
def test_stage_runs_the_arm_of_the_task(
    cluster: tuple[Path, dict[str, str]], tmp_path: Path, task: str | None, arms: list[str]
) -> None:
    repo, env = cluster
    out = tmp_path / OUT
    env = {**env, "ITE_STAGE": "bugfig1", "OUT": str(out), "REPO": str(repo), "ITE_JULIA_DEPOT": str(tmp_path / "d")}
    if task:
        env["SLURM_ARRAY_TASK_ID"] = task
    missing = run(repo, env, "bash", "hpc/paper_samenode.sbatch")
    assert missing.returncode == 1 and "missing reference cache" in missing.stderr
    (out / "refs_cache_v4_n16.jls").symlink_to(tmp_path / V4)
    proc = run(repo, env, "bash", "hpc/paper_samenode.sbatch")
    assert proc.returncode == (0 if arms else 1), proc.stderr
    log = tmp_path / "julia"
    calls = log.read_text().splitlines() if log.exists() else []
    assert calls == [
        f"--project=. ref/bug_fig1.jl {a} 100 1024 16 {out}/refs_cache_v4_n16.jls {out}" for a in arms
    ]
