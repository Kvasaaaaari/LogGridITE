"""Tests of hpc/refv4_submit.sh with a stand-in for sbatch (nothing is submitted)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FAKE_SBATCH = """#!/bin/bash
[ "$ITE_STAGE" != "${FAIL_STAGE:-}" ] || exit 1
n=$(( $(cat "$FAKE_DIR/count" 2> /dev/null || echo 100) + 1 ))
echo "$n" > "$FAKE_DIR/count"
echo "$n|$ITE_STAGE|$TAU_MAX|$P|$N|$ITE_N_REF|$ITE_CUTOFF_REF|$OUT|$REPO|${ITE_REF_NEW:-}|${ITE_REF_V3:-}|$ITE_JULIA_DEPOT|$*" >> "$FAKE_DIR/calls"
echo "$n"
"""


@pytest.fixture
def cluster(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """A clean clone with the script, a v3 cache, and a fake sbatch on PATH."""
    repo, fake = tmp_path / "repo", tmp_path / "bin"
    (repo / "hpc").mkdir(parents=True)
    fake.mkdir()
    shutil.copy(ROOT / "hpc" / "refv4_submit.sh", repo / "hpc")
    (repo / ".gitignore").write_text("logs/\n", encoding="utf-8")
    (fake / "sbatch").write_text(FAKE_SBATCH, encoding="utf-8")
    (fake / "scancel").write_text('#!/bin/bash\necho "$*" >> "$FAKE_DIR/cancelled"\n', encoding="utf-8")
    (fake / "sinfo").write_text(
        "#!/bin/bash\nprintf '%s\\n' ${FAKE_NODES:-met-cl-lx017 th-cl-rome01n3 th-cl-hua27 th-cl-rome05n1 met-cl-lx017}\n",
        encoding="utf-8",
    )
    for tool in ("sbatch", "scancel", "sinfo"):
        (fake / tool).chmod(0o755)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run([*git, *args], cwd=repo, check=True)
    v3 = tmp_path / "scratch/imaginary_time_evo/runs/paper-itensor-L100-P16-fig12-samenode/refs_cache_v3_n16.jls"
    v3.parent.mkdir(parents=True)
    v3.write_text("v3", encoding="utf-8")
    (tmp_path / "work/.julia/packages").mkdir(parents=True)
    env = {
        "PATH": f"{fake}:{os.environ['PATH']}", "HOME": str(tmp_path), "FAKE_DIR": str(tmp_path),
        "SCRATCH": str(tmp_path / "scratch"), "WORK": str(tmp_path / "work"),
    }
    return repo, env


def run(repo: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["hpc/refv4_submit.sh", *args], cwd=repo, env=env, capture_output=True, text=True, check=False)


def test_print_mode_submits_and_creates_nothing(cluster: tuple[Path, dict[str, str]]) -> None:
    repo, env = cluster
    proc = run(repo, env)
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr.count("sbatch --parsable") == 5
    assert not Path(env["FAKE_DIR"], "calls").exists()
    assert not Path(env["SCRATCH"], "LogGridITE").exists()


def test_submit_chain(cluster: tuple[Path, dict[str, str]]) -> None:
    repo, env = cluster
    proc = run(repo, env, "submit")
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[-1] == "ref=101 refmerge=102 fig1=103 bench=104 radau=105"
    calls = [line.split("|") for line in Path(env["FAKE_DIR"], "calls").read_text().splitlines()]
    assert [c[1] for c in calls] == ["ref", "refmerge", "fig1", "bench", "radau"]
    assert all(c[2:6] == ["16", "10", "100", "16"] for c in calls)
    assert [c[6] for c in calls] == ["1e-14", "1e-14", "1e-12", "1e-12", "1e-12"]
    assert all(Path(c[8]) == repo.resolve() or Path(c[8]) == repo for c in calls)
    assert all("--exclude=met-cl-lx017,th-cl-hua27 " in c[-1] for c in calls)
    assert "--dependency" not in calls[0][-1]
    assert "--dependency=afterok:101" in calls[1][-1]
    assert all("--dependency=afterok:102 --kill-on-invalid-dep=yes" in c[-1] for c in calls[2:])
    new = Path(calls[1][9])
    assert Path(calls[1][10]).read_text() == "v3"
    assert new.parent == Path(calls[0][7]) == Path(calls[1][7])
    for call in calls[2:]:
        assert (Path(call[7]) / "refs_cache_v3_n16.jls").readlink() == new
        assert f"ref_cache={new}, job 101, cutoff_ref 1e-14" in (Path(call[7]) / "manifest-ref.txt").read_text()
    assert (repo / "logs").is_dir()
    again = run(repo, env, "submit")
    assert again.returncode == 1 and "exists" in again.stderr


@pytest.mark.parametrize(("stage", "cancelled"), [("ref", None), ("refmerge", "101"), ("bench", "101 102 103")])
def test_failed_sbatch_cancels_the_jobs_before_it(
    cluster: tuple[Path, dict[str, str]], stage: str, cancelled: str | None
) -> None:
    repo, env = cluster
    proc = run(repo, {**env, "FAIL_STAGE": stage}, "submit")
    assert proc.returncode == 1 and "submission failed" in proc.stderr
    log = Path(env["FAKE_DIR"], "cancelled")
    assert (log.read_text().strip() if log.exists() else None) == cancelled


def test_depot_override_reaches_the_jobs(cluster: tuple[Path, dict[str, str]], tmp_path: Path) -> None:
    repo, env = cluster
    env = {**env, "ITE_JULIA_DEPOT": str(tmp_path / "depot")}
    proc = run(repo, env, "submit")
    assert proc.returncode == 1 and "no Julia packages" in proc.stderr  # not instantiated yet
    (tmp_path / "depot/packages").mkdir(parents=True)
    assert run(repo, env, "submit").returncode == 0
    calls = Path(env["FAKE_DIR"], "calls").read_text().splitlines()
    assert {line.split("|")[11] for line in calls} == {env["ITE_JULIA_DEPOT"]}


@pytest.mark.parametrize("override", [None, "depot"])
def test_init_modules_depot(tmp_path: Path, override: str | None) -> None:
    env = {"PATH": os.environ["PATH"], "WORK": str(tmp_path / "work")}
    if override:
        env["ITE_JULIA_DEPOT"] = str(tmp_path / override)
    script = f'module() {{ :; }}; source "{ROOT}/env/init_modules.sh" > /dev/null; echo "$JULIA_DEPOT_PATH"'
    out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout
    want = tmp_path / override if override else tmp_path / "work/.julia"
    assert out.strip() == f"{want}:"
    assert want.is_dir() and (tmp_path / "work").exists() == (override is None)


def test_node_filter(cluster: tuple[Path, dict[str, str]]) -> None:
    repo, env = cluster
    proc = run(repo, {**env, "FAKE_NODES": "met-cl-lx017 th-cl-hua27"})
    assert proc.returncode == 1 and "no node th-cl-rome*" in proc.stderr
    proc = run(repo, {**env, "FAKE_NODES": "th-cl-rome01n3"})
    assert proc.returncode == 0 and "--exclude" not in proc.stderr


def test_refuses_relative_runs(cluster: tuple[Path, dict[str, str]]) -> None:
    repo, env = cluster
    proc = run(repo, {**env, "RUNS": "runs"}, "submit")
    assert proc.returncode == 1 and "absolute" in proc.stderr
    assert not (repo / "runs").exists()


def test_refuses_dirty_checkout_and_missing_v3(cluster: tuple[Path, dict[str, str]]) -> None:
    repo, env = cluster
    (repo / "x.txt").write_text("x", encoding="utf-8")
    dirty = run(repo, env, "submit")
    assert dirty.returncode == 1 and "not clean" in dirty.stderr
    (repo / "x.txt").unlink()
    missing = run(repo, {**env, "V3": str(repo / "none.jls")}, "submit")
    assert missing.returncode == 1 and "missing" in missing.stderr
    assert not Path(env["FAKE_DIR"], "calls").exists()
