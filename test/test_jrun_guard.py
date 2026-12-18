"""Regression tests for the Bash PreToolUse guard .claude/hooks/jrun_guard.py."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parent.parent / ".claude" / "hooks" / "jrun_guard.py"
_spec = importlib.util.spec_from_file_location("jrun_guard", HOOK)
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


@pytest.fixture(autouse=True)
def _no_slots_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JRUN_SLOTS", raising=False)


def _decide(cmd: str, cwd: Path, background: bool = False) -> str | None:
    payload = {
        "tool_name": "Bash",
        "cwd": str(cwd),
        "tool_input": {"command": cmd, "run_in_background": background},
    }
    return guard.decide(payload)


@pytest.fixture
def scripts(tmp_path: Path) -> Path:
    (tmp_path / "direct.sh").write_text("#!/bin/bash\ncd \"$(dirname \"$0\")\"\njulia --project=. x.jl \"$1\"\n")
    (tmp_path / "gated.sh").write_text("#!/bin/bash\nscripts/jrun --project=. x.jl \"$1\"\n")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "run_job").write_text("#!/usr/bin/env bash\nset -e\nexec julia -e 1  # comment\n")
    (tmp_path / "fanout.sh").write_text("#!/bin/bash\nxargs -P 6 -n1 bash gated.sh < jobs.txt\n")
    (tmp_path / "setup.sh").write_text(
        "#!/bin/bash\ncommand -v sem > /dev/null || apt-get install -y parallel time\n"
        "julia --project=. -e 'using Pkg; Pkg.instantiate()'\n"
    )
    # An apostrophe in a comment must not push the parser into the regex fallback,
    # and `sem` in a comment is not a fan-out.
    (tmp_path / "commented.sh").write_text(
        "#!/bin/bash\n# don't wrap this in sem: inside Slurm it's plain julia\n"
        "if [ -n \"${SLURM_JOB_ID:-}\" ]; then launch=julia; else launch=scripts/jrun; fi\n"
        "$launch x.jl\n"
    )
    return tmp_path


BLOCKED = [
    ("julia --project=. ref/m7_crossover.jl scan", True, "starts julia directly"),
    ("nohup julia -e 1 > log 2>&1 &", False, "starts julia directly"),
    ("julia --project=. x.jl &", False, "starts julia directly"),
    ("cat jobs.txt | xargs -P 3 -n1 julia --project=. run.jl", False, "under `xargs`"),
    ("for f in a b; do julia $f.jl; done &", False, "starts julia directly"),
    ("/usr/bin/time -l julia x.jl &", False, "under `time`"),
    ("env JULIA_NUM_THREADS=1 nohup ~/.juliaup/bin/julia x.jl &", False, "under `env`"),
    ("bash -c 'cd /tmp && julia -e 1'", True, "starts julia directly"),
    ("bash direct.sh 1", True, "in "),
    ("cd sub && ./run_job &", False, "in "),
    ("xargs -n1 bash direct.sh < jobs.txt", False, "in "),
    ("xargs -P 8 -n1 scripts/jrun x.jl < jobs.txt", False, "more than JRUN_SLOTS=3"),
    ("xargs -P0 -n1 scripts/jrun x.jl < jobs.txt", False, "unlimited"),
    ("JRUN_SLOTS=2 xargs -P 3 scripts/jrun x.jl", False, "more than JRUN_SLOTS=2"),
    ("xargs -P $N scripts/jrun x.jl", False, "cannot read the job count"),
    ("parallel -j 6 scripts/jrun ::: a b", False, "more than JRUN_SLOTS=3"),
    ("bash fanout.sh", False, "more than JRUN_SLOTS=3"),
    ("bash setup.sh", True, "starts julia directly"),
    ("time nohup julia x.jl", False, "starts julia directly"),
    ("nice -n 5 xargs -P 8 scripts/jrun x.jl", False, "more than JRUN_SLOTS=3"),
    # a here-document run by a shell is a script
    ("bash <<'EOF'\nnohup julia x.jl &\nEOF", False, "starts julia directly"),
    ("cat <<EOF | sh\njulia x.jl\nEOF", True, "starts julia directly"),
    ("bash -s <<-EOF\n\tjulia x.jl\n\tEOF", True, "starts julia directly"),
    # cutting a body out must not hide commands after its terminator
    ("cat > f <<'EOF'\nx\nEOF\nnohup julia x.jl &", False, "starts julia directly"),
    # R-36: a quoted `#` is not a comment
    ('echo "# hi" && nohup julia x.jl &', False, "starts julia directly"),
    ("grep -v '#' jobs.txt | xargs -P 8 scripts/jrun x.jl", False, "more than JRUN_SLOTS=3"),
    # R-36: `time` with options is a wrapper, not a keyword
    ("time -p nohup julia x.jl", False, "starts julia directly"),
    ("time -p julia x.jl &", False, "starts julia directly"),
    ("time -p xargs -P 8 scripts/jrun x.jl", False, "more than JRUN_SLOTS=3"),
    # R-36: a `<<` in a comment or in quotes is not a here-document
    ("# cat <<EOF\nnohup julia x.jl &\nEOF", False, "starts julia directly"),
    ('echo "use <<EOF"\nnohup julia x.jl &\nEOF', False, "starts julia directly"),
    # R-36: shells reading stdin with operands or option values; here-strings
    ("bash -s arg1 <<'EOF'\nnohup julia x.jl &\nEOF", False, "starts julia directly"),
    ("bash -o pipefail <<'EOF'\nnohup julia x.jl &\nEOF", False, "starts julia directly"),
    ("bash <<< 'nohup julia x.jl &'", True, "starts julia directly"),
    ("bash <<< 'nohup julia x.jl &'", False, "starts julia directly"),
    # R-36: wrapper options with non-numeric values
    ("env -u FOO nohup julia x.jl", False, "starts julia directly"),
    ("sudo -u root xargs -P 8 scripts/jrun x.jl", False, "more than JRUN_SLOTS=3"),
    # R-36: quoted parallel/sem templates and command substitutions
    ("parallel -j 2 'julia {}' ::: a b", False, "under `parallel`"),
    ("sem -j 3 'julia x.jl'", False, "under `sem`"),
    ("`julia x.jl` &", False, "starts julia directly"),
    ("echo $(nohup julia x.jl)", False, "starts julia directly"),
    ("x=$(julia -e 1) &", False, "starts julia directly"),
]

ALLOWED = [
    ("julia --project=. test/runtests.jl", False),
    ("julia --project=. -e 1 2>&1 | tee log", False),
    ("scripts/jrun --project=. ref/m7_crossover.jl scan", True),
    ("nohup scripts/jrun x.jl > log 2>&1 &", False),
    ("cat jobs.txt | xargs -P 3 -n1 scripts/jrun x.jl", False),
    ("JRUN_SLOTS=2 xargs -P 2 -n1 scripts/jrun x.jl < jobs.txt", False),
    ("export JRUN_SLOTS=4; xargs -P $JRUN_SLOTS scripts/jrun x.jl", False),
    ("bash gated.sh 1", True),
    ("bash direct.sh 1", False),
    ("ps -axo pid,stat,rss,command | grep '[j]ulia'", True),
    ("command -v julia &", False),
    ("pkill -TERM -f julia; sleep 1 &", False),
    ("xargs -n1 echo < jobs.txt", False),
    ("sleep 5", True),
    ("bash -n setup.sh && bash -n direct.sh", True),
    ("command -v sem && sem --version", False),
    ("apt-get install -y parallel time", True),
    ("sudo apt-get install -y parallel", True),
    ("brew install parallel; grep -c xargs notes.txt", True),
    ("bash setup.sh", False),
    # here-document bodies are data for cat/python/git, not commands
    ("cat > list.txt <<'EOF'\ndirect.sh\nsetup.sh\nEOF\nxargs git add -- < list.txt", True),
    ("python3 - <<'EOF'\nimport os  # it's data\nprint('julia x.jl &')\nEOF", True),
    ("git commit -F - <<EOF\nRun julia x.jl & under nohup\nEOF", True),
    # a quoted `<<` without a terminator line is not a here-document
    ('python3 -c "print(1 << 2)"', True),
    ("bash commented.sh", True),
    ("nohup bash commented.sh > log 2>&1 &", False),
    # R-36: background status is per pipeline / and-or list, not command-wide
    ("find . -name '*.tmp' | xargs rm -f && julia --project=. test/runtests.jl", False),
    ("sleep 1 & julia --project=. -e 1", False),
    ("nohup scripts/jrun x.jl > log 2>&1 & julia --project=. test/runtests.jl", False),
    # R-36: parallel/sem options end at the command template; --dry-run runs nothing
    ("sem --id x scripts/jrun x.jl -P 8", False),
    ("parallel --dry-run echo ::: 1 2 3 4", False),
    ("parallel -j 2 scripts/jrun x.jl ::: a b", False),
    # quoted text is data
    ("echo 'nohup julia x.jl &'", False),
    ("echo \"`date`\" && julia --project=. -e 1", False),
]


@pytest.mark.parametrize(("cmd", "background", "fragment"), BLOCKED)
def test_blocks(cmd: str, background: bool, fragment: str, scripts: Path) -> None:
    reason = _decide(cmd, scripts, background)
    assert reason is not None, cmd
    assert fragment in reason, reason


@pytest.mark.parametrize(("cmd", "background"), ALLOWED)
def test_allows(cmd: str, background: bool, scripts: Path) -> None:
    assert _decide(cmd, scripts, background) is None, cmd


def test_slots_from_environment(monkeypatch: pytest.MonkeyPatch, scripts: Path) -> None:
    monkeypatch.setenv("JRUN_SLOTS", "4")
    assert _decide("xargs -P 4 scripts/jrun x.jl", scripts) is None
    assert _decide("xargs -P 5 scripts/jrun x.jl", scripts) is not None


def test_other_tools_pass(scripts: Path) -> None:
    payload = {"tool_name": "Write", "tool_input": {"file_path": "julia &"}}
    assert guard.decide(payload) is None


def test_unparseable_command_falls_back(scripts: Path) -> None:
    reason = _decide("nohup julia -e 'println(1) &", scripts)
    assert reason is not None and "unparsed" in reason


@pytest.mark.skipif(shutil.which("python3") is None, reason="hook runs under python3")
@pytest.mark.parametrize(("background", "code"), [(True, 2), (False, 0)])
def test_hook_exit_codes_under_python3(background: bool, code: int, tmp_path: Path) -> None:
    payload = {
        "tool_name": "Bash",
        "cwd": str(tmp_path),
        "tool_input": {"command": "julia -e 1", "run_in_background": background},
    }
    proc = subprocess.run(
        ["python3", str(HOOK)], input=json.dumps(payload), capture_output=True, text=True, check=False
    )
    assert proc.returncode == code, proc.stderr
    assert ("scripts/jrun" in proc.stderr) == (code == 2)
