"""Unit tests for the static repository linter (test/check_repo_hygiene.py)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from check_repo_hygiene import (
    ROOT,
    check_hpc_sbatch_rules,
    check_julia_source_rules,
    check_markdown_links,
    check_naming_and_artifacts,
    check_project_name_case,
    run_all_checks,
)


def test_live_repository_passes_hygiene() -> None:
    assert run_all_checks(ROOT) == []


def test_rejects_miscased_project_name(tmp_path: Path) -> None:
    miscased = "log" + "gridite"
    (tmp_path / "note.md").write_text(f"LogGridITE\n{miscased}\n", encoding="utf-8")
    errors: list[str] = []
    check_project_name_case(tmp_path, errors)
    assert errors == [f"note.md:2 spells LogGridITE as {miscased}"]


def test_rejects_undeclared_julia_import(tmp_path: Path) -> None:
    (tmp_path / "Project.toml").write_text('[deps]\nITensors = "9136182c"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "foo.jl").write_text(
        'module Foo\nusing QuadGK\nexport f\n"""doc"""\nfunction f() end\nend\n',
        encoding="utf-8",
    )
    errors: list[str] = []
    check_julia_source_rules(tmp_path, errors)
    assert any("undeclared package 'QuadGK'" in e for e in errors)


def test_rejects_hand_rolled_solver_in_src(tmp_path: Path) -> None:
    (tmp_path / "Project.toml").write_text('[deps]\nITensors = "9136182c"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "bad.jl").write_text(
        "module Bad\nusing ITensors\nfunction gmres_solve(A, b) end\nend\n",
        encoding="utf-8",
    )
    errors: list[str] = []
    check_julia_source_rules(tmp_path, errors)
    assert any("hand-rolled gmres_solve" in e for e in errors)


def test_rejects_undocumented_export(tmp_path: Path) -> None:
    (tmp_path / "Project.toml").write_text('[deps]\nITensors = "9136182c"\n', encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "nodoc.jl").write_text(
        "module NoDoc\nusing ITensors\nexport secret_step\nfunction secret_step() end\nend\n",
        encoding="utf-8",
    )
    errors: list[str] = []
    check_julia_source_rules(tmp_path, errors)
    assert any("missing a docstring" in e for e in errors)


def test_rejects_project_toml_local_sources(tmp_path: Path) -> None:
    (tmp_path / "Project.toml").write_text(
        '[deps]\nITensors = "9136182c"\n[sources]\nITensors = {path = "/Users/dev/ITensors"}\n',
        encoding="utf-8",
    )
    errors: list[str] = []
    check_julia_source_rules(tmp_path, errors)
    assert any("[sources]" in e for e in errors)
    assert any("hard-coded local paths" in e for e in errors)


def test_rejects_bad_sbatch_invariants(tmp_path: Path) -> None:
    (tmp_path / "hpc").mkdir()
    (tmp_path / "hpc" / "bad_job.sbatch").write_text(
        "#!/bin/bash\n#SBATCH --partition=cip\n#SBATCH --output=$SCRATCH/out.log\necho hi\n",
        encoding="utf-8",
    )
    errors: list[str] = []
    check_hpc_sbatch_rules(tmp_path, errors)
    assert any("partition 'cip'" in e for e in errors)
    assert any("unexpanded env var" in e for e in errors)
    assert any("init_modules.sh" in e for e in errors)
    assert any("manifest*.txt" in e for e in errors)


def test_rejects_naming_violations(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text("# bad root doc\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "custom_solver.jl").write_text("", encoding="utf-8")
    (tmp_path / "test" / "mps_bench").mkdir(parents=True)
    (tmp_path / "test" / "mps_bench" / "weird.jl").write_text("", encoding="utf-8")
    errors: list[str] = []
    check_naming_and_artifacts(tmp_path, errors)
    assert any("UPPERCASE.md" in e for e in errors)
    assert any("non-production token" in e for e in errors)
    assert any("test/mps_bench/" in e for e in errors)


def test_rejects_sbatch_syntax_and_unguarded_lscpu(tmp_path: Path) -> None:
    (tmp_path / "hpc").mkdir()
    (tmp_path / "hpc" / "broken.sbatch").write_text(
        "#!/bin/bash -l\nset -euo pipefail\nCPU=$(lscpu | awk '/Model/{print}')\nif [ 1; then\necho hi > manifest.txt\n",
        encoding="utf-8",
    )
    errors: list[str] = []
    check_hpc_sbatch_rules(tmp_path, errors)
    assert any("unguarded lscpu" in e for e in errors)
    assert any("failed bash -n" in e for e in errors)


def test_markdown_links_reject_repo_escape_and_allow_gitignored_logs(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_text(
        "[ext](../../other_repo/README.md)\n[log](../cluster_results/logs/job.out)\n",
        encoding="utf-8",
    )
    errors: list[str] = []
    check_markdown_links(tmp_path, errors)
    assert any("Out-of-repo link" in e for e in errors)
    assert not any("cluster_results/logs" in e for e in errors)


def test_cluster_results_accepts_metts_campaign_spec(tmp_path: Path) -> None:
    good = tmp_path / "cluster_results" / "anderson-metts-u8-b32"
    good.mkdir(parents=True)
    (good / "metts_summary.csv").write_text("U,beta\n8,32\n", encoding="utf-8")
    (good / "manifest-agg.txt").write_text("commit=abc\n", encoding="utf-8")

    prep_probe = tmp_path / "cluster_results" / "anderson-metts-u8-b128"
    prep_probe.mkdir(parents=True)
    (prep_probe / "probe_maxdim_U8_b128.csv").write_text("maxdim,D\n200,0.059\n", encoding="utf-8")
    (prep_probe / "manifest-prep.txt").write_text("commit=abc\n", encoding="utf-8")

    probex = tmp_path / "cluster_results" / "anderson-metts-u8-b128-probe-x"
    probex.mkdir(parents=True)
    (probex / "probe_x_maxdim_U8_b128_task1.csv").write_text("task_id,maxdim\n1,200\n", encoding="utf-8")
    (probex / "manifest-probe_x_maxdim-1_1.txt").write_text("commit=abc\n", encoding="utf-8")

    unaggregated = tmp_path / "cluster_results" / "anderson-metts-u8-b128-unagg"
    (unaggregated / "chains").mkdir(parents=True)
    (unaggregated / "probe_maxdim_U8_b128.csv").write_text("maxdim,D\n200,0.059\n", encoding="utf-8")
    (unaggregated / "chains" / "chain_1.csv").write_text("step,observable\n1,0.059\n", encoding="utf-8")
    (unaggregated / "manifest-metts.txt").write_text("commit=abc\n", encoding="utf-8")

    bad = tmp_path / "cluster_results" / "anderson-metts-incomplete"
    bad.mkdir(parents=True)

    errors: list[str] = []
    check_naming_and_artifacts(tmp_path, errors)
    assert sorted(errors) == [
        "cluster_results/anderson-metts-incomplete missing manifest*.txt",
        "cluster_results/anderson-metts-incomplete missing metts_summary.csv",
        "cluster_results/anderson-metts-u8-b128-unagg missing metts_summary.csv",
    ]


def test_package_entrypoint_reexports_and_scripts_naming(tmp_path: Path) -> None:
    (tmp_path / "Project.toml").write_text(
        'name = "DemoPkg"\nuuid = "11111111-1111-1111-1111-111111111111"\n[deps]\nITensors = "9136182c"\n',
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "DemoPkg.jl").write_text(
        'module DemoPkg\ninclude("sub.jl")\nusing .Sub\nexport Sub, f\nend\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "sub.jl").write_text(
        'module Sub\nusing ITensors\nexport f\n"""doc"""\nfunction f() end\nend\n',
        encoding="utf-8",
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run_demo.jl").write_text("using DemoPkg\n", encoding="utf-8")
    (tmp_path / "scripts" / "BadScript.jl").write_text("", encoding="utf-8")

    errors: list[str] = []
    check_naming_and_artifacts(tmp_path, errors)
    check_julia_source_rules(tmp_path, errors)
    assert not any("DemoPkg.jl" in e for e in errors)
    assert any("BadScript.jl" in e for e in errors)


def test_scripts_allow_only_the_jrun_launcher_without_suffix(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "jrun").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (tmp_path / "scripts" / "jrun2").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (tmp_path / "scripts" / "run_demo.py").write_text("", encoding="utf-8")
    errors: list[str] = []
    check_naming_and_artifacts(tmp_path, errors)
    assert errors == ["scripts/ filename violates snake_case.(jl|py): jrun2"]


def test_cluster_results_m7_dirs_need_runs_csv_and_manifest(tmp_path: Path) -> None:
    good = tmp_path / "cluster_results" / "m7-colab-dry"
    good.mkdir(parents=True)
    (good / "pilot_runs.csv").write_text("model,n\nheis16,1\n", encoding="utf-8")
    (good / "manifest-colab.txt").write_text("commit=abc\n", encoding="utf-8")

    nested = tmp_path / "cluster_results" / "m7-time-kng"
    (nested / "time" / "heis16_long_e3_trap").mkdir(parents=True)
    (nested / "time" / "heis16_long_e3_trap" / "time_runs.csv").write_text("model,n\n", encoding="utf-8")
    (nested / "manifest-m7.txt").write_text("commit=abc\n", encoding="utf-8")

    empty = tmp_path / "cluster_results" / "m7-empty"
    empty.mkdir(parents=True)
    (empty / "manifest-m7.txt").write_text("commit=abc\n", encoding="utf-8")

    bad_name = tmp_path / "cluster_results" / "M7_Upper"
    bad_name.mkdir(parents=True)
    (bad_name / "pilot_runs.csv").write_text("model,n\n", encoding="utf-8")
    (bad_name / "manifest.txt").write_text("commit=abc\n", encoding="utf-8")

    errors: list[str] = []
    check_naming_and_artifacts(tmp_path, errors)
    assert sorted(errors) == [
        "cluster_results/ dir violates naming spec: M7_Upper",
        "cluster_results/m7-empty missing *_runs.csv",
    ]


def test_cluster_results_metts_solver_diag_probe_needs_no_summary(tmp_path: Path) -> None:
    probe = tmp_path / "cluster_results" / "anderson-metts-u8-b128-solver-diag"
    probe.mkdir(parents=True)
    (probe / "solver_diag_U8_b128_task1_runs.csv").write_text("arm,krylovdim\nkd10_mi1_ns1,10\n", encoding="utf-8")
    (probe / "manifest-probe_solver_diag-1_1.txt").write_text("commit=abc\n", encoding="utf-8")

    zx = tmp_path / "cluster_results" / "anderson-metts-u8-b128-probe-zx-arms"
    zx.mkdir(parents=True)
    (zx / "probe_zx_arms_U8_b128_task1.csv").write_text("task_id,basis,arm\n1,z,z_prod\n", encoding="utf-8")
    (zx / "manifest-probe_zx_arms-1_1.txt").write_text("commit=abc\n", encoding="utf-8")

    other = tmp_path / "cluster_results" / "anderson-metts-u8-b128-other"
    other.mkdir(parents=True)
    (other / "diag_U8.csv").write_text("arm\n", encoding="utf-8")
    (other / "manifest.txt").write_text("commit=abc\n", encoding="utf-8")

    errors: list[str] = []
    check_naming_and_artifacts(tmp_path, errors)
    assert errors == ["cluster_results/anderson-metts-u8-b128-other missing metts_summary.csv"]


def test_metts_early_check_counts_partial_and_header_only_chains(tmp_path: Path) -> None:
    header = (
        "step,observable,energy_rel,peak_chi_state,peak_chi_stage,used_qn,evolve_s,collapse_s,"
        "qn_bisections,max_qn_shift_ratio,truncerr_sum,truncerr_max\n"
    )
    chains = tmp_path / "chains"
    chains.mkdir()
    rows = "".join(
        f"{st},0.059,0.03,150,150,{st % 2},100.0,0.0,0,{ratio},1e-8,1e-11\n"
        for st, ratio in ((11, "0.1"), (12, "0.0"), (13, "-Inf"))
    )
    # chain 1: 3 rows (one non-finite ratio) and a partial last line; chain 2: header only
    (chains / "chain_0001.csv").write_text(header + rows + "14,0.059,0.0", encoding="utf-8")
    (chains / "chain_0002.csv").write_text(header, encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "hpc" / "metts_early_check.sh"
    out = subprocess.run(["sh", str(script), str(tmp_path)], capture_output=True, text=True, check=True).stdout
    assert "chains=2  steps done min/max=0/13" in out
    assert "dense-X: 1 steps" in out
    assert "gate violations (> 0.60 or non-finite)=1" in out
    assert "ACTION: gate violation" in out


def test_cluster_results_telum_dirs_need_t4_csv_and_manifest(tmp_path: Path) -> None:
    good = tmp_path / "cluster_results" / "telum-t4-kng"
    good.mkdir(parents=True)
    (good / "t4_telum_mkl.csv").write_text("system,L\nheis32,32\n", encoding="utf-8")
    (good / "manifest-samenode-telumt4-1.txt").write_text("commit=abc\n", encoding="utf-8")

    empty = tmp_path / "cluster_results" / "telum-empty"
    empty.mkdir(parents=True)
    (empty / "manifest.txt").write_text("commit=abc\n", encoding="utf-8")

    errors: list[str] = []
    check_naming_and_artifacts(tmp_path, errors)
    assert errors == ["cluster_results/telum-empty missing t4_*.csv"]
