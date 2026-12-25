#!/usr/bin/env python3
"""Static repository hygiene & architecture linter for LogGridITE.

Mechanically enforces layout, naming, library-first, Julia dependency/docstring,
HPC SLURM script, artifact-separation, and Markdown link invariants.

Checks (no Julia/numerical computation):
1. No empty placeholder directories or .gitkeep stubs in tracked zones.
2. Zone filename conventions (root uppercase .md, src/, test/mps_bench/, docs/,
   reports/, hpc/, cluster_results/).
3. Artifact separation (test/fig/data/ holds CSVs only; ref/ holds no images).
4. Julia source rules:
   - Project.toml has no [sources] or hard-coded local paths.
   - src/*.jl only imports packages declared in Project.toml [deps] or stdlib.
   - src/*.jl does not reimplement hand-rolled linear solvers (gmres_solve,
     linsolve_mps, custom ProjMPO).
   - Every exported symbol in src/*.jl has a docstring.
5. HPC SLURM script invariants (hpc/*.sbatch):
   - No --partition=cip / -p cip (teaching partition).
   - No unexpanded $SCRATCH / $WORK inside #SBATCH --output / -o.
   - Uses #!/bin/bash -l or sources env/init_modules.sh.
   - Writes a manifest*.txt provenance file.
6. Report registry (reports/README.md) and optional MOC coverage (000_Index_MOC.md).
7. All relative Markdown links in active docs resolve on disk.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    ".obsidian",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
}

PROJECT_NAME = "LogGridITE"
# the bracket keeps this pattern from matching its own source line
PROJECT_NAME_RE = re.compile(r"log[g]ridite", re.IGNORECASE)

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")

JULIA_STDLIBS = {
    "Base",
    "Core",
    "Dates",
    "DelimitedFiles",
    "Distributed",
    "LinearAlgebra",
    "Logging",
    "Printf",
    "Random",
    "Serialization",
    "SparseArrays",
    "Statistics",
    "Test",
}

FORBIDDEN_SRC_NAME_PARTS = ("custom", "test", "old", "tmp", "backup", "experimental")
SCRIPTS_LAUNCHERS = {"jrun"}

FORBIDDEN_SRC_SOLVER_PATTERNS = (
    (re.compile(r"^\s*function\s+gmres_solve\b", re.MULTILINE), "hand-rolled gmres_solve in src/"),
    (re.compile(r"^\s*function\s+linsolve_mps\b", re.MULTILINE), "hand-rolled linsolve_mps in src/"),
    (re.compile(r"^\s*(?:mutable\s+)?struct\s+ProjMPO\b", re.MULTILINE), "hand-rolled ProjMPO in src/"),
)


def _julia_package_name(root: Path) -> str | None:
    """Return the Julia package `name` from `Project.toml`, if declared."""
    project_toml = root / "Project.toml"
    if not project_toml.is_file():
        return None
    try:
        data = tomllib.loads(project_toml.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError:
        return None
    name = data.get("name")
    return name if isinstance(name, str) and name else None


def check_empty_dirs(root: Path, errors: list[str]) -> None:
    """Reject empty directories and .gitkeep placeholders in project zones."""
    for top in ("src", "scripts", "test", "docs", "env", "hpc", "ref", "reports"):
        base = root / top
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.name == ".gitkeep":
                errors.append(f"Placeholder .gitkeep forbidden: {path.relative_to(root)}")
            elif path.is_dir() and not any(path.iterdir()):
                errors.append(f"Empty directory forbidden: {path.relative_to(root)}")


def check_naming_and_artifacts(root: Path, errors: list[str]) -> None:
    """Enforce zone naming patterns and artifact separation."""
    # Root *.md: UPPERCASE_NAME.md (plus legacy 000_Index_MOC.md if present)
    root_md_re = re.compile(r"^[A-Z0-9_]+\.md$")
    for p in root.glob("*.md"):
        if p.name == "000_Index_MOC.md":
            continue
        if not root_md_re.match(p.name):
            errors.append(f"Root Markdown filename must be UPPERCASE.md: {p.name}")

    # src/*.jl: snake_case.jl (plus package entrypoint <name>.jl), no experimental/duplicate names
    src_dir = root / "src"
    pkg_name = _julia_package_name(root)
    if src_dir.exists():
        src_re = re.compile(r"^[a-z0-9_]+\.jl$")
        for p in src_dir.glob("*.jl"):
            if pkg_name and p.name == f"{pkg_name}.jl":
                continue
            if not src_re.match(p.name):
                errors.append(f"src/ filename violates snake_case.jl: {p.name}")
            stem_parts = set(p.stem.split("_"))
            bad = stem_parts.intersection(FORBIDDEN_SRC_NAME_PARTS)
            if bad:
                errors.append(
                    f"src/{p.name} uses forbidden non-production token(s) {sorted(bad)} (put in ref/ or test/)"
                )

    # scripts/: snake_case.(jl|py) executable drivers, plus the jrun launcher
    # (semaphore-gated julia, enforced by .claude/hooks/jrun_guard.py)
    scripts_dir = root / "scripts"
    if scripts_dir.exists():
        scripts_re = re.compile(r"^[a-z0-9_]+\.(?:jl|py)$")
        for p in scripts_dir.iterdir():
            if p.is_file() and p.name not in SCRIPTS_LAUNCHERS and not scripts_re.match(p.name):
                errors.append(f"scripts/ filename violates snake_case.(jl|py): {p.name}")

    # test/mps_bench/*.jl: <method>_<model>.jl or <model>_common.jl
    mps_bench_dir = root / "test" / "mps_bench"
    if mps_bench_dir.exists():
        bench_re = re.compile(r"^[a-z0-9_]+_(heisenberg|anderson|tfim|common)\.jl$")
        for p in mps_bench_dir.glob("*.jl"):
            if not bench_re.match(p.name):
                errors.append(
                    f"test/mps_bench/ filename violates <method>_<model>.jl: {p.name}"
                )

    # docs/: snake_case + optional _L<L>.md
    docs_dir = root / "docs"
    if docs_dir.exists():
        docs_re = re.compile(r"^[a-z0-9_]+(?:_L\d+)?\.md$")
        for p in docs_dir.glob("*.md"):
            if not docs_re.match(p.name):
                errors.append(f"docs/ filename violates snake_case[_L<L>].md: {p.name}")

    # reports/: kebab-case.md (except README.md), registered in reports/README.md
    reports_dir = root / "reports"
    if reports_dir.exists():
        readme_path = reports_dir / "README.md"
        reports_readme = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else None
        reports_re = re.compile(r"^[a-z0-9]+(?:-[a-zA-Z0-9]+)*\.md$")
        for p in reports_dir.glob("*.md"):
            if p.name == "README.md":
                continue
            if not reports_re.match(p.name):
                errors.append(f"reports/ filename violates kebab-case.md: {p.name}")
            if reports_readme is not None and p.name not in reports_readme:
                errors.append(f"reports/{p.name} missing from reports/README.md")

    # hpc/: snake_case.sbatch
    hpc_dir = root / "hpc"
    if hpc_dir.exists():
        sbatch_re = re.compile(r"^[a-z0-9_]+\.sbatch$")
        for p in hpc_dir.glob("*.sbatch"):
            if not sbatch_re.match(p.name):
                errors.append(f"hpc/ filename violates snake_case.sbatch: {p.name}")

    # ref/: no runtime image assets
    ref_dir = root / "ref"
    if ref_dir.exists():
        for p in ref_dir.iterdir():
            if p.is_file() and p.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg"}:
                errors.append(f"Runtime image asset forbidden in ref/: {p.name}")

    # test/fig/data/: CSVs only (plots belong in test/fig/figures/)
    data_dir = root / "test" / "fig" / "data"
    if data_dir.exists():
        for p in data_dir.iterdir():
            if p.is_file() and p.suffix.lower() in {".png", ".pdf"}:
                errors.append(f"Plot belongs in test/fig/figures/, not data/: {p.name}")

    # cluster_results/: kebab-case campaign dirs with compare_meta.csv (Fig 1/2),
    # metts_summary.csv (full METTS campaigns), or prep probe CSVs without chains/
    # (pre-production METTS probes), *_runs.csv (m7-*), t4_*.csv (telum-*) or
    # dm_layout_panels.csv (dm-layout-*),
    # plus manifest*.txt
    cr_dir = root / "cluster_results"
    if cr_dir.exists():
        for p in cr_dir.iterdir():
            if not p.is_dir() or p.name == "logs":
                continue
            is_lp_dir = bool(re.match(r"^[a-z0-9-]+-L\d+-P\d+-[a-z0-9-]+$", p.name))
            is_metts_dir = bool(re.match(r"^[a-z0-9-]+-metts-[a-z0-9-]+$", p.name))
            # m7-*: cost-audit runs of ref/m7_crossover.jl (pilot/scan/time *_runs.csv)
            is_m7_dir = bool(re.match(r"^m7-[a-z0-9-]+$", p.name))
            # telum-*: TELUM-1 runs (e.g. telum-t4-kng from the telumt4 sbatch stage, t4_*.csv)
            is_telum_dir = bool(re.match(r"^telum-[a-z0-9-]+$", p.name))
            # dm-layout-*: dmlayout sbatch stage (ref/dm_layout_probe.jl)
            is_dm_dir = bool(re.match(r"^dm-layout-[a-z0-9-]+$", p.name))
            if not (is_lp_dir or is_metts_dir or is_m7_dir or is_telum_dir or is_dm_dir):
                errors.append(f"cluster_results/ dir violates naming spec: {p.name}")
            if is_lp_dir and not (p / "compare_meta.csv").is_file():
                errors.append(f"cluster_results/{p.name} missing compare_meta.csv")
            if is_metts_dir:
                has_summary = (p / "metts_summary.csv").is_file()
                chains_dir = p / "chains"
                has_chains = chains_dir.is_dir() and any(chains_dir.glob("*.csv"))
                has_probe = bool(
                    list(p.glob("probe_maxdim_*.csv"))
                    or list(p.glob("probe_x_maxdim_*.csv"))
                    or list(p.glob("probe_hot_qn_*.csv"))
                    or list(p.glob("compare_geometry_stepper_*.csv"))
                    or list(p.glob("solver_diag_*.csv"))  # ref/probe_solver_diag.jl
                    or list(p.glob("probe_zx_arms_*.csv"))  # ref/probe_zx_arms.jl
                )
                if not has_summary and (has_chains or not has_probe):
                    errors.append(f"cluster_results/{p.name} missing metts_summary.csv")
            if is_m7_dir and not list(p.rglob("*_runs.csv")):
                errors.append(f"cluster_results/{p.name} missing *_runs.csv")
            if is_telum_dir and not list(p.glob("t4_*.csv")):
                errors.append(f"cluster_results/{p.name} missing t4_*.csv")
            if is_dm_dir and not list(p.rglob("dm_layout_panels.csv")):
                errors.append(f"cluster_results/{p.name} missing dm_layout_panels.csv")
            if not list(p.glob("manifest*.txt")):
                errors.append(f"cluster_results/{p.name} missing manifest*.txt")


def _parse_julia_exports(text: str) -> list[str]:
    """Extract exported symbol names from a Julia source file."""
    exports: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].split("#", 1)[0].strip()
        if stripped.startswith("export "):
            buf = stripped[len("export "):]
            while buf.rstrip().endswith(",") and i + 1 < len(lines):
                i += 1
                buf += " " + lines[i].split("#", 1)[0].strip()
            for tok in buf.split(","):
                name = tok.strip()
                if name:
                    exports.append(name)
        i += 1
    return exports


def _parse_julia_imports(text: str) -> list[str]:
    """Extract top-level package names from `using`/`import` lines outside docstrings."""
    stripped_text = re.sub(r'""".*?"""', "", text, flags=re.DOTALL)
    pkgs: list[str] = []
    stmt_re = re.compile(r"^\s*(?:using|import)\s+(.+)$")
    ident_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    for line in stripped_text.splitlines():
        code = line.split("#", 1)[0].strip()
        m = stmt_re.match(code)
        if not m:
            continue
        body = m.group(1)
        if ":" in body:
            head = body.split(":", 1)[0].strip()
            if head and not head.startswith("."):
                pkg = head.split(".", 1)[0]
                if ident_re.match(pkg):
                    pkgs.append(pkg)
        else:
            for item in body.split(","):
                tok = item.strip()
                if not tok or tok.startswith("."):
                    continue
                tok = tok.split(" as ", 1)[0].strip()
                pkg = tok.split(".", 1)[0]
                if ident_re.match(pkg):
                    pkgs.append(pkg)
    return pkgs


def check_julia_source_rules(root: Path, errors: list[str]) -> None:
    """Enforce Project.toml purity, declared-dep-only imports, no custom solvers, and export docstrings."""
    project_toml = root / "Project.toml"
    declared_deps: set[str] = set()
    if project_toml.is_file():
        raw_toml = project_toml.read_text(encoding="utf-8")
        if re.search(r"^\s*\[sources\]", raw_toml, re.MULTILINE):
            errors.append("Project.toml must not contain [sources] overrides")
        if re.search(r"(/Users/|/home/|C:\\)", raw_toml):
            errors.append("Project.toml must not contain hard-coded local paths")
        try:
            data = tomllib.loads(raw_toml)
            declared_deps = set(data.get("deps", {}).keys())
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"Project.toml parse error: {exc}")

    src_dir = root / "src"
    if not src_dir.exists():
        return

    pkg_name = _julia_package_name(root)
    allowed_pkgs = declared_deps | JULIA_STDLIBS
    if pkg_name:
        allowed_pkgs |= {pkg_name}
    for jl in sorted(src_dir.rglob("*.jl")):
        if any(part in SKIP_DIRS for part in jl.parts):
            continue
        rel = jl.relative_to(root)
        text = jl.read_text(encoding="utf-8")
        is_pkg_entry = bool(pkg_name and jl.parent == src_dir and jl.name == f"{pkg_name}.jl")

        # Undeclared / transitive dependency imports
        if declared_deps:
            for pkg in _parse_julia_imports(text):
                if pkg not in allowed_pkgs:
                    errors.append(
                        f"{rel} imports undeclared package '{pkg}' (add to Project.toml or avoid transitive dep)"
                    )

        # No hand-rolled linear solvers in production src/
        for pattern, desc in FORBIDDEN_SRC_SOLVER_PATTERNS:
            if pattern.search(text):
                errors.append(f"{rel} violates library-first rule: {desc}")

        # Exported symbols in submodule files must have a docstring immediately preceding
        # their definition (the top-level package entrypoint only re-exports submodule symbols)
        if not is_pkg_entry:
            for sym in _parse_julia_exports(text):
                doc_def_re = re.compile(
                    rf'"""\s*\n\s*(?:function\s+{re.escape(sym)}\b|(?:mutable\s+)?struct\s+{re.escape(sym)}\b|{re.escape(sym)}\s*\()'
                )
                if not doc_def_re.search(text):
                    errors.append(f"{rel} exported symbol '{sym}' is missing a docstring")


def check_hpc_sbatch_rules(root: Path, errors: list[str]) -> None:
    """Enforce cluster SLURM invariants on all hpc/*.sbatch scripts."""
    hpc_dir = root / "hpc"
    if not hpc_dir.exists():
        return

    for sb in sorted(hpc_dir.glob("*.sbatch")):
        rel = sb.relative_to(root)
        text = sb.read_text(encoding="utf-8")
        lines = text.splitlines()

        # Forbidden teaching partition
        if re.search(r"^#SBATCH\s+.*(?:--partition[=\s]+cip\b|-p\s+cip\b)", text, re.MULTILINE):
            errors.append(f"{rel} uses forbidden teaching partition 'cip'")

        # Unexpanded env vars inside #SBATCH --output / -o
        if re.search(r"^#SBATCH\s+.*(?:--output|-o)[=\s]+\S*\$(?:SCRATCH|WORK|HOME)", text, re.MULTILINE):
            errors.append(f"{rel} uses unexpanded env var in #SBATCH --output directive")

        # Module initialization: login shell or env/init_modules.sh
        has_login_shebang = bool(lines) and lines[0].startswith("#!/bin/bash") and " -l" in lines[0]
        has_init_modules = "init_modules.sh" in text
        if not (has_login_shebang or has_init_modules):
            errors.append(f"{rel} must use '#!/bin/bash -l' or source env/init_modules.sh")

        # Provenance manifest output
        if not re.search(r"manifest[\w\-\$\{\}]*\.txt", text):
            errors.append(f"{rel} must write a manifest*.txt provenance file")

        # Unguarded lscpu under strict pipefail aborts if lscpu is unavailable
        if "pipefail" in text:
            for lineno, line in enumerate(lines, 1):
                stripped = line.split("#", 1)[0]
                if "lscpu" in stripped and "||" not in stripped:
                    errors.append(
                        f"{rel}:{lineno} runs unguarded lscpu under pipefail (add '|| echo unknown')"
                    )

        # Bash syntax check
        proc = subprocess.run(
            ["bash", "-n", str(sb)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            errors.append(f"{rel} failed bash -n: {proc.stderr.strip()}")


def check_moc_coverage(root: Path, errors: list[str]) -> None:
    """If 000_Index_MOC.md exists, ensure every note in docs/ and ref/ is indexed."""
    moc_path = root / "000_Index_MOC.md"
    if not moc_path.is_file():
        return
    moc = moc_path.read_text(encoding="utf-8")
    for folder in ("docs", "ref"):
        folder_path = root / folder
        if not folder_path.exists():
            continue
        for p in sorted(folder_path.glob("*.md")):
            if p.name == "README.md":
                continue
            rel = f"{folder}/{p.name}"
            if rel not in moc:
                errors.append(f"{rel} is not indexed in 000_Index_MOC.md")


def check_markdown_links(root: Path, errors: list[str]) -> None:
    """Verify all relative links in active Markdown files resolve on disk."""
    md_files = list(root.glob("*.md"))
    for folder in ("docs", "ref", "reports", "test", "hpc"):
        base = root / folder
        if base.exists():
            md_files.extend(base.rglob("*.md"))

    for md in md_files:
        if any(part in SKIP_DIRS for part in md.parts):
            continue
        # Pre-reorg dated snapshots are frozen historical artifacts
        if md.parent.name == "reports" and md.name in {
            "audit-2026-11-02.md",
        }:
            continue
        text = md.read_text(encoding="utf-8")
        # Strip fenced code blocks so example syntax isn't treated as links
        text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for match in MD_LINK_RE.finditer(text):
            target = match.group(1).strip()
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (md.parent / rel_path).resolve()
            root_resolved = root.resolve()
            if not resolved.is_relative_to(root_resolved):
                errors.append(
                    f"Out-of-repo link in {md.relative_to(root)}: ({target})"
                )
                continue
            rel_to_root = resolved.relative_to(root_resolved)
            # Skip gitignored runtime log outputs so clean CI clones pass
            if rel_to_root.parts[:2] == ("cluster_results", "logs"):
                continue
            if not resolved.exists():
                errors.append(
                    f"Broken link in {md.relative_to(root)}: ({target})"
                )


def check_project_name_case(root: Path, errors: list[str]) -> None:
    """The project name is spelled `LogGridITE` exactly (Lustre paths are case-sensitive)."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if listing.returncode == 0:
        paths = [root / name for name in listing.stdout.split("\0") if name]
    else:
        paths = list(root.rglob("*"))

    for p in paths:
        parts = p.relative_to(root).parts
        if parts[0] == "cluster_results" or SKIP_DIRS.intersection(parts) or not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for match in PROJECT_NAME_RE.finditer(text):
            if match.group(0) != PROJECT_NAME:
                line = text.count("\n", 0, match.start()) + 1
                errors.append(
                    f"{p.relative_to(root)}:{line} spells {PROJECT_NAME} as {match.group(0)}"
                )


def run_all_checks(root: Path = ROOT) -> list[str]:
    """Run all static repository checks against `root` and return error messages."""
    errors: list[str] = []
    check_empty_dirs(root, errors)
    check_naming_and_artifacts(root, errors)
    check_julia_source_rules(root, errors)
    check_hpc_sbatch_rules(root, errors)
    check_moc_coverage(root, errors)
    check_markdown_links(root, errors)
    check_project_name_case(root, errors)
    return errors


def main() -> int:
    errors = run_all_checks(ROOT)
    if errors:
        print(f"Repository hygiene check FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Repository hygiene check PASSED (0 issues).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
