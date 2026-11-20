#!/usr/bin/env python3
"""Static repository hygiene check enforcing AGENTS.md layout and naming rules.

Checks (no Julia/numerical computation):
1. No empty placeholder directories or .gitkeep stubs in tracked zones.
2. Zone filename conventions (docs/, reports/, ref/, cluster_results/).
3. Artifact separation: test/fig/data/ holds CSVs only (no .png/.pdf); ref/ holds
   no runtime image assets.
4. Every report in reports/ is registered in reports/README.md.
5. Every canonical note in docs/ and ref/ is indexed in 000_Index_MOC.md.
6. All relative Markdown links in active docs resolve to existing files/dirs.
"""

from __future__ import annotations

import re
import sys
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

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def check_empty_dirs(errors: list[str]) -> None:
    """Reject empty directories and .gitkeep placeholders in project zones."""
    for top in ("src", "test", "docs", "env", "hpc", "ref", "reports"):
        base = ROOT / top
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.name == ".gitkeep":
                errors.append(f"Placeholder .gitkeep forbidden: {path.relative_to(ROOT)}")
            elif path.is_dir() and not any(path.iterdir()):
                errors.append(f"Empty directory forbidden: {path.relative_to(ROOT)}")


def check_naming_and_artifacts(errors: list[str]) -> None:
    """Enforce zone naming patterns and artifact separation."""
    # docs/: snake_case + optional _L<L>.md
    docs_re = re.compile(r"^[a-z0-9_]+(?:_L\d+)?\.md$")
    for p in (ROOT / "docs").glob("*.md"):
        if not docs_re.match(p.name):
            errors.append(f"docs/ filename violates snake_case[_L<L>].md: {p.name}")

    # reports/: kebab-case.md (except README.md), registered in reports/README.md
    reports_readme = (ROOT / "reports" / "README.md").read_text(encoding="utf-8")
    reports_re = re.compile(r"^[a-z0-9]+(?:-[a-zA-Z0-9]+)*\.md$")
    for p in (ROOT / "reports").glob("*.md"):
        if p.name == "README.md":
            continue
        if not reports_re.match(p.name):
            errors.append(f"reports/ filename violates kebab-case.md: {p.name}")
        if p.name not in reports_readme:
            errors.append(f"reports/{p.name} missing from reports/README.md")

    # ref/: no runtime image assets
    for p in (ROOT / "ref").iterdir():
        if p.is_file() and p.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg"}:
            errors.append(f"Runtime image asset forbidden in ref/: {p.name}")

    # test/fig/data/: CSVs only (plots belong in test/fig/figures/)
    data_dir = ROOT / "test" / "fig" / "data"
    if data_dir.exists():
        for p in data_dir.iterdir():
            if p.is_file() and p.suffix.lower() in {".png", ".pdf"}:
                errors.append(f"Plot belongs in test/fig/figures/, not data/: {p.name}")

    # cluster_results/: kebab-case campaign dirs with compare_meta.csv + manifest*.txt
    cr_dir = ROOT / "cluster_results"
    if cr_dir.exists():
        for p in cr_dir.iterdir():
            if not p.is_dir() or p.name == "logs":
                continue
            if not re.match(r"^[a-z0-9-]+-L\d+-P\d+-[a-z0-9-]+$", p.name):
                errors.append(f"cluster_results/ dir violates naming spec: {p.name}")
            if not (p / "compare_meta.csv").is_file():
                errors.append(f"cluster_results/{p.name} missing compare_meta.csv")
            if not list(p.glob("manifest*.txt")):
                errors.append(f"cluster_results/{p.name} missing manifest*.txt")


def check_moc_coverage(errors: list[str]) -> None:
    """Ensure every note in docs/ and ref/ is indexed in 000_Index_MOC.md."""
    moc = (ROOT / "000_Index_MOC.md").read_text(encoding="utf-8")
    for folder in ("docs", "ref"):
        for p in sorted((ROOT / folder).glob("*.md")):
            if p.name == "README.md":
                continue
            rel = f"{folder}/{p.name}"
            if rel not in moc:
                errors.append(f"{rel} is not indexed in 000_Index_MOC.md")


def check_markdown_links(errors: list[str]) -> None:
    """Verify all relative links in active Markdown files resolve on disk."""
    md_files = list(ROOT.glob("*.md"))
    for folder in ("docs", "ref", "reports", "test", "hpc"):
        base = ROOT / folder
        if base.exists():
            md_files.extend(base.rglob("*.md"))

    for md in md_files:
        if any(part in SKIP_DIRS for part in md.parts):
            continue
        # Pre-reorg dated snapshots are frozen historical artifacts
        if md.parent.name == "reports" and md.name in {
            "audit-2026-11-02.md",
            "canonical-map.md",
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
            if not resolved.exists():
                errors.append(
                    f"Broken link in {md.relative_to(ROOT)}: ({target})"
                )


def main() -> int:
    errors: list[str] = []
    check_empty_dirs(errors)
    check_naming_and_artifacts(errors)
    check_moc_coverage(errors)
    check_markdown_links(errors)

    if errors:
        print(f"Repository hygiene check FAILED ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print("Repository hygiene check PASSED (0 issues).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
