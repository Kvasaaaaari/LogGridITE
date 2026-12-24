"""Tests of ref/refv4_curves.py on synthetic archive and rerun directories."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("refv4_curves", ROOT / "ref" / "refv4_curves.py")
assert SPEC is not None and SPEC.loader is not None
rc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rc)

TRAP = "compare_trapezoid_sh_n4.csv"
HEUN = "compare_heun_n2.csv"


def curve(path: Path, rows: list[tuple[float, float, int, float, float]]) -> None:
    body = "".join(f"{t:.10e},{w:.6e},{c},{e:.12f},{err:.6e}\n" for t, w, c, e, err in rows)
    path.write_text("tau,time,chi,E,err\n" + body, encoding="utf-8")


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    curve(old / TRAP, [(2.0, 1.0, 20, -43.5, 1.0e-3), (4.0, 2.0, 30, -43.9, 5.0e-4), (8.0, 3.0, 40, -44.0, 2.0e-4)])
    curve(new / TRAP, [(2.0, 9.0, 20, -43.5, 1.1e-3), (4.0, 9.5, 30, -43.9, 5.5e-4)])
    curve(old / HEUN, [(0.5, 1.0, 5, -38.0, 1.0e-3), (0.75, 2.0, 9, -30.0, 0.7), (1.0, 3.0, 9, -20.0, 0.99999)])
    curve(new / HEUN, [(0.5, 1.0, 5, -38.0, 1.1e-3), (0.75, 2.0, 12, -30.1, 0.7)])
    (old / "compare_meta.csv").write_text("N,tau_max\n100,1024\n", encoding="utf-8")
    (new / "compare_meta.csv").write_text("N,tau_max\n100,4\n", encoding="utf-8")
    (old / "manifest.txt").write_text("host=a\njob=111 partition=cluster\n", encoding="utf-8")
    (new / "manifest.txt").write_text("host=b\njob=222 partition=cluster\nref=n_ref:16 cutoff_ref:1e-12\n", encoding="utf-8")
    (new / "manifest-ref.txt").write_text("ref_cache=/x/new.jls, job 221, cutoff_ref 1e-14\n", encoding="utf-8")
    return old, new, tmp_path / "out"


def test_replaces_only_early_err(dirs: tuple[Path, Path, Path]) -> None:
    old, new, out = dirs
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    assert rc.build(old, new, out) == 0
    src = (old / TRAP).read_text().splitlines()
    dst = (out / TRAP).read_text().splitlines()
    assert dst[0] == src[0] and dst[3] == src[3]
    assert [line.rsplit(",", 1)[0] for line in dst] == [line.rsplit(",", 1)[0] for line in src]
    assert dst[1].endswith(",1.100000e-03") and dst[2].endswith(",5.500000e-04")
    assert (out / "compare_meta.csv").read_bytes() == before["compare_meta.csv"]
    manifest = (out / "manifest.txt").read_text()
    assert "job 222" in manifest and "job 111" in manifest
    assert "ref_cache=/x/new.jls, job 221, cutoff_ref 1e-14" in manifest and "1e-12" not in manifest
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before


def test_heun_rows_after_blowup_are_listed_not_failed(dirs: tuple[Path, Path, Path]) -> None:
    old, new, out = dirs
    assert rc.build(old, new, out) == 0
    rows = rc.read_curve(out / HEUN)
    assert [r["err"] for r in rows] == ["1.100000e-03", "7.000000e-01", "9.999900e-01"]
    manifest = (out / "manifest.txt").read_text()
    assert "chi 9 -> 12" in manifest and "archived err kept" in manifest


@pytest.mark.parametrize(
    "bad",
    [
        (4.0, 9.5, 30, -43.90000002, 5.5e-4),  # E off by 2e-8
        (4.0, 9.5, 31, -43.9, 5.5e-4),  # chi differs
        (4.0, 9.5, 30, -43.9, 7.0e-4),  # err moves by 2e-4
        (4.0, 9.5, 30, -43.9, float("nan")),  # no reference at this tau
        (3.9, 9.5, 30, -43.9, 5.5e-4),  # other tau grid
    ],
)
def test_mismatch_writes_nothing(dirs: tuple[Path, Path, Path], bad: tuple[float, float, int, float, float]) -> None:
    old, new, out = dirs
    curve(new / TRAP, [(2.0, 9.0, 20, -43.5, 1.1e-3), bad])
    assert rc.build(old, new, out) == 1
    assert not out.exists()


@pytest.mark.parametrize(
    "rows",
    [
        [(0.5, 1.0, 5, -38.0, 0.3), (0.75, 2.0, 9, -30.0, 0.7)],  # bogus err before the archived blow-up
        [(0.5, 1.0, 5, -38.0, 1.1e-3), (0.75, 2.0, 9, -30.0, float("nan"))],  # no usable err after it
        [(0.25, 0.5, 4, -34.0, 1.0e-3), (0.5, 1.0, 5, -38.0, 1.1e-3), (0.75, 2.0, 9, -30.0, 0.7)],  # extra early row
        [(0.5, 1.0, 5, -38.0, 1.1e-3), (0.75, 2.0, 9, -30.0, 0.7), (4.5, 3.0, 9, -1.0, 1.0)],  # row beyond tau = 4
    ],
)
def test_heun_blowup_does_not_hide_bad_rows(
    dirs: tuple[Path, Path, Path], rows: list[tuple[float, float, int, float, float]]
) -> None:
    old, new, out = dirs
    curve(new / HEUN, rows)
    assert rc.build(old, new, out) == 1
    assert not out.exists()


def test_range_follows_the_rerun(dirs: tuple[Path, Path, Path]) -> None:
    old, new, out = dirs
    meta = new / "compare_meta.csv"
    meta.write_text("N,tau_max\n100,8\n", encoding="utf-8")
    assert rc.build(old, new, out) == 1  # the rerun has no row at tau = 8
    curve(new / TRAP, [(2.0, 9.0, 20, -43.5, 1.1e-3), (4.0, 9.5, 30, -43.9, 5.5e-4), (8.0, 9.9, 40, -44.0, 2.5e-4)])
    assert rc.build(old, new, out) == 0
    assert (out / TRAP).read_text().splitlines()[3].endswith(",2.500000e-04")
    assert "err tau<=8: " in (out / "manifest.txt").read_text()
    meta.write_text("N,tau_max\n100,2048\n", encoding="utf-8")
    assert rc.build(old, new, out.with_name("out2")) == 1  # longer than the archive


def test_missing_curve_and_existing_output_fail(dirs: tuple[Path, Path, Path]) -> None:
    old, new, out = dirs
    (new / TRAP).unlink()
    assert rc.build(old, new, out) == 1
    assert not out.exists()
    out.mkdir()
    assert rc.build(old, new, out) == 1
    assert not list(out.iterdir())


def test_expected_panel_ends(dirs: tuple[Path, Path, Path]) -> None:
    old, new, out = dirs
    name = "compare_spectral_p6-hw-auto_p6.csv"
    now = [6.4e-6, 3.6e-5, 6.5e-5, 9.7e-5, 3.65e-4, 4.29e-4, 4.26e-4, 6.93e-4]
    curve(old / name, [(t, 1.0, 5, -40.0, e) for t, e in zip(rc.PANEL_ENDS, now, strict=True)])
    good = [(t, 1.0, 5, -40.0, e) for t, e in zip(rc.PANEL_ENDS, rc.EXPECTED[name], strict=True)]
    curve(new / name, [*good[:-1], (*good[-1][:4], good[-1][4] + 3e-5)])
    assert rc.build(old, new, out) == 1
    curve(new / name, good)
    assert rc.build(old, new, out) == 0
