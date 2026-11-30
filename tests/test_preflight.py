"""What a trajectory file will let the interface do, before it is opened."""

from __future__ import annotations

import pytest

from titan.trajectory.preflight import LARGE_FILE_BYTES, preflight


def test_netcdf_is_reported_as_seekable(tmp_path):
    path = tmp_path / "prod.nc"
    path.write_bytes(b"\x00" * 1024)

    report = preflight(path)

    assert report.format == "netcdf"
    assert report.seekable
    assert report.interactive
    assert any(d.code == "TRAJECTORY.SEEKABLE" for d in report.diagnostics)
    assert not report.blocking


def test_a_large_ascii_mdcrd_is_reported_with_the_numbers(tmp_path):
    """The real case: prod50ns.mdcrd is 3.3 GB and cannot drive a slider."""
    path = tmp_path / "prod50ns.mdcrd"
    with open(path, "wb") as handle:
        handle.truncate(LARGE_FILE_BYTES + 1)

    report = preflight(path)

    assert report.format == "mdcrd"
    assert not report.seekable
    assert not report.interactive

    finding = next(
        d for d in report.diagnostics if d.code == "TRAJECTORY.SEQUENTIAL_ACCESS_ONLY"
    )
    assert finding.severity == "warning"
    # Every element the report is required to carry.
    assert "mdcrd" in finding.detail
    assert "MB" in finding.detail
    assert "no index" in finding.detail
    assert "NetCDF" in finding.detail
    assert "cpptraj" in finding.detail and "not performed here" in finding.detail
    assert finding.hint and "cpptraj" in finding.hint


def test_the_preflight_does_not_convert_anything(tmp_path):
    """A read-only action must not start a multi-gigabyte write."""
    path = tmp_path / "prod.mdcrd"
    with open(path, "wb") as handle:
        handle.truncate(LARGE_FILE_BYTES + 1)

    preflight(path)

    assert list(tmp_path.iterdir()) == [path], "preflight created a file"


def test_a_small_mdcrd_is_still_usable(tmp_path):
    path = tmp_path / "short.mdcrd"
    path.write_bytes(b"x" * 4096)

    report = preflight(path)

    assert not report.seekable
    assert report.interactive, "reading a few MB whole is fine"
    finding = next(
        d for d in report.diagnostics if d.code == "TRAJECTORY.SEQUENTIAL_ACCESS_ONLY"
    )
    assert finding.severity == "info"
    assert not report.blocking


def test_a_missing_file_is_critical(tmp_path):
    report = preflight(tmp_path / "absent.nc")

    finding = next(d for d in report.diagnostics if d.code == "TRAJECTORY.FILE_MISSING")
    assert finding.severity == "critical"


def test_an_empty_file_is_critical(tmp_path):
    path = tmp_path / "empty.nc"
    path.touch()

    report = preflight(path)

    assert any(d.code == "TRAJECTORY.FILE_EMPTY" for d in report.diagnostics)
    assert report.blocking


def test_an_unknown_extension_says_so_rather_than_guessing(tmp_path):
    path = tmp_path / "run.xtc"
    path.write_bytes(b"x" * 100)

    report = preflight(path)

    assert report.format == "unknown"
    finding = next(
        d for d in report.diagnostics if d.code == "TRAJECTORY.FORMAT_UNKNOWN"
    )
    assert finding.severity == "warning"


@pytest.mark.parametrize("suffix", [".nc", ".netcdf", ".ncdf", ".rst7", ".ncrst"])
def test_every_indexed_format_is_seekable(tmp_path, suffix):
    path = tmp_path / f"file{suffix}"
    path.write_bytes(b"x" * 100)
    assert preflight(path).seekable


@pytest.mark.parametrize("suffix", [".mdcrd", ".crd", ".trj"])
def test_every_ascii_format_is_sequential(tmp_path, suffix):
    path = tmp_path / f"file{suffix}"
    path.write_bytes(b"x" * 100)
    assert not preflight(path).seekable


@pytest.mark.slow
def test_the_real_production_trajectory_is_reported_honestly():
    """Against the actual 3.3 GB file this limitation was written for."""
    from pathlib import Path

    projects = sorted(Path("/home/girias/Documents/Pfpk2").glob("*tetra"))
    path = (projects[0] if projects else Path("/not-here")) / "tetralocal" / "dinamica" / "prod50ns.mdcrd"
    if not path.is_file():
        pytest.skip("the production trajectory is not on this machine")

    report = preflight(path)

    assert report.size_mb > 3000
    assert not report.interactive
    finding = next(
        d for d in report.diagnostics if d.code == "TRAJECTORY.SEQUENTIAL_ACCESS_ONLY"
    )
    assert "3,311" in finding.detail
