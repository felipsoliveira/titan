"""Environment discovery and, above all, environment isolation."""

from __future__ import annotations

from pathlib import Path

from titan.environment import build_tool_env, describe_inherited_pollution, probe
from titan.environment.process_env import POISONED_VARS

POLLUTED = {
    "HOME": "/home/user",
    "USER": "user",
    "AMBERHOME": "/home/user/miniforge3",
    "PYTHONPATH": "/home/user/toolkit-25/lib/python3.12/site-packages",
    "LD_LIBRARY_PATH": "/home/user/miniforge3/lib.AVX2_256:/home/user/toolkit-25/lib",
    "PERL5LIB": "/home/user/miniforge3/lib/perl",
    "CONDA_PREFIX": "/home/user/miniforge3",
    "PATH": "/home/user/miniforge3/bin:/usr/bin",
}


def test_poisoned_variables_are_not_inherited():
    env = build_tool_env(Path("/opt/toolkit-24"), parent=POLLUTED)
    assert env["AMBERHOME"] == "/opt/toolkit-24"
    assert env["PATH"].startswith("/opt/toolkit-24/bin")
    assert "toolkit-25" not in env.get("LD_LIBRARY_PATH", "")
    for name in POISONED_VARS:
        if name in ("AMBERHOME", "LD_LIBRARY_PATH"):
            continue  # deliberately set from the chosen installation
        assert name not in env, f"{name} leaked into the tool environment"


def test_benign_variables_are_inherited():
    env = build_tool_env(Path("/opt/toolkit-24"), parent=POLLUTED)
    assert env["HOME"] == "/home/user"
    assert env["USER"] == "user"


def test_pollution_is_reported_for_the_user():
    reported = describe_inherited_pollution(parent=POLLUTED)
    assert "PYTHONPATH" in reported
    assert "CONDA_PREFIX" in reported
    assert "PATH" not in reported


def test_probe_rejects_a_directory_without_tleap(tmp_path):
    (tmp_path / "bin").mkdir()
    assert probe(tmp_path) is None


def test_probe_rejects_a_missing_directory(tmp_path):
    assert probe(tmp_path / "nope") is None


def test_discovered_installation_exposes_its_catalog(installation):
    caps = installation.capabilities
    assert caps.force_fields, "an installation with tleap must expose leaprc files"
    assert caps.by_category("protein")
    assert caps.by_category("water")
    assert caps.has_leaprc("leaprc.protein.ff19SB")
    assert caps.has_solvent_box("OPCBOX")
    assert installation.usable


def test_version_detection_records_its_source(installation):
    assert installation.version_source != "unknown"
