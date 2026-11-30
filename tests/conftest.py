from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

# The backend defends its subprocesses from a polluted environment, but the test
# process is itself a Python interpreter and inherits the same PYTHONPATH. On a
# workstation with several MD toolkit builds that silently imports a foreign ParmEd,
# which then fails to load and makes topology verification skip itself. Drop any
# site-packages that does not belong to this interpreter before importing.
sys.path[:] = [
    entry
    for entry in sys.path
    if "site-packages" not in entry or entry.startswith(sys.prefix)
]
sys.path.insert(0, str(ROOT / "backend" / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from titan.environment import discover  # noqa: E402

from lifecycle_fixtures import artifact_bank  # noqa: E402,F401

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture(scope="session")
def installation():
    """The best usable MD toolkit installation, or skip."""
    usable = [i for i in discover() if i.usable]
    if not usable:
        pytest.skip("no usable MD toolkit installation found")
    return usable[0]
