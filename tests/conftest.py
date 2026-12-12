# Responsible: Denis Hoti
"""Shared test setup."""

import json
from importlib.metadata import PackageNotFoundError

import pytest


@pytest.fixture
def frozen_versions():
    """Skip a test that replays the frozen models of pvb/advanced/ unless it has their exact library versions.

    `final_evaluation.load_freeze` refuses to run with any others, because results can
    differ in the last digits. GitHub installs those versions (constraints-research.txt), so
    the tests always run there. Nothing else in the project depends on exact versions.
    """
    from pvb.advanced import final_evaluation

    needed = json.loads(final_evaluation.FREEZE.read_text(encoding="utf-8"))["software_versions"]
    try:
        installed = final_evaluation.runtime_versions()
    except PackageNotFoundError as exc:
        pytest.skip(f"needs the versions in constraints-research.txt; {exc.name} is not installed")
    different = [name for name in needed if installed.get(name) != needed[name]]
    if different:
        pytest.skip(f"needs the versions in constraints-research.txt; different here: {', '.join(different)}")
