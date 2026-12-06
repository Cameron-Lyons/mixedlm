"""Keep the published package version identical in Python and Rust metadata.

Release preparation has left ``pyproject.toml`` and ``Cargo.toml`` on different
versions before (for example ``de198ca`` set the Python package to 1.0.0 while
the crate stayed at 0.1.1). The wheel and the extension module must report the
same release.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
CARGO_TOML = ROOT / "Cargo.toml"

_CARGO_VERSION = re.compile(r'^version\s*=\s*"([^"]+)"', re.MULTILINE)


def python_version(text: str) -> str:
    version = tomllib.loads(text).get("project", {}).get("version")
    if not isinstance(version, str) or not version:
        raise AssertionError('pyproject.toml must set project.version = "X.Y.Z"')
    return version


def cargo_version(text: str) -> str:
    match = _CARGO_VERSION.search(text)
    if match is None:
        raise AssertionError('Cargo.toml must set version = "X.Y.Z"')
    return match.group(1)


def assert_package_versions_match(pyproject_text: str, cargo_text: str) -> None:
    py_version = python_version(pyproject_text)
    crate_version = cargo_version(cargo_text)
    assert py_version == crate_version, (
        f'pyproject.toml version is "{py_version}" but Cargo.toml version is '
        f'"{crate_version}". Update both together for every release.'
    )


def test_package_versions_match() -> None:
    assert_package_versions_match(
        PYPROJECT.read_text(encoding="utf-8"),
        CARGO_TOML.read_text(encoding="utf-8"),
    )


def test_detects_historical_release_version_drift() -> None:
    """Regression for de198ca: Python 1.0.0 with crate still at 0.1.1."""
    try:
        assert_package_versions_match(
            '[project]\nversion = "1.0.0"\n',
            '[package]\nversion = "0.1.1"\n',
        )
    except AssertionError as error:
        message = str(error)
        assert "1.0.0" in message and "0.1.1" in message
        assert "Update both together" in message
    else:
        raise AssertionError("expected historical version drift to be rejected")
