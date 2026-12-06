"""Keep every Python floor pin on the same minor version.

Raising the runtime floor from 3.10 to 3.11 (commit 1a89411) required
coordinated edits to ``requires-python``, both ``abi3-pyNNN`` features, Ruff's
``target-version``, the type-checker's Python version, and the CI matrices.
Leaving any of those behind silently ships the wrong ABI or checks the wrong
language level.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
CARGO_TOML = ROOT / "Cargo.toml"
FUZZ_CARGO_TOML = ROOT / "fuzz" / "Cargo.toml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
SECURITY_WORKFLOW = ROOT / ".github" / "workflows" / "security.yml"

_REQUIRES_PYTHON = re.compile(r'^requires-python\s*=\s*">=\s*(\d+)\.(\d+)"', re.MULTILINE)
_ABI3 = re.compile(r"abi3-py(\d)(\d+)")
_RUFF_TARGET = re.compile(r'^target-version\s*=\s*"py(\d)(\d+)"', re.MULTILINE)
_CLASSIFIER = re.compile(r'"Programming Language :: Python :: (\d+)\.(\d+)"')
_TEST_MATRIX = re.compile(
    r"(?ms)^  test:\n.*?python-version:\s*\[([^\]]+)\]",
)
_SECURITY_MATRIX = re.compile(
    r"(?ms)^  python-security:.*?python-version:\s*\[([^\]]+)\]",
)
_MATRIX_VERSION = re.compile(r'"(\d+)\.(\d+)"')
_MINIMUM_JOB_PYTHON = re.compile(
    r"(?ms)^  test-minimum:.*?python-version:\s*\"(\d+)\.(\d+)\"",
)


def _pair(major: str, minor: str) -> tuple[int, int]:
    return int(major), int(minor)


def requires_python_floor(text: str) -> tuple[int, int]:
    match = _REQUIRES_PYTHON.search(text)
    if match is None:
        raise AssertionError('pyproject.toml must set requires-python = ">=X.Y"')
    return _pair(*match.groups())


def abi3_floors(texts: dict[str, str]) -> dict[str, tuple[int, int]]:
    found: dict[str, tuple[int, int]] = {}
    for label, text in texts.items():
        matches = _ABI3.findall(text)
        if len(matches) != 1:
            raise AssertionError(
                f"{label} must declare exactly one abi3-pyNNN feature; found {matches!r}"
            )
        major, minor = matches[0]
        found[label] = (int(major), int(minor))
    return found


def ruff_target(text: str) -> tuple[int, int]:
    match = _RUFF_TARGET.search(text)
    if match is None:
        raise AssertionError('pyproject.toml must set tool.ruff target-version = "pyXY"')
    return _pair(*match.groups())


def ty_python_version(text: str) -> tuple[int, int]:
    # ty's environment table is the only top-level python-version string we care about.
    data = tomllib.loads(text)
    version = data.get("tool", {}).get("ty", {}).get("environment", {}).get("python-version")
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+", version):
        raise AssertionError('pyproject.toml must set tool.ty.environment.python-version = "X.Y"')
    major, minor = version.split(".")
    return int(major), int(minor)


def python_classifiers(text: str) -> list[tuple[int, int]]:
    return [_pair(major, minor) for major, minor in _CLASSIFIER.findall(text)]


def matrix_versions(text: str, pattern: re.Pattern[str], label: str) -> list[tuple[int, int]]:
    match = pattern.search(text)
    if match is None:
        raise AssertionError(f"{label} matrix not found")
    blob = next(group for group in match.groups() if group is not None)
    versions = [_pair(major, minor) for major, minor in _MATRIX_VERSION.findall(blob)]
    if not versions:
        raise AssertionError(f"{label} matrix lists no Python versions")
    return versions


def minimum_job_python(text: str) -> tuple[int, int]:
    match = _MINIMUM_JOB_PYTHON.search(text)
    if match is None:
        raise AssertionError("ci.yml test-minimum job must pin python-version")
    return _pair(*match.groups())


def assert_python_floor_aligned(
    *,
    pyproject_text: str,
    cargo_texts: dict[str, str],
    ci_text: str,
    security_text: str,
) -> None:
    floor = requires_python_floor(pyproject_text)
    problems: list[str] = []

    for label, abi in abi3_floors(cargo_texts).items():
        if abi != floor:
            problems.append(
                f"{label} abi3-py{abi[0]}{abi[1]} != requires-python >={floor[0]}.{floor[1]}"
            )

    ruff = ruff_target(pyproject_text)
    if ruff != floor:
        problems.append(
            f"ruff target-version py{ruff[0]}{ruff[1]} != requires-python >={floor[0]}.{floor[1]}"
        )

    ty = ty_python_version(pyproject_text)
    if ty != floor:
        problems.append(
            f"ty python-version {ty[0]}.{ty[1]} != requires-python >={floor[0]}.{floor[1]}"
        )

    classifiers = python_classifiers(pyproject_text)
    if floor not in classifiers:
        problems.append(f"classifiers omit Programming Language :: Python :: {floor[0]}.{floor[1]}")
    below = [f"{major}.{minor}" for major, minor in classifiers if (major, minor) < floor]
    if below:
        problems.append(f"classifiers list versions below the floor: {', '.join(below)}")

    test_matrix = matrix_versions(ci_text, _TEST_MATRIX, "ci.yml test")
    if min(test_matrix) != floor:
        problems.append(
            f"ci.yml test matrix minimum {min(test_matrix)[0]}.{min(test_matrix)[1]} "
            f"!= requires-python >={floor[0]}.{floor[1]}"
        )

    security_matrix = matrix_versions(security_text, _SECURITY_MATRIX, "security.yml")
    if min(security_matrix) != floor:
        problems.append(
            f"security.yml matrix minimum {min(security_matrix)[0]}.{min(security_matrix)[1]} "
            f"!= requires-python >={floor[0]}.{floor[1]}"
        )

    minimum_job = minimum_job_python(ci_text)
    if minimum_job != floor:
        problems.append(
            f"test-minimum python-version {minimum_job[0]}.{minimum_job[1]} "
            f"!= requires-python >={floor[0]}.{floor[1]}"
        )

    if problems:
        raise AssertionError(
            "Python floor pins disagree; update them together when raising "
            "requires-python:\n- " + "\n- ".join(problems)
        )


def test_python_floor_pins_agree() -> None:
    assert_python_floor_aligned(
        pyproject_text=PYPROJECT.read_text(encoding="utf-8"),
        cargo_texts={
            "Cargo.toml": CARGO_TOML.read_text(encoding="utf-8"),
            "fuzz/Cargo.toml": FUZZ_CARGO_TOML.read_text(encoding="utf-8"),
        },
        ci_text=CI_WORKFLOW.read_text(encoding="utf-8"),
        security_text=SECURITY_WORKFLOW.read_text(encoding="utf-8"),
    )


def test_detects_stale_abi3_after_python_floor_bump() -> None:
    """Regression for the 3.10→3.11 bump: abi3 must move with requires-python."""
    # Force a drifted abi while keeping the declared floor at 3.11.
    cargo = CARGO_TOML.read_text(encoding="utf-8").replace("abi3-py311", "abi3-py310")
    try:
        assert_python_floor_aligned(
            pyproject_text=PYPROJECT.read_text(encoding="utf-8"),
            cargo_texts={
                "Cargo.toml": cargo,
                "fuzz/Cargo.toml": FUZZ_CARGO_TOML.read_text(encoding="utf-8"),
            },
            ci_text=CI_WORKFLOW.read_text(encoding="utf-8"),
            security_text=SECURITY_WORKFLOW.read_text(encoding="utf-8"),
        )
    except AssertionError as error:
        message = str(error)
        assert "abi3-py310" in message
        assert "requires-python >=3.11" in message
        assert "update them together" in message.lower()
    else:
        raise AssertionError("expected stale abi3-py310 to be rejected")
