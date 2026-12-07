"""Keep the ``dev`` extra identical to the ``dev`` dependency group.

``pyproject.toml`` says the dependency-group mirrors the optional-dependency
extra so ``uv sync`` and ``pip install .[dev]`` install the same tools. The two
lists were out of sync for a long stretch (the group held only a Polars pin
while the extra listed the full tool set), and both still have to be edited by
hand when a pin such as ``ty`` changes (#341).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"


def assert_dev_lists_match(text: str) -> None:
    data = tomllib.loads(text)
    try:
        extra = data["project"]["optional-dependencies"]["dev"]
        group = data["dependency-groups"]["dev"]
    except KeyError as error:
        raise AssertionError(
            "pyproject.toml must define both project.optional-dependencies.dev "
            "and dependency-groups.dev"
        ) from error
    if extra != group:
        raise AssertionError(
            "project.optional-dependencies.dev must match dependency-groups.dev "
            "exactly (same entries in the same order). Update both lists together "
            "when changing the development tools.\n"
            f"optional-dependencies.dev: {extra!r}\n"
            f"dependency-groups.dev: {group!r}"
        )


def test_dev_extra_mirrors_dependency_group() -> None:
    assert_dev_lists_match(PYPROJECT.read_text(encoding="utf-8"))


def test_detects_historical_dev_list_drift() -> None:
    """Regression for the early dependency-group that listed only Polars."""
    text = (
        "[project.optional-dependencies]\n"
        "dev = [\n"
        '    "pytest>=7.0",\n'
        '    "ruff>=0.1",\n'
        '    "mypy>=1.0",\n'
        '    "polars>=0.20",\n'
        "]\n"
        "\n"
        "[dependency-groups]\n"
        "dev = [\n"
        '    "polars>=1.37.1",\n'
        "]\n"
    )
    try:
        assert_dev_lists_match(text)
    except AssertionError as error:
        message = str(error)
        assert "polars>=1.37.1" in message
        assert "pytest>=7.0" in message
        assert "Update both lists together" in message
    else:
        raise AssertionError("expected historical one-sided Polars group to be rejected")


def test_detects_one_sided_tooling_pin_edit() -> None:
    """Regression for dual-maintained pins such as the ty pin in #341."""
    text = PYPROJECT.read_text(encoding="utf-8")
    data = tomllib.loads(text)
    ty_pins = [
        entry
        for entry in data["project"]["optional-dependencies"]["dev"]
        if entry.startswith("ty==")
    ]
    assert len(ty_pins) == 1, f"expected exactly one ty pin in the dev extra, got {ty_pins!r}"
    current_pin = ty_pins[0]
    marker = f'    "{current_pin}",\n'
    first = text.find(marker)
    second = text.find(marker, first + 1)
    assert first != -1 and second != -1, "expected ty pin in both dev lists"
    drifted = text[:first] + '    "ty==0.0.0",\n' + text[first + len(marker) :]
    try:
        assert_dev_lists_match(drifted)
    except AssertionError as error:
        message = str(error)
        assert "ty==0.0.0" in message
        assert current_pin in message
        assert "Update both lists together" in message
    else:
        raise AssertionError("expected one-sided ty pin drift to be rejected")
