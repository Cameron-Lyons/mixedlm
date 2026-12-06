"""Keep the CI MSRV job on the same Rust version as Cargo.toml.

Dependabot once bumped ``dtolnay/rust-toolchain@1.93`` to ``@1.100`` in the
MSRV job while ``Cargo.toml`` still declared ``rust-version = "1.93"``
(commit 32b893e). The pin was restored and Dependabot was told to ignore that
action (92415f3), but nothing stopped the two values from drifting again.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARGO_TOML = ROOT / "Cargo.toml"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

_RUST_VERSION = re.compile(r'^rust-version\s*=\s*"([^"]+)"', re.MULTILINE)
_MSRV_JOB = re.compile(
    r"(?ms)^  msrv:\n(.*?)(?=^  [a-zA-Z0-9_-]+:|\Z)",
)
_TOOLCHAIN_PIN = re.compile(r"dtolnay/rust-toolchain@([0-9]+(?:\.[0-9]+)*)")


def cargo_msrv(text: str) -> str:
    match = _RUST_VERSION.search(text)
    if match is None:
        raise AssertionError('Cargo.toml must set rust-version = "X.Y"')
    return match.group(1)


def ci_msrv_toolchain(text: str) -> str:
    job = _MSRV_JOB.search(text)
    if job is None:
        raise AssertionError("ci.yml must define an msrv job")
    pins = _TOOLCHAIN_PIN.findall(job.group(1))
    if len(pins) != 1:
        raise AssertionError(
            "msrv job must pin exactly one dtolnay/rust-toolchain@X.Y version; "
            f"found {pins!r}. Keep it equal to Cargo.toml rust-version."
        )
    return pins[0]


def assert_msrv_aligned(cargo_text: str, ci_text: str) -> None:
    declared = cargo_msrv(cargo_text)
    pinned = ci_msrv_toolchain(ci_text)
    assert pinned == declared, (
        f"CI msrv job pins dtolnay/rust-toolchain@{pinned}, but Cargo.toml "
        f'declares rust-version = "{declared}". Update both together when '
        "raising the MSRV."
    )


def test_ci_msrv_job_matches_cargo_rust_version() -> None:
    assert_msrv_aligned(
        CARGO_TOML.read_text(encoding="utf-8"),
        CI_WORKFLOW.read_text(encoding="utf-8"),
    )


def test_detects_historical_dependabot_msrv_drift() -> None:
    """Regression for 32b893e: toolchain tag moved without rust-version."""
    cargo = 'rust-version = "1.93"\n'
    ci = (
        "jobs:\n"
        "  msrv:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - name: Set up Rust (MSRV)\n"
        "        uses: dtolnay/rust-toolchain@1.100\n"
    )
    try:
        assert_msrv_aligned(cargo, ci)
    except AssertionError as error:
        message = str(error)
        assert "1.100" in message and "1.93" in message
        assert "Update both together" in message
    else:
        raise AssertionError("expected MSRV drift to be rejected")
