#!/usr/bin/env python3
"""Fail when the Rust floor drifts.

`rust-version` in Cargo.toml is the crate's minimum, `rust-version` in
python/Cargo.toml is the Python module's, and the README states both.
`--msrv linkcell|python` prints one for the CI jobs that install exactly
that toolchain, as X.Y.0.
"""

import argparse
import re
import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]


def toml(rel):
    return tomllib.loads((ROOT / rel).read_text(encoding="utf-8"))


def rust_versions():
    return {
        "linkcell": toml("Cargo.toml")["package"]["rust-version"],
        "python": toml("python/Cargo.toml")["package"]["rust-version"],
    }


def toolchain(version):
    """`1.80` is rustup's newest 1.80.x; the floor is the first release, 1.80.0."""
    return version if version.count(".") >= 2 else f"{version}.0"


def as_tuple(version):
    return tuple(int(part) for part in version.split("."))


def msrv_errors():
    floors = rust_versions()
    errors = []
    if as_tuple(floors["python"]) < as_tuple(floors["linkcell"]):
        errors.append(
            f"python/Cargo.toml rust-version {floors['python']} is below "
            f"Cargo.toml rust-version {floors['linkcell']}"
        )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for key, pattern in (
        ("linkcell", r"The crate needs Rust (\d+\.\d+(?:\.\d+)?) or newer"),
        ("python", r"Python module from source needs Rust (\d+\.\d+(?:\.\d+)?) or newer"),
    ):
        found = re.findall(pattern, readme)
        if found != [floors[key]]:
            errors.append(f"README.md states Rust {found}, but the {key} rust-version is {floors[key]}")
    ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    for got in re.findall(r"toolchain:\s*['\"]?(\d+\.\d+)", ci):
        if got not in floors.values():
            errors.append(f"ci.yml pins toolchain {got}, which is not a rust-version")
    for key in floors:
        if f"check-rust-floors.py --msrv {key}" not in ci:
            errors.append(f"ci.yml has no job that reads the {key} rust-version")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--msrv",
        choices=("linkcell", "python"),
        help="print that crate's rust-version and exit",
    )
    args = parser.parse_args()
    floors = rust_versions()
    if args.msrv:
        print(toolchain(floors[args.msrv]))
        return
    errors = msrv_errors()
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        sys.exit(1)
    print(f"Rust floor {floors['linkcell']} (python {floors['python']})")


if __name__ == "__main__":
    main()
