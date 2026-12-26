#!/usr/bin/env python3
"""Fail when a copy of the version disagrees with Cargo.toml [package].version.

The copies are the Python crate, pyproject.toml, Cargo.lock, meson.build,
CITATION.cff, the `revision = vX.Y.Z` wrap snippets and the
`find_package(linkcell X.Y` lines in the docs. `--tag NAME` also requires
NAME to be v<version>, so a tag pushed before the release commit fails.

It also fails when the Rust floor drifts. `rust-version` in Cargo.toml is
the crate's minimum, `rust-version` in python/Cargo.toml is the Python
module's, and the README states both. `--msrv linkcell|python` prints one
for the CI jobs that install exactly that toolchain, as X.Y.0.

The workflows check out minimage and rgsafemath at MINIMAGE_REF and
RGSAFEMATH_REF. Each is the tag of the version Cargo.toml requires, or a
full commit between two releases. A release tag takes only the tags.
"""

import argparse
import re
import sys
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[1]
SNIPPETS = [
    "README.md",
    "docs/orgmode/how-to/embed-c.org",
    "docs/orgmode/how-to/embed-cpp.org",
    "docs/orgmode/how-to/load-at-run-time.org",
    "tests/cmake-consumer/CMakeLists.txt",
]


def toml(rel):
    return tomllib.loads((ROOT / rel).read_text(encoding="utf-8"))


def copies():
    yield "python/Cargo.toml", toml("python/Cargo.toml")["package"]["version"]
    yield "pyproject.toml", toml("pyproject.toml")["project"]["version"]
    for package in toml("Cargo.lock")["package"]:
        if package["name"] in ("linkcell", "linkcell-python"):
            yield f"Cargo.lock {package['name']}", package["version"]
    for rel in ("meson.build", "packaging/linkcell-headers/meson.build"):
        meson = (ROOT / rel).read_text(encoding="utf-8")
        project = re.search(r"^project\((.*?)^\)", meson, re.M | re.S)
        found = re.findall(r"^\s*version:\s*'([^']*)'", project.group(1), re.M) if project else []
        yield f"{rel} project()", found[0] if len(found) == 1 else found
    python_test = "tests/python/test_knearest.py"
    text = (ROOT / python_test).read_text(encoding="utf-8")
    found = re.findall(r"""^\s*assert linkcell\.__version__ == ["']([^"']+)["']$""", text, re.M)
    yield python_test, found[0] if len(found) == 1 else found
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    found = re.findall(r"^version:\s*['\"]?([^'\"\s]+)", cff, re.M)
    yield "CITATION.cff", found[0] if len(found) == 1 else found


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
        if f"check-versions.py --msrv {key}" not in ci:
            errors.append(f"ci.yml has no job that reads the {key} rust-version")
    return errors


def sibling_errors(released):
    required = toml("Cargo.toml")["dependencies"]
    errors = []
    for name, crate in (("MINIMAGE_REF", "minimage"), ("RGSAFEMATH_REF", "rgsafemath-core")):
        tag = f"v{required[crate]['version']}"
        refs = {}
        for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
            for ref in re.findall(rf"^  {name}: (\S+)", path.read_text(encoding="utf-8"), re.M):
                refs.setdefault(ref, []).append(path.name)
        if len(refs) != 1:
            errors.append(f"the workflows need one {name}, not {refs}")
        for ref, files in refs.items():
            commit = re.fullmatch(r"[0-9a-f]{40}", ref) and not released
            if ref != tag and not commit:
                errors.append(f"{name} is {ref} in {', '.join(files)}, but Cargo.toml requires {tag}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", help="release tag, which must be v<version>")
    parser.add_argument(
        "--msrv",
        choices=("linkcell", "python"),
        help="print that crate's rust-version and exit",
    )
    args = parser.parse_args()
    if args.msrv:
        print(toolchain(rust_versions()[args.msrv]))
        return

    version = toml("Cargo.toml")["package"]["version"]
    minor = ".".join(version.split(".")[:2])
    errors = [f"{where} has {got!r}" for where, got in copies() if got != version]
    for rel in SNIPPETS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for got in re.findall(r"^revision = (\S+)", text, re.M):
            if got != f"v{version}":
                errors.append(f"{rel} wrap revision is {got}")
        for got in re.findall(r"find_package\(linkcell (\S+)", text):
            if got != minor:
                errors.append(f"{rel} asks find_package(linkcell {got})")
    if args.tag is not None and args.tag != f"v{version}":
        errors.append(f"tag {args.tag} is not v{version}")
    for error in errors:
        print(f"Cargo.toml is {version}, but {error}", file=sys.stderr)
    floor_errors = msrv_errors() + sibling_errors(released=args.tag is not None)
    for error in floor_errors:
        print(error, file=sys.stderr)
    if errors or floor_errors:
        sys.exit(1)
    floors = rust_versions()
    print(
        f"every copy of the version is {version}; "
        f"Rust floor {floors['linkcell']} (python {floors['python']})"
    )


if __name__ == "__main__":
    main()
