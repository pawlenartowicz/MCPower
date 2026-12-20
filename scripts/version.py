#!/usr/bin/env python3
"""Set or check the one version every port shares.

    scripts/version.py 1.2.3            write 1.2.3 into every version file
    scripts/version.py --check          every version file equals Cargo.toml
    scripts/version.py --check 1.2.3    every version file equals 1.2.3

The changelog entries are written by hand; --check fails until they exist.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Each pattern captures (text before the version)(the version).
TOML = r'(?m)^(version = ")([^"]+)'
JSON = r'(?m)^(  "version": ")([^"]+)'
LOCK = r'(name = "(?:engine-[a-z-]+|mcpower-app)"\nversion = ")([^"]+)'

FILES = {
    "Cargo.toml": TOML,
    "Cargo.lock": LOCK,
    "ports/r/src/rust/Cargo.lock": LOCK,
    "ports/py/pyproject.toml": TOML,
    "ports/r/DESCRIPTION": r"(?m)^(Version: )(\S+)",
    "ports/app/src-tauri/tauri.conf.json": JSON,
    "ports/wasm/package.json": JSON,
    "CITATION.cff": r"(?m)^(version: )(\S+)",
}
CHANGELOGS = {"CHANGELOG.md": "## [{}]", "ports/r/NEWS.md": "# mcpower {}"}


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def check(want):
    errors = []
    for name, pattern in FILES.items():
        found = {m[2] for m in re.finditer(pattern, read(name))}
        if found != {want}:
            errors.append(f"{name}: found {', '.join(sorted(found)) or 'no version'}, expected {want}")
    for name, heading in CHANGELOGS.items():
        heading = heading.format(want)
        if not re.search(rf"(?m)^{re.escape(heading)}(\s|$)", read(name)):
            errors.append(f"{name}: no '{heading}' entry")
    for error in errors:
        print(f"version: {error}", file=sys.stderr)
    if not errors:
        print(f"version: all files at {want}")
    return bool(errors)


def set_version(new):
    for name, pattern in FILES.items():
        text, count = re.subn(pattern, rf"\g<1>{new}", read(name))
        if not count:
            sys.exit(f"version: {name}: no version found")
        (ROOT / name).write_text(text, encoding="utf-8")


def main(args):
    checking = args[:1] == ["--check"]
    versions = args[1:] if checking else args
    if len(versions) > 1 or not (versions or checking):
        sys.exit(__doc__)
    if versions and not re.fullmatch(r"\d+\.\d+\.\d+", versions[0]):
        sys.exit(f"version: '{versions[0]}' is not X.Y.Z")
    if not checking:
        set_version(versions[0])
    want = versions[0] if versions else re.search(TOML, read("Cargo.toml"))[2]
    return check(want)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
