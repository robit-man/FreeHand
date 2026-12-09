#!/usr/bin/env python3
"""Set Freehand's version in the four places that must match, and clear stale bytecode.

`__version__`, the runtime's `VERSION`, `desktop/package.json` and `desktop/package-lock.json` are set together.
Bytecode under src/ and tests/ is removed: Python reuses a .pyc whose recorded source mtime and size match, and a
version string of the same length written within the same second would otherwise keep reporting the old version."""

import argparse
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("version", help="the new version, e.g. 0.1.6")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)       # a copy, in tests
    args = parser.parse_args()
    version, root = args.version, args.root
    if not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", version):    # npm refuses leading zeros
        parser.error("give the version as MAJOR.MINOR.PATCH without leading zeros")
    lines = ((root / "src/freehand/__init__.py", r'^__version__ = ".*"$', f'__version__ = "{version}"'),
             (root / "src/freehand/runtime/agent.py", r'^VERSION = ".*"$', f'VERSION = "{version}"'))
    for path, pattern, line in lines:
        text, count = re.subn(pattern, line, path.read_text(encoding="utf-8"), count=1, flags=re.M)
        if count != 1:
            raise SystemExit(f"no version line in {path}")
        path.write_text(text, encoding="utf-8")
    package = root / "desktop/package.json"
    data = json.loads(package.read_text(encoding="utf-8"))
    data["version"] = version
    package.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    lock = root / "desktop/package-lock.json"
    data = json.loads(lock.read_text(encoding="utf-8"))
    data["version"] = data["packages"][""]["version"] = version
    lock.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for cache in [*(root / "src").rglob("__pycache__"), *(root / "tests").rglob("__pycache__")]:
        shutil.rmtree(cache, ignore_errors=True)
    print(f"Freehand {version}: version set in four places, bytecode cleared")


if __name__ == "__main__":
    main()
