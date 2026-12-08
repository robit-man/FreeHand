#!/usr/bin/env python3
"""Build the freehand-local npm tarball from this checkout's Python wheel."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=root / "dist")
    out = parser.parse_args().out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        package = Path(tmp)
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(package)], cwd=root, check=True)
        wheel, = package.glob("freehand_ai-*.whl")
        manifest = {"name": "freehand-local", "version": wheel.name.split("-")[1], "license": "MIT",
                    "description": "Freehand coding agent with Ollama as the default",
                    "bin": {"freehand": "freehand"}, "os": ["darwin", "linux"],
                    "files": ["freehand", wheel.name, "THIRD_PARTY_NOTICES.md"]}
        (package / "package.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for filename in ("freehand", "README.md"):
            shutil.copy2(root / "npm" / filename, package / filename)
        for filename in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            shutil.copy2(root / filename, package / filename)
        subprocess.run(["npm", "pack", "--pack-destination", str(out)], cwd=package, check=True)


if __name__ == "__main__":
    main()
