#!/usr/bin/env python3
"""Build the freehand-local npm tarball from this checkout's Python wheel."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


MEMORY_REPO = "https://github.com/robit-man/neural-commits-bridge.git"
MEMORY_TAG = "v0.2.0"
MEMORY_COMMIT = "94c6c94894508f613d4bfb157067670382e95792"
README_HEADER = "freehand-local-header.svg"


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=root / "dist")
    parser.add_argument("--bridge-source", type=Path, help="local git repository for an integration build")
    parser.add_argument("--bridge-commit", help="exact local bridge revision for an integration build")
    args = parser.parse_args()
    if bool(args.bridge_source) != bool(args.bridge_commit) or (
            args.bridge_commit and not re.fullmatch(r"[a-f0-9]{40}", args.bridge_commit)):
        parser.error("--bridge-source and a full --bridge-commit must be provided together")
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as dependency:
        package = Path(tmp)
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(package)], cwd=root, check=True)
        wheel, = package.glob("freehand_ai-*.whl")
        if args.bridge_source is not None:
            subprocess.run(["git", "clone", "--quiet", "--no-checkout", str(args.bridge_source.resolve()),
                            dependency], cwd=root, check=True)
            subprocess.run(["git", "checkout", "--quiet", "--detach", args.bridge_commit], cwd=dependency, check=True)
        else:
            subprocess.run(["git", "clone", "--quiet", "--depth", "1", "--branch", MEMORY_TAG,
                            MEMORY_REPO, dependency], cwd=root, check=True)
        actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dependency, text=True).strip()
        if actual != (args.bridge_commit or MEMORY_COMMIT):
            raise RuntimeError("The pinned Neural Commits source revision differs.")
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(package)], cwd=dependency, check=True)
        adapter, = package.glob("neural_commits_bridge-*.whl")
        subprocess.run(["uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--format", "requirements-txt",
                        "--output-file", str(package / "requirements.txt"), "--quiet"], cwd=root, check=True)
        manifest = {"name": "freehand-local", "version": wheel.name.split("-")[1], "license": "MIT",
                    "description": "Freehand coding agent with Ollama as the default",
                    "bin": {"freehand": "freehand"}, "os": ["darwin", "linux"],
                    "scripts": {"postinstall": "node runtime.js install"},
                    "engines": {"node": ">=18"}, "dependencies": {"tar": "7.5.24"},
                    "files": ["freehand", "runtime.js", "provision-uv.js", "requirements.txt", wheel.name,
                              adapter.name, README_HEADER, "THIRD_PARTY_NOTICES.md"]}
        (package / "package.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for filename in ("freehand", "runtime.js", "provision-uv.js", "README.md"):
            shutil.copy2(root / "npm" / filename, package / filename)
        for filename in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            shutil.copy2(root / filename, package / filename)
        shutil.copy2(root / "docs" / "assets" / README_HEADER, package / README_HEADER)
        subprocess.run(["npm", "pack", "--pack-destination", str(out)], cwd=package, check=True)


if __name__ == "__main__":
    main()
