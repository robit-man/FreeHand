"""Exercise npm startup without a resolver or an internet connection."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def executable(path, body):
    path.write_text("#!/bin/sh\nset -eu\n" + body)
    path.chmod(0o755)


@pytest.mark.parametrize("previous_launch", [False, True])
def test_npm_launcher_uses_the_installed_runtime_offline(tmp_path, previous_launch):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the npm release")
    prefix = tmp_path / "prefix with spaces"
    package = prefix / "lib" / "node_modules" / "freehand-local"
    package.mkdir(parents=True)
    for name in ("freehand", "runtime.js"):
        shutil.copy2(ROOT / "npm" / name, package / name)
    bundle = package / "runtime"
    (bundle / "bin").mkdir(parents=True)
    key = "b" * 32
    (bundle / ".freehand-runtime").write_text(key + "\n")
    args = tmp_path / "args"
    executable(bundle / "bin" / "python3.12", (
        'printf "%s\\n" "$0" "$FREEHAND_NPM_INSTALL" "$FREEHAND_NPM_PREFIX" "$FREEHAND_OPERATOR_PATH" "$@" > "$TEST_ARGS"\n'
    ))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "node").symlink_to(node)
    for name in ("dirname", "readlink"):
        (bin_dir / name).symlink_to(shutil.which(name))
    command = bin_dir / "freehand"
    command.symlink_to(package / "freehand")
    cache = tmp_path / "empty cache"
    saved = cache / "freehand" / "npm-runtime" / key
    env = {**os.environ, "PATH": str(bin_dir), "TEST_ARGS": str(args), "XDG_CACHE_HOME": str(cache)}
    launch = [str(command), "--model", "model with spaces"]
    if previous_launch:
        shutil.copytree(bundle, saved)
        executable(bundle / "bin" / "python3.12", "exit 19\n")
    subprocess.run(launch, check=True, env=env)
    assert args.read_text().splitlines() == [
        str(saved / "bin" / "python3.12"), "1", str(prefix), str(bin_dir),
        "-I", "-m", "freehand", "--model", "model with spaces",
    ]


def test_startup_without_npm_lifecycle_has_a_local_repair_message(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the npm release")
    script = shutil.copy2(ROOT / "npm/runtime.js", tmp_path / "runtime.js")
    failed = subprocess.run([node, script, "launch"], capture_output=True, text=True)
    assert failed.returncode == 1 and not failed.stdout
    assert "Reinstall freehand-local with npm lifecycle scripts enabled" in failed.stderr


def test_uv_platform_selection():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the npm release")
    script = """
const {candidates} = require('./npm/provision-uv.js');
const cases = [['linux','x64','2.36',0,'LE'], ['linux','arm64',null,0,'LE'],
    ['darwin','arm64',null,0,'LE'], ['linux','arm','2.31',7,'LE'],
    ['linux','ppc64',null,0,'BE'], ['win32','x64',null,0,'LE']];
console.log(JSON.stringify(cases.map(c => candidates(...c))));
"""
    output = subprocess.check_output([node, "-e", script], cwd=ROOT, text=True)
    assert json.loads(output) == [
        ["x86_64-unknown-linux-gnu", "x86_64-unknown-linux-musl"],
        ["aarch64-unknown-linux-musl", "aarch64-unknown-linux-gnu"],
        ["aarch64-apple-darwin"],
        ["armv7-unknown-linux-gnueabihf", "armv7-unknown-linux-musleabihf"],
        [], [],
    ]
