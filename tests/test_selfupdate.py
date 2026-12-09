"""freehand-local updates: the registry's newest version, a daily background check that installs it, /update."""
from __future__ import annotations

import json
import os
import stat
from http.server import BaseHTTPRequestHandler

import pytest

from fakes import send_json
from freehand import __version__, cli, selfupdate
from test_runtime import serve


def bumped(version: str = __version__) -> str:
    major, minor, patch = (int(p) for p in version.split("."))
    return f"{major}.{minor}.{patch + 1}"


@pytest.fixture
def registry(monkeypatch):
    """A fake npm registry answering /freehand-local/latest with state["version"]; counts the requests."""
    state = {"version": bumped(), "hits": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            state["hits"] += 1
            if self.path == "/freehand-local/latest":
                send_json(self, 200, {"name": "freehand-local", "version": state["version"]})
            else:
                send_json(self, 404, {"error": "not found"})

        def log_message(self, *args):
            pass

    server, url = serve(Handler)
    monkeypatch.setenv("FREEHAND_NPM_REGISTRY", url)
    monkeypatch.setenv("FREEHAND_NPM_INSTALL", "1")
    monkeypatch.delenv("FREEHAND_NO_UPDATE_CHECK", raising=False)
    yield state
    server.shutdown()


@pytest.fixture
def npm(tmp_path, monkeypatch):
    """A fake npm on PATH that records its arguments (and fails when FAKE_NPM_FAIL is set)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "npm.log"
    script = bin_dir / "npm"
    script.write_text(f'#!/bin/sh\necho "$@" >> {log}\n'
                      'if [ -n "$FAKE_NPM_FAIL" ]; then echo "npm ERR! code EACCES" >&2; exit 243; fi\n'
                      'echo "changed 1 package"\n')
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log


def test_versions_compare_as_numbers():
    assert selfupdate.newer("0.1.10", "0.1.9")
    assert not selfupdate.newer("0.1.5", "0.1.5")
    assert not selfupdate.newer("0.1.4", "0.1.5")
    assert not selfupdate.newer("garbage", "0.1.5")
    assert not selfupdate.newer(None, "0.1.5")


def test_update_installs_the_newest_release_with_npm(registry, npm):
    rc, said = selfupdate.update_now()
    assert rc == 0
    assert npm.read_text().split() == ["install", "-g", f"freehand-local@{registry['version']}"]
    assert registry["version"] in said and "next launch" in said
    assert selfupdate.read_state()["installed"] == registry["version"]


def test_update_says_when_this_is_the_newest(registry, npm):
    registry["version"] = __version__
    rc, said = selfupdate.update_now()
    assert rc == 0 and "is the newest" in said
    assert not npm.exists()


def test_update_reports_npm_failure(registry, npm, monkeypatch):
    monkeypatch.setenv("FAKE_NPM_FAIL", "1")
    rc, said = selfupdate.update_now()
    assert rc == 1 and "EACCES" in said


def test_freehand_update_command_uses_npm_for_npm_installs(registry, npm, capsys):
    assert cli.main(["update"]) == 0
    assert f"freehand-local@{registry['version']}" in npm.read_text()
    assert "Installed freehand-local" in capsys.readouterr().out


def test_background_check_installs_once_and_then_waits_a_day(registry, npm):
    told: list[str] = []
    selfupdate.check_in_background({}, told.append, now=1_000_000)
    assert told == [f"Updated freehand-local to {registry['version']}: the next launch runs it."]
    assert npm.read_text().count("install") == 1
    # the next launch the same day: no request, nothing installed again, a reminder to restart
    told.clear()
    selfupdate.check_in_background({}, told.append, now=1_000_000 + 3600)
    assert registry["hits"] == 1
    assert npm.read_text().count("install") == 1
    assert told == [f"freehand-local {registry['version']} is installed: restart Freehand to run it."]
    # a day later it asks again
    selfupdate.check_in_background({}, told.append, now=1_000_000 + selfupdate.DAY_S + 1)
    assert registry["hits"] == 2


def test_background_check_only_tells_when_auto_update_is_off(registry, npm):
    told: list[str] = []
    selfupdate.check_in_background({"auto_update": False}, told.append, now=1_000_000)
    assert told == [f"freehand-local {registry['version']} is out (this is {__version__}): /update installs it."]
    assert not npm.exists()


def test_background_check_is_quiet_when_up_to_date_offline_or_not_from_npm(registry, npm, monkeypatch):
    told: list[str] = []
    registry["version"] = __version__
    selfupdate.check_in_background({}, told.append, now=1_000_000)
    assert told == [] and not npm.exists()
    monkeypatch.setenv("FREEHAND_NPM_REGISTRY", "http://127.0.0.1:9")       # nothing listens there
    selfupdate.write_state(checked=0)
    selfupdate.check_in_background({}, told.append, now=1_000_000)
    assert told == []
    monkeypatch.delenv("FREEHAND_NPM_INSTALL")
    hits = registry["hits"]
    selfupdate.check_in_background({}, told.append, now=9_000_000)
    assert registry["hits"] == hits and told == []


def test_the_state_file_lives_in_freehand_home(registry, npm):
    selfupdate.update_now()
    from freehand.runtime import auth
    data = json.loads((auth.home() / "update.json").read_text())
    assert data["latest"] == registry["version"]


def test_slash_update_installs_and_toggles_auto_update(tmp_path, registry, npm, monkeypatch):
    from fakes import say
    from freehand import session
    from repl_driver import wait_until
    from test_tui_fixes import started
    monkeypatch.setenv("FREEHAND_NO_UPDATE_CHECK", "1")            # only the explicit /update below
    srv, drv = started(tmp_path, [[say("hi")]])
    try:
        drv.turn("hello")
        drv.send("/update\r")
        wait_until(lambda: "next launch runs it" in drv.out, what="the update")
        assert f"freehand-local@{registry['version']}" in npm.read_text()
        drv.send("/update off\r")
        wait_until(lambda: session.load_settings().get("auto_update") is False, what="auto update off")
        drv.send("/update on\r")
        wait_until(lambda: session.load_settings().get("auto_update") is True, what="auto update on")
        drv.quit()
    finally:
        srv.close()
