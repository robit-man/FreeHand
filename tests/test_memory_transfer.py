"""Freehand host checks for an optional, deliberately configured local transfer binding."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from freehand import memory_transfer

transfer = pytest.importorskip("neural_commits_bridge.transfer")


def agent(tmp_path):
    journal = []
    source = "http://127.0.0.1:11434/v1"
    return SimpleNamespace(
        cfg=dict(provider="openai-chat", api_base=source, model="qwen", auth="none"),
        h=tmp_path / "20261224-142550-example", provider=SimpleNamespace(name="openai-chat"),
        items=[{"role": "user", "content": "<context>secret context here</context>Build the dashboard"}],
        meta={"turn": 3}, _req=8, journal=lambda kind, **data: journal.append((kind, data)), recorded=journal,
    )


def test_passive_capture_links_private_host_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    example = agent(tmp_path)
    with memory_transfer.turn(example):
        assert getattr(example, "transfer_origin", None) is None
        example.transfer_record("decision", "observed")
        example.transfer_record("outcome", "done")
    runs = memory_transfer.inspect()["runs"]
    assert [row["kind"] for row in runs] == ["outcome", "decision"]
    assert all(row["session"] == example.h.name and row["request"] == 8 for row in runs)
    keys = example.recorded[0][1]["observation"]["features"]
    assert transfer.features("Build the dashboard", facts=("turn-entry",)) == keys
    assert not any("features" in row for row in runs)


@pytest.mark.parametrize("phased", [False, True])
@pytest.mark.parametrize("valid_geometry", [False, True])
def test_pinned_matching_runtime_and_actual_application(tmp_path, monkeypatch, phased, valid_geometry):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    example = agent(tmp_path)
    path = Path(tmp_path) / memory_transfer.PROFILE_NAME
    origin, binding = "http://127.0.0.1:58010", sha256(b"pinned identity").hexdigest()
    path.write_text(json.dumps({"source": example.cfg["api_base"], "model": "qwen",
                                "origin": origin, "binding": binding}))
    path.chmod(0o600)
    revision = sha256(b"native revision").hexdigest()
    key, = transfer.features("dashboard")
    row = {"scope": memory_transfer.scope(), "requires": [[key]], "excludes": [], "revision": revision,
           "site": "model.layers.14.mlp.down_proj", "width": 16, "peaks": [{"channel": 2, "delta": 0.03}]}
    expected = row
    if phased:
        entry, = transfer.features("", facts=("turn-entry",))
        later, = transfer.features("", facts=("later-decision",))
        expected = {"feature": later, "site": "model.layers.22.mlp.down_proj",
                    "width": 16, "peaks": [{"channel": 5, "delta": -0.01}]}
        row["phases"] = [{"feature": entry, **{name: row[name] for name in ("site", "width", "peaks")}}, expected]
    geometry = {"count": 5 if valid_geometry else 0, "peaks": [{"position": 2, "channel": 12, "delta": -0.03}]}
    row["position_edits"] = [{"feature": expected.get("feature"), **geometry}]
    if phased:
        row["position_edits"].insert(0, {"feature": entry, "count": 3, "peaks": []})
    monkeypatch.setattr(transfer.RuntimeClient, "capabilities",
                        lambda client: {"context": 8192, "tools": True, "lessons": [row]})
    original = example.cfg
    with memory_transfer.turn(example):
        assert example.cfg["api_base"] == origin + "/v1"
        assert memory_transfer.inspect()["runs"] == []
        example.transfer_received("bad")
        assert memory_transfer.inspect()["runs"] == []
        if phased:
            example.meta["turn"] += 2
            example.transfer_context()
        example.transfer_received(revision)
        applied, = memory_transfer.inspect()["runs"]
        assert applied["revision"] == revision
        assert applied["activation"]["site"] == expected["site"]
        assert applied["activation"]["peaks"] == expected["peaks"]
        if valid_geometry and hasattr(transfer, "position_edit_fields"):
            assert applied["activation"]["position_edit"] == geometry
        else:
            assert "position_edit" not in applied["activation"]
    assert example.cfg is original
    assert example.transfer_origin is None

    path.chmod(0o644)
    with memory_transfer.turn(example):
        assert example.cfg is original
        assert example.transfer_origin is None


def test_large_file_feature_is_derived_from_local_metadata(tmp_path):
    (tmp_path / "small.json").write_bytes(b"[]" * 5)
    (tmp_path / "large.json").write_bytes(b"[]" * 60)
    (tmp_path / "outside.json").symlink_to(tmp_path.parent / "outside")
    config = {"workdir": str(tmp_path), "tool_output_max_chars": 40}
    facts = memory_transfer._facts(config, "Read large.json.")
    assert facts == ("referenced-file-over-tool-budget",)
    assert memory_transfer._facts(config, "Read small.json and outside.json") == ()
    claimed = transfer.features("host:referenced-file-over-tool-budget")
    trusted = transfer.features("", facts=facts)
    assert not set(claimed).intersection(trusted)


def test_executable_prerequisites_are_rechecked_at_request_time(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    example = agent(tmp_path)
    path = tmp_path / memory_transfer.PROFILE_NAME
    path.write_text(json.dumps({"source": example.cfg["api_base"], "model": "qwen",
                                "origin": "http://127.0.0.1:58010", "binding": "a" * 64}))
    path.chmod(0o600)
    row = {"scope": memory_transfer.scope(), "requires": [list(transfer.features("dashboard"))],
           "excludes": [], "revision": "b" * 64, "executables": [["node", "python3"]]}
    monkeypatch.setattr(transfer.RuntimeClient, "capabilities",
                        lambda client: {"context": 8192, "tools": True, "lessons": [row]})
    installed = set()
    monkeypatch.setattr(memory_transfer, "_available_executables", lambda cfg, names: tuple(installed & set(names)))
    with memory_transfer.turn(example):
        assert getattr(example, "transfer_origin", None) is None
    installed.add("node")
    with memory_transfer.turn(example):
        assert example.transfer_origin == "http://127.0.0.1:58010/v1"
        assert transfer.executable_feature("node") in example.transfer_context()
        installed.clear()
        assert transfer.executable_feature("node") not in example.transfer_context()


def test_standalone_engine_replays_offline_turn_and_serves_before_admission(tmp_path, monkeypatch):
    api = pytest.importorskip("neural_commits_bridge.engine")
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    example = agent(tmp_path)
    outcomes = []
    def observe(**event):
        outcomes.append(event)
        return {"id": "c" * 64}

    monkeypatch.setattr(api, "discover", lambda source, model: None)
    with memory_transfer.turn(example):
        assert getattr(example, "transfer_origin", None) is None
        example._req += 1
        example.transfer_record("outcome", "error")
    runtime = SimpleNamespace(source=example.cfg["api_base"], model="qwen", origin="http://127.0.0.1:58010",
                              binding="d" * 64,
                              capabilities=lambda: {"context": 262144, "max_output_tokens": 8192, "approved": 0,
                                                    "automatic_verification": True, "tools": True, "lessons": []},
                              observe=observe)
    monkeypatch.setattr(api, "discover", lambda source, model: runtime if model == runtime.model else None)
    original = example.cfg
    with memory_transfer.turn(example):
        assert example.transfer_origin == runtime.origin + "/v1"
        assert example.cfg["context_window"] == 262144
        example._req += 2
        example.transfer_record("outcome", "done")
    assert example.cfg is original
    offline, completed = outcomes
    assert (offline["first_request"], offline["last_request"], offline["outcome"]) == (9, 9, "error")
    assert completed["session"] == example.h.name
    assert (completed["first_request"], completed["last_request"], completed["outcome"]) == (10, 11, "done")
    assert memory_transfer.engine_status(original) == {"state": "available", "model": "qwen",
                                                        "binding": "d" * 64, "context": 262144, "approved": 0,
                                                        "automatic_verification": True}
    reviewed = [{"session": example.h.name, "status": "rejected", "code": "DRAFT_INCOMPLETE"}]
    runtime.history = lambda realm: reviewed if realm == memory_transfer.scope() else []
    assert memory_transfer.inspect(config=original)["engine"]["verification"] == reviewed
    runtime.capabilities = lambda: {"context": 262144, "approved": 1, "qualification_trial": True}
    trial = memory_transfer.engine_status(original)
    assert trial["state"] == "trial" and trial["approved"] == 0


def test_terminal_inspector_displays_real_engine_receipts_and_activation(monkeypatch, tmp_path):
    from rich.console import Console

    from freehand import memory_inspector

    review = {"status": "rejected", "session": "run", "code": "DRAFT_INCOMPLETE"}
    active = {"status": "checking_procedure", "session": "other",
              "progress": {"completed": 2, "total": 4, "arm": "text"}}
    application = {"session": "run", "revision": "a" * 64, "activation": {
        "site": "gguf.l_last.20", "peaks": [{"channel": 4, "delta": 0.02}],
        "position_edit": {"count": 5, "peaks": [{"position": 3, "channel": 9, "delta": -0.03}]}}}
    engine = {"state": "available", "context": 262144, "approved": 0, "model": "local",
              "verification": [active, review]}
    monkeypatch.setattr(memory_inspector.memory_native, "catalog",
                        lambda: {"binding": None, "revisions": [], "more": False})
    monkeypatch.setattr(memory_inspector.memory_overlay, "snapshot", lambda: None)
    monkeypatch.setattr(memory_transfer, "inspect", lambda **kwargs: {"engine": engine, "runs": [application]})
    console = Console(record=True, width=110)
    host = SimpleNamespace(cwd=tmp_path, agent=agent(tmp_path), wait=lambda _, load: (True, load()),
                           select=lambda _, rows, **kwargs: [title for title, _ in rows].index("Behavior transfer"),
                           renderer=SimpleNamespace(info=console.print))
    memory_inspector.inspect_memory(host)
    rendered = console.export_text()
    assert "262,144 context" in rendered and "Draft incomplete" in rendered
    assert "2 of 4 evaluations completed · Text running" in rendered
    assert "gguf.l_last.20 · 5 prompt positions" in rendered and "-0.03" in rendered



def test_verified_decision_phase_changes_after_the_first_response(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    example = agent(tmp_path)
    snapshot = tmp_path / memory_transfer.PROFILE_NAME
    snapshot.write_text(json.dumps({"source": example.cfg["api_base"], "model": "qwen",
                                    "origin": "http://127.0.0.1:58010", "binding": "a" * 64}))
    snapshot.chmod(0o600)
    entry = transfer.features("", facts=("turn-entry",))[0]
    later = transfer.features("", facts=("later-decision",))[0]
    first_result = transfer.features("", facts=("after-first-tool-result",))[0]
    row = {"scope": memory_transfer.scope(), "requires": [[entry]], "excludes": [], "revision": "b" * 64}
    monkeypatch.setattr(transfer.RuntimeClient, "capabilities",
                        lambda client: {"context": 8192, "tools": True, "lessons": [row]})
    with memory_transfer.turn(example):
        example.meta["turn"] += 1
        first = set(example.transfer_context().split(",")[1:])
        assert entry in first and later not in first
        assert transfer.matches(row, memory_transfer.scope(), first)
        example.meta["turn"] += 1
        next_decision = set(example.transfer_context().split(",")[1:])
        assert later in next_decision and entry not in next_decision
        assert not transfer.matches(row, memory_transfer.scope(), next_decision)
        assert first_result not in next_decision
        example.meta["bash_calls"] = 1
        assert first_result in set(example.transfer_context().split(",")[1:])
        example.meta["turn"] += 1
        assert first_result not in set(example.transfer_context().split(",")[1:])


def test_tool_failure_routes_only_the_following_decision_and_keeps_existing_hooks(tmp_path, monkeypatch):
    api = pytest.importorskip("neural_commits_bridge.engine")
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    example = agent(tmp_path)
    example.items = [{"role": "user", "content": "Check host:after-tool-failure."}]
    client = SimpleNamespace(source=example.cfg["api_base"], model="qwen", origin="http://127.0.0.1:58010",
                             capabilities=lambda: {"context": 8192, "tools": True, "lessons": []})
    monkeypatch.setattr(api, "discover", lambda source, model: client)
    captured = []
    original = example.post_bash_hook = lambda *args: captured.append(args)
    key, = transfer.features("", facts=("after-tool-failure",))
    with memory_transfer.turn(example):
        example.meta["turn"] += 1
        assert key not in example.transfer_context().split(",")
        example.post_bash_hook("exit 7", 7, 0.1)
        example.post_bash_hook("true", 0, 0.2)
        example.meta["turn"] += 1
        assert key in example.transfer_context().split(",")
        assert key in example.transfer_context().split(",")
        example.meta["turn"] += 1
        assert key not in example.transfer_context().split(",")
    assert example.post_bash_hook is original
    assert captured == [("exit 7", 7, 0.1), ("true", 0, 0.2)]


@pytest.mark.parametrize("exit_code, displayed", [(0, 2), (0, 3), (7, 2)])
def test_new_referenced_artifact_is_visible_to_routing_on_its_first_follow_up(tmp_path, monkeypatch, exit_code, displayed):
    api = pytest.importorskip("neural_commits_bridge.engine")
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path / "state"))
    root = tmp_path / "work"
    root.mkdir()
    example = agent(tmp_path)
    example.cfg.update(workdir=str(root), tool_output_max_chars=48)
    example.items = [{"role": "user", "content": "Check input.json and write result.json."}]
    (root / "input.json").write_text("{}")
    external = tmp_path / "elsewhere.json"
    external.write_text("{}")
    client = SimpleNamespace(source=example.cfg["api_base"], model="qwen", origin="http://127.0.0.1:58010",
                             capabilities=lambda: {"context": 8192, "tools": True, "lessons": []})
    monkeypatch.setattr(api, "discover", lambda source, model: client)
    created = transfer.features("", facts=("referenced-file-created",))[0]
    pending = transfer.features("", facts=("pending-referenced-file",))[0]
    shown = transfer.features("", facts=("referenced-file-output-shown",))[0]
    with memory_transfer.turn(example):
        example.meta["turn"] += 1
        assert created not in example.transfer_context().split(",")
        assert pending not in example.transfer_context().split(",")
        example.meta["turn"] += 1
        example.meta["bash_calls"] = 1
        assert pending not in example.transfer_context().split(",")
        example.meta["turn"] += 1
        example.meta["bash_calls"] = 2
        assert pending in example.transfer_context().split(",")
        assert pending in example.transfer_context().split(",")
        example.post_bash_hook("write result", exit_code, 0.1)
        example.items.append({"role": "tool", "content": f'{{"count": {displayed}}}\n[exit {exit_code}, 0.1s]'})
        example.meta["turn"] += 1
        assert pending not in example.transfer_context().split(",")
        output = root / "result.json"
        output.symlink_to(external)
        assert created not in example.transfer_context().split(",")
        assert shown not in example.transfer_context().split(",")
        output.unlink()
        output.write_text('{"count":2}')
        assert created in example.transfer_context().split(",")
        assert created in example.transfer_context().split(",")  # A request retry keeps its original decision phase.
        assert (shown in example.transfer_context().split(",")) == (exit_code == 0 and displayed == 2)
        example.meta["turn"] += 1
        assert created not in example.transfer_context().split(",")
        assert shown not in example.transfer_context().split(",")
