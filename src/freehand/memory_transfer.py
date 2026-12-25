"""Capture ordinary local evidence and bind approved native inference to a turn."""

from contextlib import contextmanager
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
import subprocess
from urllib.parse import urlsplit

from freehand.runtime.auth import home
from freehand.runtime.shellenv import filter_env

PROFILE_NAME = "neural-transfer.json"
MISSING = (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error)


FILE_REFERENCE = re.compile(r"(?<![\w:/~-])[\w-][\w./-]{0,240}\.[A-Za-z0-9]{1,12}(?![\w/])")
SUCCESSFUL_BASH_RESULT = re.compile(r"\[exit 0(?:, [\d.]+s)?\]$")
VISIBLE_OUTPUT_BYTES = 32768


def _references(cfg, text):
    directory = cfg.get("workdir")
    if not isinstance(directory, str):
        return None, ()
    try:
        root = Path(directory).resolve(strict=True)
    except (OSError, RuntimeError):
        return None, ()
    names = tuple(dict.fromkeys(FILE_REFERENCE.findall(text[:32768])))[:24]
    return root, tuple(root / name for name in names)


def _regular_size(root, path):
    try:
        resolved = path.resolve(strict=True)
        if resolved.is_relative_to(root):
            info = resolved.stat()
            if stat.S_ISREG(info.st_mode):
                return info.st_size
    except (OSError, RuntimeError):
        pass
    return None


def _missing_references(root, paths):
    missing = []
    for path in paths:
        try:
            if path.resolve().is_relative_to(root) and not path.is_symlink() and not path.exists():
                missing.append(path)
        except (OSError, RuntimeError):
            continue
    return tuple(missing)


def _shown_file(root, paths, items):
    """Recognize file contents the model actually received after successful Bash work."""
    results = []
    for item in reversed(items[-8:]):
        if item.get("role") != "tool":
            break
        content = item.get("content")
        if isinstance(content, str) and len(content) <= VISIBLE_OUTPUT_BYTES:
            if status := SUCCESSFUL_BASH_RESULT.search(content):
                results.append(content[:status.start()].strip())
    if not results:
        return False

    for path in paths:
        try:
            resolved = path.resolve(strict=True)
            if path.is_symlink() or not resolved.is_relative_to(root):
                continue
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(os.open(resolved, flags), "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= VISIBLE_OUTPUT_BYTES:
                    continue
                raw = stream.read(VISIBLE_OUTPUT_BYTES + 1)
            if len(raw) > VISIBLE_OUTPUT_BYTES:
                continue
            text = raw.decode("utf-8").strip()
        except (OSError, RuntimeError, UnicodeError):
            continue
        if not text:
            continue
        if any(f"\n{text}\n" in f"\n{result}\n" for result in results):
            return True
        if path.suffix.lower() != ".json":
            continue
        try:
            expected = json.dumps(json.loads(text), sort_keys=True, allow_nan=False)
        except (ValueError, RecursionError):
            continue
        decoder = json.JSONDecoder()
        for result in results:
            for match in islice(re.finditer(r"(?m)^[ \t]*[\[{]", result), 8):
                try:
                    actual, _ = decoder.raw_decode(result, match.end() - 1)
                    if json.dumps(actual, sort_keys=True, allow_nan=False) == expected:
                        return True
                except (ValueError, RecursionError):
                    pass
    return False


def _facts(cfg, text):
    """Resolve bounded host facts independently of any requested or generated claims."""
    limit = cfg.get("tool_output_max_chars")
    if type(limit) is not int or limit < 1:
        return ()
    root, paths = _references(cfg, text)
    if any((size := _regular_size(root, path)) is not None and size > limit for path in paths):
        return ("referenced-file-over-tool-budget",)
    return ()


def _observation_root():
    return home() / "neural-transfer"


def _task(items):
    for item in reversed(items):
        if item.get("role") != "user":
            continue
        text = item.get("content")
        if isinstance(text, list):
            text = "".join(part.get("text") or "" for part in text if isinstance(part, dict)
                           and part.get("type") in ("input_text", "text"))
        if isinstance(text, str) and text:
            return text.rsplit("</context>", 1)[-1]
    return ""


def scope():
    return sha256(str(home().resolve()).encode("utf-8")).hexdigest()


def _available_executables(cfg, requested):
    """Resolve the same executable names in the login shell used by Freehand tools."""
    if not requested:
        return ()
    shell = shutil.which("bash") or shutil.which("sh")
    if not shell:
        return ()
    script = r"""for name do
    candidate=$(command -v "$name") || continue
    test -f "$candidate" && test -x "$candidate" && printf 'freehand-executable:%s\n' "$name"
done
exit 0
"""
    env = filter_env(dict(os.environ), cfg.get("shell_environment_policy"))
    try:
        result = subprocess.run([shell, "-lc", script, "freehand-prerequisites", *requested],
                                cwd=cfg.get("workdir") or None, env=env, capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return ()
    if result.returncode != 0:
        return ()
    prefix = "freehand-executable:"
    available = {line.removeprefix(prefix) for line in result.stdout.splitlines() if line.startswith(prefix)}
    return tuple(name for name in requested if name in available)


def _pinned_runtime(transfer):
    file = home() / PROFILE_NAME
    if file.is_symlink() or not hasattr(os, "getuid"):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(file, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            return None
        raw = stream.read(16385)
    if len(raw) > 16384:
        return None
    config = json.loads(raw)
    return config, transfer.RuntimeClient(config["origin"], config["model"], config["binding"])


def _profile(agent, transfer, task, facts, realm, engine=None):
    path = home() / PROFILE_NAME
    configured = path.exists() or path.is_symlink()
    try:
        pinned = _pinned_runtime(transfer) if configured else None
    except MISSING:
        return None
    if configured and pinned is None:
        return None
    if pinned is not None:
        config, client = pinned
    elif engine is not None:
        config, client = {"source": engine.source, "model": engine.model}, engine
    else:
        return None
    cfg = agent.cfg
    selected = cfg.get("api_base")
    source = urlsplit(selected or "")
    overrides = cfg.get("request_extra") or {}
    if (str(selected or "").rstrip("/") != config.get("source") or cfg.get("model") != config.get("model")
            or agent.provider.name != "openai-chat" or cfg.get("auth") != "none"
            or source.scheme != "http" or not source.port or source.hostname not in ("127.0.0.1", "localhost", "::1")
            or source.username is not None or source.password is not None or source.query or source.fragment
            or any(part.get("type") in ("image_url", "input_image", "image")
                   for item in agent.items if isinstance(item.get("content"), list)
                   for part in item["content"] if isinstance(part, dict))):
        return None
    info = client.capabilities()
    supported = info.get("request_options", ("temperature", "max_tokens", "max_completion_tokens", "stop", "stream"))
    if set(overrides) - set(supported):
        return None
    prerequisites = tuple(sorted({name for row in info["lessons"] if row["scope"] == realm
                                  for group in transfer.executable_groups(row) for name in group}))
    prerequisites = prerequisites[:transfer.MAX_EXECUTABLES]
    available = _available_executables(cfg, prerequisites)
    keys = transfer.features(task, facts=facts, available=available)
    if pinned is not None:
        eligible = [row for row in info["lessons"] if transfer.matches(row, realm, set(keys))]
        if not eligible:
            return None
        best = max(map(transfer.specificity, eligible))
        if sum(transfer.specificity(row) == best for row in eligible) != 1:
            return None
    if (getattr(agent, "tools", ()) and not info["tools"]
            or (cfg.get("context_window") or 0) > info["context"]
            or (cfg.get("max_output_tokens") or 0) > info.get("max_output_tokens", 8192)):
        return None
    return client, info, prerequisites, keys


@contextmanager
def turn(agent):
    """Observe each turn and connect to a compatible standalone engine when available."""
    if os.environ.get("FREEHAND_NEURAL_TRANSFER") == "off":
        yield
        return
    try:
        from neural_commits_bridge import transfer
        from neural_commits_bridge.protocol import BridgeError
    except ImportError:
        yield
        return

    cfg = agent.cfg
    model = str(cfg.get("model") or "unknown")
    provider = agent.provider.name
    try:
        from neural_commits_bridge import engine as engine_api
    except ImportError:
        engine_api = None
    engine = engine_api.discover(cfg.get("api_base"), model) if engine_api else None
    first_request = (getattr(agent, "_req", None) or 0) + 1
    realm = scope()
    task = _task(agent.items)
    start_turn = agent.meta["turn"]
    start_bash = agent.meta.get("bash_calls", 0)
    root, paths = _references(cfg, task)
    absent = _missing_references(root, paths)
    pending_turn = None
    creation_turn = None
    shown_turn = None
    failed_at = None
    succeeded_at = None
    facts = (*_facts(cfg, task), "turn-entry")
    keys = transfer.features(task, facts=facts)

    def decision_features(available=()):
        nonlocal pending_turn, creation_turn, shown_turn
        turn = agent.meta["turn"] - start_turn
        bash_calls = agent.meta.get("bash_calls", 0) - start_bash
        phase = ("turn-entry",) if turn <= 1 else ("later-decision",)
        if failed_at == agent.meta["turn"] - 1:
            phase += ("after-tool-failure",)
        if turn > 1 and bash_calls > 0:
            if turn == 2:
                phase += ("after-first-tool-result",)
            if creation_turn is None and any(not path.is_symlink() and _regular_size(root, path) is not None
                                             for path in absent):
                creation_turn = turn
            if creation_turn == turn:
                phase += ("referenced-file-created",)
            if (shown_turn is None and succeeded_at == agent.meta["turn"] - 1 and failed_at != succeeded_at
                    and _shown_file(root, absent, agent.items)):
                shown_turn = turn
            if shown_turn == turn:
                phase += ("referenced-file-output-shown",)
            if pending_turn is None and creation_turn is None and bash_calls > 1 and _missing_references(root, absent):
                pending_turn = turn
            if pending_turn == turn and creation_turn is None:
                phase += ("pending-referenced-file",)
        return transfer.features(task, facts=(*_facts(cfg, task), *phase), available=available)

    try:
        store = transfer.Observations(_observation_root())
    except (*MISSING, BridgeError):
        store = None

    outbox = None
    if engine_api is not None and store is not None:
        try:
            outbox = engine_api.RunOutbox(store)
            if engine is not None:
                outbox.flush(engine)
        except (*MISSING, BridgeError):
            pass

    def record(kind, status, revision=None, activation=None):
        nonlocal keys
        if kind == "decision" and selected is None:
            keys = decision_features()
        request = getattr(agent, "_req", None)
        data = {"kind": kind, "status": status, "session": agent.h.name, "turn": agent.meta["turn"],
                "request": request or 0, "provider": provider, "model": model, "scope": realm,
                "features": keys, "revision": revision}
        if activation is not None:
            data["activation"] = activation
        try:
            agent.journal("neural_transfer", observation=data)
        except OSError:
            pass
        if store is not None:
            try:
                store.record(data)
            except (*MISSING, BridgeError):
                # The host journal is also durable when a concurrent index write is unavailable.
                pass
        if kind == "outcome":
            last = request or 0
            envelope = dict(harness="freehand", scope=realm, session=agent.h.name, provider=provider,
                            model=model, turn=agent.meta["turn"], first_request=first_request if last >= first_request
                            else 0, last_request=last, outcome=status)
            try:
                if outbox is not None:
                    outbox.queue(cfg.get("api_base"), **envelope)
                    if engine is not None:
                        outbox.flush(engine)
                elif engine is not None:
                    engine.observe(**envelope)
            except (*MISSING, BridgeError):
                pass

    wired = {}
    try:
        selected = _profile(agent, transfer, task, facts, realm, engine)
    except (*MISSING, BridgeError):
        selected = None
    if selected is not None:
        client, info, prerequisites, keys = selected
        endpoint = client.origin + "/v1"

        def applicability():
            nonlocal keys
            keys = decision_features(_available_executables(cfg, prerequisites))
            return transfer.applicability(realm, keys)

        def fallback():
            if cfg["api_base"] == endpoint or agent.cfg is cfg:
                return False
            agent.cfg = cfg
            agent.transfer_origin = None
            agent.log("The native transfer runtime disconnected. Using the selected local provider.")
            return True

        def received(revision):
            if not transfer.is_id(revision):
                return
            details = next((row for row in info["lessons"] if row["revision"] == revision), {})
            position_edits = details.get("position_edits", ())
            if "phases" in details:
                value = details["phases"]
                phases = value if isinstance(value, list) else ()
                relevant = [phase for phase in phases if isinstance(phase, dict) and phase.get("feature") in keys]
                details = relevant[0] if len(relevant) == 1 else {}
            activation = None
            try:
                activation = transfer.activation_fields({key: details[key] for key in ("site", "width", "peaks")})
            except (KeyError, BridgeError):
                pass
            position_fields = getattr(transfer, "position_edit_fields", None)
            if activation is not None and position_fields is not None and isinstance(position_edits, (list, tuple)):
                edited = next((row for row in position_edits if isinstance(row, dict)
                               and row.get("feature") == details.get("feature")), None)
                if edited is not None:
                    try:
                        geometry = {key: edited[key] for key in ("count", "peaks")}
                        activation["position_edit"] = position_fields(geometry, activation["width"])
                    except (KeyError, BridgeError):
                        pass
            record("application", "applied", revision, activation)

        wired = {"transfer_origin": endpoint, "transfer_context": applicability,
                 "transfer_received": received, "transfer_fallback": fallback}
        size = cfg.get("context_window") or info["context"]
        limit = min(info.get("max_output_tokens", 512), max(1, size // 4))
        agent.cfg = {**cfg, "api_base": endpoint, "context_window": size,
                     "max_output_tokens": cfg.get("max_output_tokens") or limit}
    post_bash_hook = getattr(agent, "post_bash_hook", None)

    def observe_bash(command, exit_code, duration):
        nonlocal failed_at, succeeded_at
        if exit_code == 0:
            succeeded_at = agent.meta["turn"]
        else:
            failed_at = agent.meta["turn"]
        if post_bash_hook is not None:
            post_bash_hook(command, exit_code, duration)

    wired.update(transfer_record=record, post_bash_hook=observe_bash)
    before = {key: getattr(agent, key, None) for key in wired}
    for key, value in wired.items():
        setattr(agent, key, value)
    try:
        yield
    finally:
        if selected is not None:
            agent.cfg = cfg
        for key, value in before.items():
            setattr(agent, key, value)


def engine_status(config=None, *, history=False):
    if os.environ.get("FREEHAND_NEURAL_TRANSFER") == "off":
        return {"state": "disabled"}
    try:
        from neural_commits_bridge.engine import discover
        from neural_commits_bridge.protocol import BridgeError
    except ImportError:
        return {"state": "bridge_unavailable"}
    if config is None:
        from freehand.session import new_config
        config = new_config(Path.cwd(), interactive=True)
    try:
        engine = discover(config.get("api_base"), config.get("model"))
        if engine is not None:
            info = engine.capabilities()
            result = {"state": "available", "model": engine.model, "binding": engine.binding,
                      "context": info["context"], "approved": info["approved"],
                      "automatic_verification": info.get("automatic_verification") is True}
            if info.get("qualification_trial") is True:
                return {**result, "state": "trial", "approved": 0}
            if history:
                try:
                    result["verification"] = engine.history(scope())
                except (*MISSING, BridgeError):
                    pass
            return result
    except (*MISSING, BridgeError):
        pass
    return {"state": "observing"}


def inspect(*, session_id=None, config=None):
    try:
        from neural_commits_bridge import transfer
        from neural_commits_bridge.protocol import BridgeError
    except ImportError:
        return {"protocol": None, "scope": scope(), "engine": {"state": "bridge_unavailable"}, "runs": []}
    try:
        observations = transfer.Observations(_observation_root(), create=False)
        rows = observations.recent(session=session_id, limit=20)
    except (*MISSING, BridgeError):
        rows = []
    return {"protocol": transfer.PROTOCOL, "scope": scope(), "engine": engine_status(config, history=True),
            "runs": [{key: value for key, value in row.items() if key != "features"} for row in rows]}


def decision(session_id, request):
    """Read an observed decision through the local trusted verifier API."""
    from neural_commits_bridge import transfer
    from neural_commits_bridge.protocol import require

    from freehand.runtime import calltrace

    require(type(request) is int and 0 < request < 2**31, "invalid request reference")
    require(isinstance(session_id, str) and transfer.SESSION.fullmatch(session_id), "invalid session reference")
    observations = transfer.Observations(_observation_root(), create=False)
    row = observations.decision(session_id, request)
    require(row is not None, "no matching host decision", 404)
    path = calltrace.trace_dir(home() / "sessions" / session_id)
    require(not any(file.is_symlink() for file in (path, path / "blobs.jsonl", path / "requests.jsonl")),
            "invalid decision trace")
    reader = calltrace.Reader(path)
    require(request in reader.requests and reader.check(request), "saved decision cannot be verified", 409)
    return {"observation": row, "request": reader.body(request), "output": reader.output(request)}
