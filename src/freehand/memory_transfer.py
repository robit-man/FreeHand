"""Capture ordinary local evidence and bind approved native inference to a turn."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
from urllib.parse import urlsplit

from freehand.runtime.auth import home

PROFILE_NAME = "neural-transfer.json"
MISSING = (OSError, ValueError, KeyError, TypeError, sqlite3.Error)


FILE_REFERENCE = re.compile(r"(?<![\w:/~-])[\w-][\w./-]{0,240}\.[A-Za-z0-9]{1,12}(?![\w/])")


def _facts(cfg, text):
    """Resolve bounded host facts independently of any requested or generated claims."""
    directory = cfg.get("workdir")
    limit = cfg.get("tool_output_max_chars")
    if not isinstance(directory, str) or type(limit) is not int or limit < 1:
        return ()
    try:
        root = Path(directory).resolve(strict=True)
    except (OSError, RuntimeError):
        return ()
    for name in list(dict.fromkeys(FILE_REFERENCE.findall(text[:32768])))[:24]:
        try:
            path = (root / name).resolve(strict=True)
            if not path.is_relative_to(root):
                continue
            info = path.stat()
            if stat.S_ISREG(info.st_mode) and info.st_size > limit:
                return ("referenced-file-over-tool-budget",)
        except (OSError, RuntimeError):
            continue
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


def _profile(agent, transfer, keys, realm):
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
    cfg = agent.cfg
    selected = cfg.get("api_base")
    source = urlsplit(selected or "")
    overrides = cfg.get("request_extra") or {}
    if (selected != config.get("source") or cfg.get("model") != config.get("model")
            or agent.provider.name != "openai-chat" or cfg.get("auth") != "none"
            or source.scheme != "http" or not source.port or source.hostname not in ("127.0.0.1", "localhost", "::1")
            or source.username is not None or source.password is not None or source.query or source.fragment
            or set(overrides) - {"temperature", "max_tokens", "max_completion_tokens", "stop", "stream"}
            or any(part.get("type") in ("image_url", "input_image", "image")
                   for item in agent.items if isinstance(item.get("content"), list)
                   for part in item["content"] if isinstance(part, dict))):
        return None
    client = transfer.RuntimeClient(config["origin"], config["model"], config["binding"])
    info = client.capabilities()
    eligible = [row for row in info["lessons"] if transfer.matches(row, realm, set(keys))]
    if not eligible:
        return None
    best = max(len(row["requires"]) for row in eligible)
    if sum(len(row["requires"]) == best for row in eligible) != 1:
        return None
    if (getattr(agent, "tools", ()) and not info["tools"]
            or (cfg.get("context_window") or 0) > info["context"]
            or (cfg.get("max_output_tokens") or 0) > 8192):
        return None
    return client, info


@contextmanager
def turn(agent):
    """Use local passive capture, with inference attachment limited to a pinned compatible runtime."""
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
    realm = scope()
    task = _task(agent.items)
    keys = transfer.features(task, facts=_facts(cfg, task))
    try:
        store = transfer.Observations(_observation_root())
    except (*MISSING, BridgeError):
        store = None

    def record(kind, status, revision=None, activation=None):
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

    wired = {}
    try:
        selected = _profile(agent, transfer, keys, realm)
    except (*MISSING, BridgeError, AttributeError):
        selected = None
    if selected is not None:
        client, info = selected
        endpoint = client.origin + "/v1"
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
            activation = None
            try:
                activation = transfer.activation_fields({key: details[key] for key in ("site", "width", "peaks")})
            except (KeyError, BridgeError):
                pass
            record("application", "applied", revision, activation)

        wired = {"transfer_origin": endpoint, "transfer_context": transfer.applicability(realm, keys),
                 "transfer_received": received, "transfer_fallback": fallback}
        agent.cfg = {**cfg, "api_base": endpoint, "context_window": cfg.get("context_window") or info["context"],
                     "max_output_tokens": cfg.get("max_output_tokens") or 512}
    wired["transfer_record"] = record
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


def inspect(*, session_id=None):
    try:
        from neural_commits_bridge import transfer
        from neural_commits_bridge.protocol import BridgeError
    except ImportError:
        return {"protocol": None, "scope": scope(), "runs": []}
    try:
        observations = transfer.Observations(_observation_root(), create=False)
        rows = observations.recent(session=session_id, limit=20)
    except (*MISSING, BridgeError):
        rows = []
    return {"protocol": transfer.PROTOCOL, "scope": scope(),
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
