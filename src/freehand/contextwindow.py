"""The context window a local Ollama model runs with, for the footer's bar and the browser's.

Model metadata does not know local models, and what Ollama allocates (num_ctx, OLLAMA_CONTEXT_LENGTH, or what fits)
is usually far below the model's own limit, so the loaded model's context_length is asked for. The answer is shown
to the person only: the model's status line keeps the configured context_window."""

from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from typing import Any

REFRESH_S = 15.0                 # Ollama may reload the model with another size between turns
TIMEOUT_S = 1.5

_known: dict[tuple[str, str], tuple[int | None, float]] = {}   # (server, model) -> (tokens, when asked)
_loaded: dict[tuple[str, str], int] = {}   # (server root, model) -> context it was last seen loaded with
_asking: set[tuple[str, str]] = set()
_lock = threading.Lock()


def _call(url: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tagged(model: str) -> str:
    return model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"


def loaded_window(api_base: str, model: str) -> int | None:
    """Tokens of context the Ollama server behind *api_base* (its OpenAI-compatible /v1 URL) runs *model* with: the
    loaded model's context_length, else the size it was last seen loaded with (a broker may unload it between turns
    and reload it with the size the hardware holds). None when it has not been seen loaded."""
    root = re.sub(r"/v1/?$", "", api_base.rstrip("/"))
    want = tagged(model)
    try:
        for m in _call(root + "/api/ps").get("models") or []:
            names = (tagged(str(m.get("name") or "")), tagged(str(m.get("model") or "")))
            if want in names and m.get("context_length"):
                with _lock:
                    _loaded[(root, want)] = int(m["context_length"])
                return int(m["context_length"])
    except (OSError, ValueError):
        pass
    with _lock:
        return _loaded.get((root, want))


def ollama_window(api_base: str, model: str) -> int | None:
    """Tokens of context *model* has on the Ollama server behind *api_base*, for display: the size it runs the model
    with (see loaded_window), else the model's num_ctx parameter, else the model's own limit."""
    seen = loaded_window(api_base, model)
    if seen:
        return seen
    root = re.sub(r"/v1/?$", "", api_base.rstrip("/"))
    try:
        shown = _call(root + "/api/show", {"model": model})
    except (OSError, ValueError):
        return None
    found = re.search(r"^num_ctx\s+(\d+)", str(shown.get("parameters") or ""), re.M)
    if found:
        return int(found.group(1))
    limits = [int(v) for k, v in (shown.get("model_info") or {}).items()
              if k.endswith(".context_length") and isinstance(v, int)]
    return limits[0] if limits else None


def window(cfg: dict[str, Any]) -> int | None:
    """The context window to show for *cfg*: its context_window, or for local Ollama the size last learned (asked
    again in the background when older than REFRESH_S, so drawing never waits on the server)."""
    if cfg.get("context_window"):
        return int(cfg["context_window"])
    from freehand import session
    if not session.uses_ollama(cfg) or not cfg.get("model"):
        return None
    key = (str(cfg.get("api_base") or ""), str(cfg["model"]))
    with _lock:
        tokens, when = _known.get(key, (None, 0.0))
        if time.time() - when > REFRESH_S and key not in _asking:
            _asking.add(key)
            threading.Thread(target=_learn, args=key, daemon=True).start()
    return tokens


def runtime(cfg: dict[str, Any]) -> int | None:
    """The context window to plan the conversation against: its context_window, or for local Ollama the size the
    server actually runs the model with (never the model's own limit, which would let the server silently drop the
    start of the prompt). Asks the server when the learned size is older than REFRESH_S; None if unknown."""
    if cfg.get("context_window"):
        return int(cfg["context_window"])
    from freehand import session
    if not session.uses_ollama(cfg) or not cfg.get("model"):
        return None
    api_base, model = str(cfg.get("api_base") or ""), str(cfg["model"])
    try:
        return loaded_window(api_base, model)
    except Exception:  # noqa: BLE001  an odd answer from the server means no known window
        return None


def _learn(api_base: str, model: str) -> None:
    tokens = None
    try:
        tokens = ollama_window(api_base, model)
    except Exception:  # noqa: BLE001  an odd answer from the server leaves the bar as it was
        pass
    finally:
        with _lock:
            old = _known.get((api_base, model), (None, 0.0))[0]
            _known[(api_base, model)] = (tokens if tokens else old, time.time())
            _asking.discard((api_base, model))
