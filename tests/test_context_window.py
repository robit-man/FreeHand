"""Context window: from the model list (cached) or the built-in table, in the status line and bar; overflow."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler

import pytest

from fakes import FakeAuth, FakeResponses, call, developer_texts, say, load_runtime, make_session, send_json, transcript
from freehand import session, ui
from test_runtime import serve


def test_the_model_sees_the_window_in_its_status_line(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, context_window=500000)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    status = [t for t in developer_texts(transcript(h)) if "[harness] turn 1" in t][0]
    assert "context 1,000 / 500,000 tokens" in status


def test_benchmark_sessions_without_a_window_keep_the_old_status_line(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    status = [t for t in developer_texts(transcript(h)) if "[harness] turn 1" in t][0]
    assert "context 1,000 tokens |" in status


def test_new_sessions_take_the_window_from_the_cache_then_the_table(tmp_path, monkeypatch):
    d = session.create(tmp_path, interactive=True, overrides={"model": "gpt-6-astra"})
    assert json.loads((d / "config.json").read_text())["context_window"] == 272000
    fake = FakeAuth()
    try:
        session.refresh_models("t", fake.url + "/v1")           # the fake lists gpt-6.1-sol without a window
    finally:
        fake.close()
    cache = json.loads((session.auth.home() / "models.json").read_text())
    assert "gpt-6.1-sol" in cache["models"] and cache["fetched"] > 0
    cache["models"]["gpt-6.1-sol"]["context_window"] = 123456
    (session.auth.home() / "models.json").write_text(json.dumps(cache))
    d2 = session.create(tmp_path, interactive=True, overrides={"model": "gpt-6.1-sol"})
    assert json.loads((d2 / "config.json").read_text())["context_window"] == 123456
    assert session.context_window("unknown-model") is None


def test_an_overflow_ends_the_turn_as_context_full(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            send_json(self, 400, {"error": {"code": "context_length_exceeded", "type": "invalid_request_error",
                                            "message": "Your input exceeds the context window of this model."}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, context_window=272000)
        agent = load_runtime(h).Agent(h)
        agent.start()
        status, summary = agent.submit("hello")
    finally:
        server.shutdown()
        server.server_close()
    assert status == "context_full" and "272,000" in summary


FM_OVERFLOW = {"error": {"message": "The session's transcript exceeded the model's context size.",
                         "type": "server_error", "code": "500"}}


@pytest.mark.parametrize("stream", [True, False])
def test_apple_fm_overflow_is_context_full_and_not_retried(tmp_path, stream):
    # `fm serve` reports overflow as a server error: in-stream after HTTP 200, or HTTP 500 without streaming.
    # Each retry would resend the whole conversation against Apple's daily PCC quota.
    posts = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            posts.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            if not stream:
                return send_json(self, 500, FM_OVERFLOW)
            data = (b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n'
                    b"event: error\ndata: " + json.dumps(FM_OVERFLOW).encode() + b"\n\n")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, provider="openai-chat", model="pcc", auth="none", stream=stream,
                         context_window=32768)
        agent = load_runtime(h).Agent(h)
        agent.start()
        status, summary = agent.submit("hello")
    finally:
        server.shutdown()
        server.server_close()
    assert status == "context_full" and "32,768" in summary
    assert len(posts) == 1


def test_status_bar_shows_used_over_window(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1", context_window=500000, model="gpt-6.1-sol")
    agent = load_runtime(h).Agent(h)
    agent.start()
    agent.meta["last_context_tokens"] = 450000
    assert "context 450.0K/500.0K (90%)" in ui.status_text(agent)


def test_every_current_claude_model_through_a_gateway_has_its_window():
    # a model without a window has no context meter, and the model is never told how full its context is
    for name in ("claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-8", "claude-haiku-5-5"):
        assert session.context_window(f"gw-anthropic-{name}") == 1000000, name
    assert session.context_window("gw-anthropic-claude-haiku-4-5") == 200000


def test_every_claude_or_gpt_model_with_a_window_has_a_price():
    # The two tables are kept by hand; a model in one and not the other showed no cost (sonnet-4-6 did)
    from freehand.runtime import agent
    missing = [m for m in session.CONTEXT_WINDOWS if m.startswith(("claude-", "gpt-")) and m not in agent.PRICING]
    assert not missing, missing


def ollama(ps, show):
    """A local Ollama answering /api/ps and /api/show with *ps* and *show*."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            send_json(self, 200, ps)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            send_json(self, 200, show)

        def log_message(self, *a):
            pass
    return serve(Handler)


def test_an_ollama_models_window_is_what_the_server_loaded_it_with_then_its_parameter_then_its_limit():
    from freehand import contextwindow
    show = {"parameters": "temperature 0.7", "model_info": {"qwen4.context_length": 1048576}}
    loaded = {"models": [{"name": "robit/qwen4:latest", "model": "robit/qwen4:latest", "context_length": 155648}]}
    for ps, shown, want in ((loaded, show, 155648), ({"models": []}, show, 1048576),
                            ({"models": []}, {**show, "parameters": "num_ctx 32768\ntop_k 20"}, 32768),
                            ({"models": []}, {}, None)):
        srv, url = ollama(ps, shown)
        try:
            assert contextwindow.ollama_window(url + "/v1", "robit/qwen4") == want
        finally:
            srv.shutdown()


def test_the_footer_bar_says_how_full_the_context_is_and_how_big_it_is(monkeypatch):
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.input import create_pipe_input
    from freehand import contextwindow, style, tui
    from repl_driver import wait_until
    from test_tui_fixes import DARK, Sized, host, plain
    assert [tui.window_text(n) for n in (131072, 155648, 200000, 1048576, 900)] == ["128K", "152K", "200K", "1M", "900"]
    srv, url = ollama({"models": [{"name": "m:latest", "context_length": 131072}]}, {})
    try:
        monkeypatch.setitem(session.SERVICES["ollama"], "api_base", url + "/v1")
        cfg = {"provider": "openai-chat", "api_base": url + "/v1", "model": "m"}
        assert contextwindow.window(cfg) is None                            # asked in the background: never waits
        wait_until(lambda: contextwindow.window(cfg) == 131072, what="the loaded window")
        agent = type("A", (), {"cfg": cfg, "meta": {"last_context_tokens": 52429}})()
        assert ui.context_share(agent) == pytest.approx(0.4, abs=0.001)
        agent.meta["last_context_tokens"] = 0
        assert ui.context_share(agent) == 0                                 # an empty bar before the first request
    finally:
        srv.shutdown()
    area = tui.InputArea(host(footer_parts=lambda: ("m · high", 0.4, ""), context_window=lambda: 131072),
                         commands={}, files=None, history=InMemoryHistory(), style=style.pt_style(DARK),
                         input=create_pipe_input().__enter__(), output=Sized(120))
    row = plain(area._footer())
    assert row.startswith("  m · high") and row.rstrip().endswith("40% of 128K tokens") and "context " in row
    assert len(row) == 120                                                  # the bar ends at the right edge

def test_an_ollama_model_unloaded_between_turns_keeps_the_size_it_was_loaded_with():
    from freehand import contextwindow
    show = {"parameters": "", "model_info": {"qwen4.context_length": 1048576}}
    loaded = {"models": [{"name": "robit/qwen4:latest", "model": "robit/qwen4:latest", "context_length": 401408}]}
    state = {"ps": loaded}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            send_json(self, 200, state["ps"])

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            send_json(self, 200, show)

        def log_message(self, *a):
            pass
    srv, url = serve(Handler)
    try:
        assert contextwindow.ollama_window(url + "/v1", "robit/qwen4") == 401408
        state["ps"] = {"models": []}       # a broker unloaded it: not the model's 1M limit
        assert contextwindow.ollama_window(url + "/v1", "robit/qwen4") == 401408
    finally:
        srv.shutdown()


def test_planning_never_uses_an_ollama_models_own_limit():
    from freehand import contextwindow
    show = {"parameters": "", "model_info": {"qwen4.context_length": 1048576}}
    srv, url = ollama({"models": []}, show)
    try:
        assert contextwindow.loaded_window(url + "/v1", "robit/qwen4") is None
        assert contextwindow.ollama_window(url + "/v1", "robit/qwen4") == 1048576   # shown to the person only
    finally:
        srv.shutdown()


def test_local_ollama_compacts_before_the_window_the_server_runs(monkeypatch):
    from freehand import contextwindow
    from freehand.runtime import compaction
    cfg = {"provider": "openai-chat", "model": "robit/qwen4"}
    resolved = {**compaction.DEFAULTS, "threshold_tokens": None}
    monkeypatch.setattr(contextwindow, "runtime", lambda c: None)
    assert compaction.threshold(cfg, resolved) is None              # unknown window: no guess
    monkeypatch.setattr(contextwindow, "runtime", lambda c: 401408)
    assert compaction.threshold(cfg, resolved) == 401408 - compaction.DEFAULTS["reserve_tokens"]
    assert compaction.threshold({**cfg, "context_window": 200000}, resolved) == 200000 - 16384
