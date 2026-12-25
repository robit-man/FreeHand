"""Composer intent is explicit: steer now or wait for a separate turn, with the keys beside the input."""
from __future__ import annotations

import json

import pytest

import browser_ui as ui
import test_web_timeline as timeline
from freehand import session

page = timeline.page


def test_enter_steers_and_modified_enter_queues_without_breaking_ime_or_newlines(page):
    page.eval("window.intents = []; window.originalSend = send; send = mode => intents.push(mode)")
    page.eval("$('input').focus()")
    ui.key(page, "Enter")
    ui.key(page, "Enter", modifiers=4)
    ui.key(page, "Enter", modifiers=2)
    assert page.eval("intents") == ["steer", "queue", "queue"]
    page.eval("$('input').dispatchEvent(new KeyboardEvent('keydown', "
              "{key:'Enter',isComposing:true,bubbles:true,cancelable:true}))")
    ui.key(page, "Enter", modifiers=8)
    assert page.eval("intents.length") == 3
    assert "\n" in page.eval("$('input').value")
    page.eval("send = originalSend")


def test_busy_composer_explains_both_intents_and_the_transport_fallback(page):
    page.eval("setState({busy:true,steer:true,project:null}); hint()")
    assert "Enter steers" in page.eval("$('hint').textContent")
    assert "Enter queues" in page.eval("$('hint').textContent")
    page.eval("setState({busy:true,steer:false,project:null}); hint()")
    assert "next step" in page.eval("$('hint').textContent")
    assert "Enter queues" in page.eval("$('hint').textContent")
    page.eval("setState(null)")


def test_new_conversation_uses_the_yellow_snake_and_tagline(page):
    assert page.eval("document.documentElement.dataset.theme") == "dark"
    page.eval("view.overview.ready = true; log.replaceChildren(welcome())")
    page.wait_for("log.querySelector('.welcome-brand img').naturalWidth > 0")
    assert page.eval("log.querySelector('.welcome-name').getAttribute('aria-label')") == "Freehand Local"
    assert page.eval("log.querySelector('.welcome-name .brand-local').textContent") == "LOCAL"
    assert page.eval("getComputedStyle(log.querySelector('.brand-local')).transform") != "none"
    assert page.eval("log.querySelector('.welcome-tagline').textContent") == "DONT TREAD ON ME OR MY MODELS"
    assert page.eval("getComputedStyle(log.querySelector('.welcome-tagline')).color") == "rgb(234, 185, 40)"
    assert page.eval("""(() => {
      const art = log.querySelector('.welcome-brand img'), c = document.createElement('canvas');
      c.width = c.height = 64;
      const ctx = c.getContext('2d');
      ctx.drawImage(art, 0, 0, 64, 64);
      const rgba = ctx.getImageData(0, 0, 64, 64).data;
      return rgba[3] === 0 && rgba.some((v, i) => i % 4 === 3 && v === 255 &&
        rgba[i - 3] === 234 && rgba[i - 2] === 185 && rgba[i - 1] === 40);
    })()""")
    ui.review_screenshots(page, "welcome-composer")


def test_a_new_session_reveals_the_snake_then_the_tagline_and_respects_reduced_motion(page):
    page.call("Emulation.setEmulatedMedia",
              {"features": [{"name": "prefers-reduced-motion", "value": "no-preference"}]})
    page.eval("Object.defineProperty(navigator, 'webdriver', {get: () => false}); "
              "log.replaceChildren(welcome())")
    assert page.eval("getComputedStyle(log.querySelector('.welcome-brand')).animationName") == "brand-wipe"
    assert page.eval("getComputedStyle(log.querySelector('.welcome-tagline')).animationDelay") == "0.28s"
    assert page.eval("getComputedStyle(log.querySelector('.brand-local')).animationName") == "brand-stamp"
    page.wait_for("getComputedStyle(log.querySelector('.welcome-tagline')).opacity === '1'")
    page.eval("log.replaceChildren(welcome(true))")
    assert page.eval("getComputedStyle(log.querySelector('.welcome-brand')).animationName") == "none"
    page.call("Emulation.setEmulatedMedia", {"features": [{"name": "prefers-reduced-motion", "value": "reduce"}]})
    page.eval("log.replaceChildren(welcome())")
    assert page.eval("getComputedStyle(log.querySelector('.welcome-brand')).animationName") == "none"
    assert not page.exceptions


def test_neural_commits_drawer_refreshes_claims_and_shows_signed_overlay_deltas(page, monkeypatch):
    from freehand import memory_activity, memory_native, memory_overlay

    old = {"scope": "lab/gain", "value": "42 percent", "status": "reported", "source": "fixture",
           "evidence_digest": "sha256:fixture"}
    current = {**old, "value": "61 percent", "status": "verified"}
    revision = {"id": "sha256:revision", "staged_at": 0, "parent": "sha256:parent", "claim": current, "before": old,
                "active": True, "approved": True, "epoch": 3}
    monkeypatch.setattr(memory_native, "catalog", lambda scope: {
        "binding": {"model": "local", "digest": "sha256:model"},
        "more": False, "revisions": [revision] if not scope or scope == old["scope"] else [],
    })
    monkeypatch.setattr(memory_overlay, "snapshot", lambda: {
        "head": "sha256:native", "epoch": 2, "ref": "main", "before": "sha256:previous", "transition": "previous ref",
        "sites": [{"id": "s0", "module": "layer.0", "changed": 1, "outputs": 3, "tensors": {"c": {}},
                   "rows": [{"output": 2, "weight_l2": 0.125, "bias_delta": -0.25}]}],
    })
    monkeypatch.setattr(memory_activity, "recent", lambda: [
        {"session": "observed", "model": "local", "provider": "openai-chat", "observed_at": 1750000000,
         "status": "replied", "start_turn": 0, "turn": 2, "elapsed_s": 0.5},
    ])
    page.eval("memoryCommand('/memory')")
    page.wait_for("Boolean(document.querySelector('.memory-deltas meter'))")
    page.wait_for("Boolean(document.querySelector('.memory-run'))")
    assert "replied · turns 1–2" in page.eval("document.querySelector('.memory-run').textContent")
    assert "Capabilities" in page.eval("$('drawer-body').textContent")
    assert "Scoped recall" in page.eval("document.querySelector('.memory-capabilities').textContent")
    assert page.eval("document.querySelector('.memory-value').textContent") == "42 percent → 61 percent"
    assert page.eval("document.querySelector('.memory-deltas tbody tr').lastChild.textContent") == "-0.25"
    current["value"] = "63 percent"
    page.wait_for("document.querySelector('.memory-value b').textContent === '63 percent'")
    page.eval("document.querySelector('.memory-filter input').value = 'lab/other'; "
              "document.querySelector('.memory-filter').requestSubmit()")
    page.wait_for("!document.querySelector('.memory-revision')")
    assert not page.exceptions


def test_neural_commits_drawer_discovers_a_local_benchmark_and_shows_the_results(page):
    from freehand.memory_benchmarks import SCHEMA
    from freehand.runtime.auth import home

    report = {
        "schema": SCHEMA, "title": "Intent benchmark", "model": "Lab Q4", "scope": "intent-routing",
        "revision": "sha256:" + "a" * 64, "finished_at": 1750000000000, "cold_cache": True, "processes": 3,
        "runs": [{"label": "Run 1", "frozen": 8, "active": 12, "total": 16}],
        "breakdown": [{"label": "Refund", "frozen": 6, "active": 4, "total": 8}],
        "outputs": [{"label": "Refund", "weight_l2": 0.25, "bias_delta": -0.125}],
        "rollback": [{"label": "Rollback", "frozen": 8, "active": 8, "total": 16, "exact": True}],
    }
    root = home() / "neural-benchmarks"
    root.mkdir()
    page.eval("document.getElementById('memory-panel').click()")
    page.wait_for("view.drawer === 'memory'")
    assert not page.eval("Boolean(document.querySelector('.memory-benchmark'))")
    (root / "2025-intents.json").write_text(json.dumps(report), encoding="utf-8")
    (root / "2025-bad.json").write_text(json.dumps({**report, "runs": [dict(report["runs"][0], active=20)]}),
                                       encoding="utf-8")
    page.wait_for("Boolean(document.querySelector('.memory-benchmark'))")
    assert page.eval("document.querySelector('.memory-benchmark h4').textContent") == "Intent benchmark"
    assert page.eval("[...document.querySelectorAll('.memory-benchmark-bar strong')].map(x => x.textContent)") == [
        "50.0%", "75.0%",
    ]
    assert "KV cleared before each query" in page.eval("document.querySelector('.memory-benchmark').textContent")
    assert "8/16 · exact match" in page.eval("document.querySelector('.memory-benchmark-checks').textContent")
    page.eval("document.querySelector('.memory-benchmark-details summary').click()")
    gain = page.eval("document.querySelector('.memory-benchmark-details[open] td.memory-negative').textContent")
    assert gain == "-25.0 pp"
    page.eval("[...document.querySelectorAll('.memory-benchmark-details summary')][1].click()")
    assert "-0.125" in page.eval("[...document.querySelectorAll('.memory-benchmark-details[open]')][1].textContent")
    assert page.eval("document.querySelector('.memory-benchmarks > p').textContent") == "1 unreadable benchmark report."
    assert not page.exceptions


def test_neural_commits_drawer_shows_independent_transfer_results(page, monkeypatch):
    from freehand import memory_transfer

    receipt = {"reason": "decisive_regression", "scheduled": 5, "rows": [
        {"frozen": {"correct": True, "tool_calls": 4, "elapsed_s": 10},
         "text": {"correct": True, "tool_calls": 3, "elapsed_s": 7},
         "native": {"correct": False, "tool_calls": 2, "elapsed_s": 6}},
    ]}
    verification = [{"session": "reviewed-session", "status": "rejected", "revision": "a" * 64, "receipt": receipt}]
    application = {"session": "applied-session", "kind": "application", "model": "Local model", "turn": 1,
                   "revision": "b" * 64, "activation": {"site": "gguf.l_last.20", "width": 2048,
                   "peaks": [{"channel": 66, "delta": -0.125}]}}
    monkeypatch.setattr(memory_transfer, "inspect", lambda **kwargs: {
        "runs": [application], "engine": {
            "state": "available", "model": "Local model", "context": 262144, "approved": 1,
            "automatic_verification": True, "verification": verification,
        },
    })
    page.eval("document.getElementById('memory-panel').click()")
    page.wait_for("document.querySelector('.memory-run details summary')?.textContent === '1 of 5 cold cases evaluated'")
    assert "Revision rejected" in page.eval("document.querySelector('.memory-run').textContent")
    assert "Decisive regression" in page.eval("document.querySelector('.memory-run').textContent")
    assert page.eval("[...document.querySelector('.memory-run').querySelectorAll('tbody tr')].map(r => r.textContent)") == [
        "Frozen1/1410", "Text1/137", "Native0/126",
    ]
    assert page.eval("document.querySelector('.memory-run meter').value") == 0.125
    assert not page.exceptions


def test_model_setup_offers_three_presets_and_a_picker_with_every_provider(page):
    page.set_viewport(1280, 900)
    page.eval("view.overview.ready = false; log.replaceChildren(welcome())")
    assert page.eval("[...log.querySelectorAll('.setup-tile')].map(t => t.dataset.service)") == [
        "ollama", "vllm", "openrouter", "more",
    ]
    assert page.eval("log.querySelector('.setup-tile[data-service=more] b').textContent") == "Connect to others"
    positions = "[...log.querySelectorAll('.setup-tile')].map(t => [t.offsetLeft, t.offsetTop])"
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = page.eval(positions)
    assert x0 == x2 < x1 == x3 and y0 == y1 < y2 == y3
    page.set_viewport(390, 844)
    mobile = page.eval(positions)
    assert len({x for x, _ in mobile}) == 1 and len({y for _, y in mobile}) == 4
    page.set_viewport(1280, 900)
    for service, endpoint in (("ollama", "http://localhost:11434/v1"), ("vllm", "http://localhost:8000/v1")):
        page.eval(f"document.querySelector('button.setup-tile[data-service={service}]').click()")
        page.wait_for(f"document.querySelector('#dialog input[aria-label=Address]')?.value === {json.dumps(endpoint)}")
        page.eval("dialog.close()")
    page.eval("document.querySelector('button.setup-tile[data-service=openrouter]').click()")
    page.wait_for("Boolean(document.querySelector('#dialog input[aria-label=\"API key\"]'))")
    assert page.eval("api('/api/workbench/connections').then(d => "
                     "d.presets.find(p => p.id === 'openrouter').config.model)") == "qwen/qwen3-coder"
    page.eval("dialog.close()")
    page.eval("document.querySelector('button.setup-tile[data-service=more]').click()")
    page.wait_for("Boolean(document.querySelector('#dialog .service-grid'))")
    services = page.eval("[...document.querySelectorAll('#dialog .service-tile')].map(t => t.dataset.service)")
    assert services[:3] == ["ollama", "vllm", "openrouter"]
    assert sorted(services) == page.eval("api('/api/workbench/connections').then(d => d.presets.map(p => p.id).sort())")
    page.eval("dialog.close()")
    assert not page.exceptions


def test_a_steer_receipt_does_not_remove_an_earlier_queued_followup(page):
    page.eval("view.waiting = ['later', 'now'].map(text => {"
              "const n=el('div','note queued',text); n.dataset.text=text; log.append(n); return n;})")
    page.eval("showEvent({type:'user',text:'now',queued:true})")
    assert page.eval("view.waiting.map(n => n.dataset.text)") == ["later"]
    assert page.eval("view.waiting[0].isConnected")


def test_a_queued_note_survives_the_current_turn_and_is_removed_when_its_own_turn_starts(page):
    page.eval("const n=el('div','note queued','later'); n.dataset.text='later'; n.dataset.mode='queue';"
              "log.append(n); view.waiting=[n]")
    page.eval("showEvent({type:'turn_end',status:'replied'})")
    assert page.eval("view.waiting.length === 1 && view.waiting[0].isConnected")
    page.eval("showEvent({type:'user',text:'later',n:1})")
    assert page.eval("view.waiting.length") == 0


def test_failed_turn_returns_queued_text_and_images_to_the_composer(page):
    page.eval("showEvent({type:'returned',texts:['later'],images:[{name:'shot.png',data:'aGVsbG8='}]})")
    assert page.eval("$('input').value") == "later"
    assert page.eval("view.images[0].data") == "aGVsbG8="
    assert page.eval("document.querySelector('#thumbs img').src.startsWith('data:image/')")
    assert "back in the input" in page.eval("$('notice').textContent")


@pytest.mark.parametrize("busy", [False, True])
def test_old_backend_cannot_silently_turn_queue_into_steer(page, busy, tmp_path):
    session.set_trust(tmp_path, True)
    page.eval("api('/api/sessions', {}).then(made => openSession(made.id)).then(() => true)")
    page.eval("delete view.overview.message_modes; "
              f"setState({{...view.state,busy:{str(busy).lower()}}}); "
              "input.value='wait until the turn ends'; "
              "view.images=[{name:'shot.png',data:'aGVsbG8=',url:'data:image/png;base64,aGVsbG8='}]; "
              "view.files=[{name:'notes.txt',path:'/tmp/notes.txt'}]; drawThumbs(); "
              "window.sentRequests=[]; window.composerApi=api; "
              "api=async (path, body) => { if (!path.endsWith('/message')) return composerApi(path, body); "
              "sentRequests.push({path,body}); return {result:'queued'}; }")
    try:
        page.eval("send('queue').then(() => true)")
        assert page.eval("sentRequests") == []
        assert page.eval("input.value") == "wait until the turn ends"
        assert page.eval("view.images.length === 1 && view.files.length === 1 && !view.sending")
        assert "message has not been sent" in page.eval("$('notice').textContent")
        assert "restart the local service" in page.eval("$('notice').textContent")
    finally:
        page.eval("api=composerApi")


@pytest.mark.parametrize("mode,supported", [("steer", True), ("queue", True), ("steer", False)])
def test_composer_sends_explicit_intent_and_keeps_old_backend_steering(page, mode, supported, tmp_path):
    session.set_trust(tmp_path, True)
    page.eval("api('/api/sessions', {}).then(made => openSession(made.id)).then(() => true)")
    page.eval("setState({...view.state,busy:true}); "
              "input.value='follow up'; window.sentRequests=[]; window.composerApi=api; "
              "api=async (path, body) => { if (!path.endsWith('/message')) return composerApi(path, body); "
              "sentRequests.push({path,body}); showEvent({type:'queue_changed',state:{...view.state,"
              "queued_messages:[{id:'q1',text:body.text,mode:body.mode,images:[]}]}}); return {result:'queued'}; }")
    if not supported:
        page.eval("delete view.overview.message_modes")
    try:
        page.eval(f"send('{mode}').then(() => true)")
        assert page.eval("sentRequests.length") == 1
        assert page.eval("sentRequests[0].body.mode") == mode
        assert page.eval("input.value") == ""
        assert page.eval("view.waiting[0].dataset.mode") == mode
    finally:
        page.eval("api=composerApi")


@pytest.fixture()
def queued_session(page, tmp_path, monkeypatch):
    from freehand.control import Controller

    session.set_trust(tmp_path, True)
    controllers = []
    original = Controller.__init__

    def capture(self, *args, **kwargs):
        original(self, *args, **kwargs)
        controllers.append(self)

    monkeypatch.setattr(Controller, "__init__", capture)
    sid = page.eval("api('/api/sessions', {}).then(made => made.id)")
    controller = controllers[-1]
    controller.agent.journal("user", text="Initial request")
    controller.agent.journal("assistant", text="Working on the initial request.")
    controller.mine()  # Fixture setup is not an external edit that should redraw the page during a click.
    controller.busy = True
    page.eval(f"openSession({json.dumps(sid)}).then(() => true)")
    try:
        yield controller
    finally:
        controller.busy = False


def queue_text(page, text):
    page.eval(f"input.value={json.dumps(text)}; send('queue').then(() => true)")
    page.wait_for("view.waiting.length > 0")


def test_pending_message_stays_below_streaming_work_and_expands_full_text(page, queued_session):
    text = "A further question:\n\nSecond paragraph, including <script>literal text</script>.\nLast line."
    queue_text(page, text)
    page.eval("window.originalWaiting=view.waiting[0]; "
              "show({type:'assistant',text:'Another progress message'}); "
              "show({type:'tool_start',name:'bash',args:{command:'echo hi'}}); "
              "show({type:'tool_end',name:'bash',output:'hi',ok:true}); "
              "show({type:'assistant',text:'More progress'}); "
              "show({type:'turn_end',status:'replied',summary:''})")
    assert page.eval("view.waiting[0] === originalWaiting && !log.contains(originalWaiting)")
    assert page.eval("$('outbox').contains(originalWaiting) && !$('outbox').hidden")
    assert page.eval("$('outbox').getBoundingClientRect().bottom <= $('composer').getBoundingClientRect().top")
    assert page.eval("!originalWaiting.querySelector('details').open")
    assert page.eval("getComputedStyle($('outbox')).borderTopWidth") == "0px"
    assert page.eval("getComputedStyle($('outbox')).backgroundColor") == "rgba(0, 0, 0, 0)"
    assert page.eval("!originalWaiting.querySelector('.queue-label')")
    assert page.eval("originalWaiting.querySelector('.queue-preview').checkVisibility()")
    # The larger chevron once set the row's baseline, pushing "take back" below the preview text.
    middles = page.eval("[originalWaiting.querySelector('.queue-preview'), originalWaiting.querySelector('.link'),"
                        " originalWaiting.querySelector('summary')]"
                        ".map(n => { const r = n.getBoundingClientRect(); return r.top + r.height / 2; })")
    assert max(middles) - min(middles) <= 1
    ui.click(page, "#outbox summary")
    assert page.eval("!originalWaiting.querySelector('.queue-preview').checkVisibility()")
    assert page.eval("originalWaiting.querySelector('details').open")
    assert page.eval("originalWaiting.querySelector('.queue-body').textContent") == text
    assert page.eval("!originalWaiting.querySelector('script')")
    page.eval("originalWaiting.querySelector('summary').focus(); setState({...view.state})")
    assert page.eval("document.activeElement === originalWaiting.querySelector('summary')")
    assert page.eval("originalWaiting.querySelector('details').open")
    ui.review_screenshots(page, "queue-expanded")
    page.set_viewport(390, 844)
    assert page.eval("$('outbox').scrollWidth <= $('outbox').clientWidth")
    assert page.eval("originalWaiting.querySelector('.queue-body').getBoundingClientRect().height > 0")
    ui.review_screenshots(page, "queue-mobile")
    ui.click(page, "#outbox summary")
    assert page.eval("!originalWaiting.querySelector('details').open")
    assert page.eval("originalWaiting.querySelector('.queue-preview').checkVisibility()")
    assert page.eval("!originalWaiting.querySelector('.queue-body').checkVisibility()")


def test_switching_conversations_and_reloading_restores_authoritative_queue(page, queued_session):
    controller = queued_session
    text = "Keep waiting\nThis full message must survive navigation."
    queue_text(page, text)
    queue_id = page.eval("view.waiting[0].dataset.id")
    sid = controller.dir.name
    page.eval("api('/api/sessions', {}).then(made => openSession(made.id)).then(() => true)")
    assert page.eval("$('outbox').hidden && view.waiting.length === 0")
    page.eval(f"openSession({json.dumps(sid)}).then(() => true)")
    assert page.eval("view.waiting.map(n => n.dataset.id)") == [queue_id]
    assert page.eval("view.waiting[0].dataset.text") == text
    assert controller.state()["queued_messages"][0]["id"] == queue_id
    page.navigate(page.eval("location.href"))
    page.wait_for("view.waiting.length === 1")
    assert page.eval("view.waiting[0].dataset.id") == queue_id
    ui.click(page, "#outbox summary")
    assert page.eval("document.querySelector('#outbox .queue-body').textContent") == text


def test_restored_queue_can_take_back_exact_duplicate_with_files_and_images(page, queued_session, tmp_path):
    controller = queued_session
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="
    file = tmp_path / "notes.txt"
    file.write_text("Notes")
    page.eval(f"view.files=[{{name:'notes.txt',path:{json.dumps(str(file))}}}]; "
              f"view.images=[{{name:'shot.png',data:'{png}',url:'data:image/png;base64,{png}'}}]")
    queue_text(page, "identical")
    first = controller.state()["queued_messages"][0]
    controller.send(first["text"], mode="queue")
    page.wait_for("view.waiting.length === 2")
    second_id = controller.state()["queued_messages"][1]["id"]
    page.eval("clearSession()")
    page.eval(f"openSession({json.dumps(controller.dir.name)}).then(() => true)")
    assert page.eval("view.waiting.length") == 2
    page.eval("input.value='Draft already here'")
    ui.click(page, "#outbox .queued:first-child .link")
    page.wait_for("view.waiting.length === 1 && view.images.length === 1")
    assert page.eval("view.waiting[0].dataset.id") == second_id
    assert page.eval("input.value") == "identical\n\nDraft already here"
    assert page.eval("view.files.map(f => f.path)") == [str(file)]
    assert page.eval("view.images[0].name") == "shot.png"
    assert page.eval("view.images[0].data") == png
    assert not (controller.dir / "images").exists()
    assert controller.state()["queued_messages"][0]["id"] == second_id
    assert len(controller.deferred) == 1


def test_delivery_does_not_remove_identical_deferred_followup_or_resurrect_it(page, queued_session):
    controller = queued_session
    queue_text(page, "same")
    deferred_id = controller.state()["queued_messages"][0]["id"]
    controller.send("same", mode="steer")
    page.wait_for("view.waiting.length === 2")
    controller.agent.take_pending()
    controller.observe("delivered", {"text": "same"})
    page.wait_for("view.waiting.length === 1")
    assert page.eval("view.waiting[0].dataset.id") == deferred_id
    with controller.lock:
        controller.deferred.pop(0)
        controller.forget_waiting("same", "queue")
        controller.emit({"type": "user", "text": "same", "queue_id": deferred_id, "n": 1})
    page.wait_for("view.waiting.length === 0")
    page.eval("setState({...view.state,busy:true})")
    assert page.eval("$('outbox').hidden && view.waiting.length === 0")


def test_late_send_acknowledgement_cannot_recreate_delivered_queue_card(page, queued_session):
    controller = queued_session
    page.eval("window.originalQueueApi=api; api=async (path, body) => { "
              "const result=await originalQueueApi(path, body); "
              "if (path.endsWith('/message')) await new Promise(resolve => window.releaseQueueAck=resolve); "
              "return result; }; input.value='quick follow-up'; void send('queue')")
    try:
        page.wait_for("view.waiting.length === 1 && typeof releaseQueueAck === 'function'")
        entry = controller.state()["queued_messages"][0]
        with controller.lock:
            controller.deferred.pop(0)
            controller.forget_waiting(entry["text"], "queue")
            controller.emit({"type": "user", "text": entry["text"], "queue_id": entry["id"], "n": 1})
        page.wait_for("view.waiting.length === 0")
        page.eval("releaseQueueAck()")
        page.wait_for("!view.sending")
        assert page.eval("$('outbox').hidden && view.waiting.length === 0")
    finally:
        page.eval("api=originalQueueApi")


def test_withdrawal_during_navigation_restores_the_original_conversation_draft(page, queued_session):
    controller = queued_session
    queue_text(page, "Return to the right conversation")
    page.eval("window.originalWithdrawalApi=api; api=async (path, body) => { "
              "const result=await originalWithdrawalApi(path, body); "
              "if (path.endsWith('/unqueue')) await new Promise(resolve => window.releaseWithdrawal=resolve); "
              "return result; }")
    try:
        ui.click(page, "#outbox .link")
        page.wait_for("typeof releaseWithdrawal === 'function'")
        page.eval("api('/api/sessions', {}).then(made => openSession(made.id)).then(() => true)")
        page.eval("input.value='Other conversation draft'; releaseWithdrawal()")
        page.wait_for(f"drafts[{json.dumps(controller.dir.name)}] === 'Return to the right conversation'")
        assert page.eval("input.value") == "Other conversation draft"
        page.eval(f"openSession({json.dumps(controller.dir.name)}).then(() => true)")
        assert page.eval("input.value") == "Return to the right conversation"
        assert page.eval("$('outbox').hidden")
        assert not controller.deferred
    finally:
        page.eval("api=originalWithdrawalApi")
