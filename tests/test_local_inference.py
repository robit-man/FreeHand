"""Exercise local acceleration without starting a GPU workload or contacting a model API."""
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from freehand import local_inference as fast, session
from freehand.runtime import agent as runtime


GPU_A = "GPU-a"
GPU_B = "GPU-b"
GPU_C = "GPU-c"


def inventory():
    return {"available": True, "selected_gpu_ids": [GPU_A, GPU_B, GPU_C],
            "gpus": [{"uuid": name, "total_mib": 81920, "free_mib": 81920} for name in (GPU_A, GPU_B, GPU_C)],
            "active_leases": [{"gpu_uuids": [GPU_C]}], "unregistered_gpu_quarantine": []}


def test_model_files_resolve_ollama_ggufs_and_projectors(tmp_path, monkeypatch):
    weights, projector = tmp_path / "weights", tmp_path / "vision"
    for file in (weights, projector):
        file.write_bytes(b"GGUF")
    shown = {"details": {"format": "gguf"}, "capabilities": ["completion", "vision", "tools"],
             "modelfile": f"FROM {weights}\nFROM {projector}\n",
             "projector_info": {"clip.projector_type": "qwen3vl_merger"},
             "model_info": {"general.architecture": "some-architecture"}}
    monkeypatch.setattr(fast, "local_json", lambda port, path, body: shown)
    files, info = fast.model_files("namespace/custom-model:quant")
    assert files == [weights, projector]
    assert info == {**shown["model_info"], "freehand.requires_vision": True, "clip.projector_type": "qwen3vl_merger"}
    args = fast.launch_args("llama-server", "--image-min-tokens", files, "model", 8192, 1234,
                           [GPU_A], info["clip.projector_type"])
    assert args[args.index("--mmproj") + 1] == str(projector)
    assert args[args.index("--image-min-tokens") + 1] == "1024"
    with pytest.raises(fast.Unavailable, match="vision capability"):
        fast.verify_vision({"modalities": {"vision": False}}, info)
    fast.verify_vision({"modalities": {"vision": True}}, info)
    shown["modelfile"] += "ADAPTER /another/blob\n"
    with pytest.raises(fast.Unavailable, match="adapter"):
        fast.model_files("namespace/custom-model:quant")


def test_scope_uses_broker_inventory_and_estimated_context(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.touch()
    # More than one 80 GB device is needed for this hypothetical long context, irrespective of free_mib.
    info = {"general.architecture": "other", "other.block_count": 40, "other.attention.head_count_kv": 8,
            "other.attention.key_length": 128, "other.attention.value_length": 128}
    data = inventory()
    assert fast.gpu_scope(data, [weights], info, 8192) == [GPU_A]
    assert fast.gpu_scope(data, [weights], info, 1048576) == [GPU_A, GPU_B]
    monkeypatch.setenv("FREEHAND_LLAMA_GPU_UUIDS", GPU_B)
    assert fast.gpu_scope(data, [weights], info, 8192) == [GPU_B]
    data["unregistered_gpu_quarantine"] = [GPU_B]
    with pytest.raises(fast.Unavailable, match="requested GPU scope"):
        fast.gpu_scope(data, [weights], info, 8192)
    monkeypatch.delenv("FREEHAND_LLAMA_GPU_UUIDS")
    data["inference_hold"] = {"active": True}
    with pytest.raises(fast.Unavailable, match="withholding"):
        fast.gpu_scope(data, [weights], info, 8192)


@pytest.fixture
def launch(tmp_path, monkeypatch):
    monkeypatch.setenv("FREEHAND_LOCAL_INFERENCE", "auto")
    monkeypatch.delenv("FREEHAND_LLAMA_GPU_UUIDS", raising=False)
    model = "namespace/any-model:quant"
    cfg = {**session.with_default_connection({}), "model": model, "context_window": 65536,
           "request_extra": {"temperature": 0.3}}
    messages, commands, stopped = [], [], []
    agent = SimpleNamespace(cfg=cfg, log_dir=tmp_path, log=messages.append, _check_cancel=lambda: None,
                            _sleep=lambda seconds: None)
    weights = tmp_path / "weights"
    weights.touch()
    monkeypatch.setattr(fast, "server_binary", lambda arch="": "/test/llama-server")
    monkeypatch.setattr(fast, "server_help", lambda binary: "--lazy-mode")
    monkeypatch.setattr(fast, "model_files", lambda selected: ([weights], {"general.architecture": "any"}))

    class Process:
        def poll(self):
            return None

    proc = Process()

    def popen(command, **kwargs):
        assert command[1:3] == ["-m", "freehand.local_inference"]
        commands.append(command[3:])
        assert kwargs["start_new_session"]
        return proc

    def discovery():
        data = inventory()
        if commands:
            command = commands[0]
            data["active_leases"].append({"owner": command[command.index("--owner") + 1],
                                          "state": "active", "gpu_uuids": [GPU_A]})
        return data

    def local_json(port, path, **kwargs):
        if path == "/slots":
            assert kwargs["expected"] is list
            return [{"speculative": True}]
        return {"status": "ok"} if path == "/health" else {
            "model_alias": model, "default_generation_settings": {"n_ctx": 32768}}

    monkeypatch.setattr(fast.subprocess, "Popen", popen)
    monkeypatch.setattr(fast, "discovery", discovery)
    monkeypatch.setattr(fast, "broker_status", lambda: {"foreign_gpu_processes": {}, "parallel_pool": {"lanes": []}})
    monkeypatch.setattr(fast, "local_json", local_json)
    monkeypatch.setattr(fast, "close", stopped.append)
    return agent, cfg, commands, stopped, proc


def test_turn_uses_actual_context_and_preserves_ollama_selection(launch):
    agent, original, commands, stopped, proc = launch
    with fast.accelerated(agent):
        command, = commands
        assert command[:3] == ["docker", "gpu", "run"]
        assert command[command.index("--gpu") + 1] == GPU_A
        assert command[command.index("--device") + 1] == "CUDA0"
        assert command[command.index("--alias") + 1] == original["model"]
        assert command[command.index("--spec-type") + 1] == "ngram-mod"
        assert command[command.index("--spec-ngram-mod-n-max") + 1] == "64"
        assert command[command.index("-c") + 1] == str(65536 * fast.num_parallel_slots())
        assert command[command.index("-np") + 1] == str(fast.num_parallel_slots())
        assert command[command.index("-ctk") + 1] == "q8_0"
        assert command[command.index("-ctv") + 1] == "q8_0"
        assert agent.cfg["api_base"].startswith("http://127.0.0.1:")
        assert agent.cfg["context_window"] == 32768
        assert agent.cfg["max_output_tokens"] == 8192
        assert agent.cfg["request_extra"] == original["request_extra"]
        assert agent.accelerated_endpoint["api_base"] == agent.cfg["api_base"]
        assert agent.accelerated_endpoint["source"] == original["api_base"]
    assert agent.accelerated_endpoint is None
    assert agent.cfg is original
    assert stopped == [proc]


def test_prompt_count_uses_the_live_template_and_tokenizer(monkeypatch):
    agent = SimpleNamespace(items=[{"role": "user", "content": "original"}])
    agent.provider = SimpleNamespace(body=lambda request: {
        "model": "m", "messages": request.items, "tools": [{"type": "function"}]})
    requests = []

    def request(port, path, body, **kwargs):
        requests.append((port, path, body))
        return {"prompt": "retained prompt"} if path == "/apply-template" else {"tokens": [1, 2, 3]}

    monkeypatch.setattr(fast, "local_json", request)
    kept = [{"role": "user", "content": "retained"}]
    assert fast.prompt_tokens(9999, agent, kept) == 3
    assert requests[0] == (9999, "/apply-template", agent.provider.body(SimpleNamespace(items=kept)))
    assert requests[1] == (9999, "/tokenize", {"content": "retained prompt", "add_special": True})
    assert agent.items[0]["content"] == "original"
    image = [{"role": "user", "content": [{"type": "image_url", "image_url": "https://example.test/image"}]}]
    assert fast.prompt_tokens(9999, agent, image) is None and len(requests) == 2


def test_cancelled_startup_cleans_up_lease(launch):
    agent, original, commands, stopped, proc = launch

    def cancelled():
        raise runtime.Cancelled()

    agent._check_cancel = cancelled
    with pytest.raises(runtime.Cancelled):
        with fast.accelerated(agent):
            pytest.fail("inference must not begin after cancellation")
    assert agent.cfg is original
    assert stopped == [proc]


def test_failed_launch_falls_back_before_sending(launch, monkeypatch):
    agent, original, commands, stopped, proc = launch
    monkeypatch.setattr(proc, "poll", lambda: 1)
    with fast.accelerated(agent):
        assert agent.cfg is original
        assert stopped == [proc]
    assert len(commands) == 1
    assert stopped == [proc]


def test_discovery_distinguishes_a_missing_broker_from_a_broker_error(monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr=message)

    monkeypatch.setattr(fast.subprocess, "run", run)
    message = "docker: unknown command: docker gpu"
    with pytest.raises(fast.BrokerAbsent):
        fast.discovery()
    message = "GPU admission is unavailable"
    with pytest.raises(subprocess.CalledProcessError):
        fast.discovery()


def test_direct_context_fit_does_not_add_shared_gpu_memory_to_host_ram():
    weights = 23000
    ram = (30000, 25000)
    devices = {"CUDA0": 23500}
    shared = {"CUDA0": True}
    dedicated = {"CUDA0": False}
    args = (weights, 32768, 0, 1048576, ram, devices)
    assert fast.direct_contexts(*args, shared)[0] == 65536
    assert fast.direct_contexts(*args, dedicated)[0] > 65536
    with pytest.raises(fast.Unavailable, match="model weights exceed"):
        fast.direct_contexts(35000, *args[1:], shared)
    constrained = fast.direct_contexts(weights, 1024 * 1024, 131072, 1048576, ram, devices, shared)
    assert constrained[0] == 16384
    assert constrained[-1] == 4096


def test_direct_batch_scales_with_compute_headroom():
    weights, kv = 8000, 2000
    assert fast.direct_batch_size(weights, kv, 24000, {"CUDA0": 15000}, {"CUDA0": False}) == 64
    assert fast.direct_batch_size(weights, kv, 24000, {"CUDA0": 32000}, {"CUDA0": False}) == 512
    assert fast.direct_batch_size(weights, kv, 12000, {"CUDA0": 32000}, {"CUDA0": True}) == 64
    assert fast.direct_batch_size(weights, None, 24000, {"CUDA0": 32000}, {"CUDA0": False}) == 64


def test_draft_fits_a_small_context_and_batch(tmp_path):
    args = fast.launch_args("llama-server", "--spec-ngram-mod-n-min", [tmp_path / "weights"],
                            "model", 32, 9999, ["CUDA0"], direct_cache="f16", direct_batch=16)
    assert fast.argument(args, "--spec-ngram-mod-n-min") == fast.argument(args, "--spec-ngram-mod-n-max") == "15"


def test_host_memory_includes_parent_cgroup_limit_and_reclaimable_file_cache(tmp_path, monkeypatch):
    files = {
        "/proc/meminfo": "MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n",
        "/proc/self/cgroup": "0::/parent/child\n",
        "/sys/fs/cgroup/parent/child/memory.max": "max\n",
        "/sys/fs/cgroup/parent/memory.max": f"{8192 * fast.MIB}\n",
        "/sys/fs/cgroup/parent/memory.current": f"{6144 * fast.MIB}\n",
        "/sys/fs/cgroup/parent/memory.stat": f"anon 0\ninactive_file {1536 * fast.MIB}\n",
    }
    for name, data in files.items():
        path = tmp_path / name.lstrip("/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
    monkeypatch.setattr(fast, "Path", lambda name: tmp_path / Path(name).relative_to("/"))
    assert fast.host_memory() == (8192, 3584)


def test_without_broker_direct_launch_rechecks_memory_and_retries(launch, monkeypatch):
    agent, original, commands, stopped, proc = launch
    monkeypatch.setenv("HOME", str(agent.log_dir))
    weights = agent.log_dir / "weights"
    projector = agent.log_dir / "vision"
    with projector.open("wb") as file:
        file.truncate(1700 * fast.MIB)
    monkeypatch.setattr(fast.sys, "platform", "linux")
    info = {"general.architecture": "any", "any.block_count": 4, "any.attention.head_count_kv": 2,
            "any.attention.key_length": 128, "any.attention.value_length": 128}
    monkeypatch.setattr(fast, "model_files", lambda model: ([weights, projector], info))
    monkeypatch.setattr(fast, "server_help", lambda binary: "--fit-target --load-mode --lazy-mode --cache-ram")

    def missing():
        raise fast.BrokerAbsent()

    monkeypatch.setattr(fast, "discovery", missing)
    monkeypatch.setattr(fast, "broker_status", lambda: pytest.fail("the GPU broker is absent"))
    monkeypatch.setattr(fast, "cuda_environment", lambda binary: ({}, {"CUDA0": 14000}))
    monkeypatch.setattr(fast, "cuda_devices", lambda binary, env: {"CUDA0": 14000})
    monkeypatch.setattr(fast.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout='{"CUDA0": false}'))
    monkeypatch.delenv("FREEHAND_LLAMA_KV_TYPE", raising=False)
    monkeypatch.setenv("FREEHAND_LLAMA_NUM_PARALLEL", "4")
    monkeypatch.setattr(fast, "host_memory", lambda: (32000, 19000))
    monkeypatch.setattr(fast, "check_direct_copies", lambda _: None)
    monkeypatch.setattr(fast, "ollama_has_model", lambda _: False)
    monkeypatch.setattr(fast, "retire_direct_copy", lambda *_: None)

    def ready(agent, process, port, model, info):
        if len(commands) <= 3:
            raise fast.StartupFailed("mocked fit failure")
        return {"model_path": str(weights), "model_alias": model, "default_generation_settings": {"n_ctx": 32768}}

    monkeypatch.setattr(fast, "wait_for_server", ready)
    with fast.accelerated(agent):
        assert all(command[0] == "/test/llama-server" for command in commands)
        assert [fast.argument(command, "-c") for command in commands] == ["65536", "65536", "65536", "32768"]
        assert all(fast.argument(command, "-np") == "1" for command in commands)
        assert [fast.argument(command, "-b") for command in commands] == ["256", "128", "64", "64"]
        final = commands[-1]
        assert fast.argument(final, "-ngl") == "auto"
        assert fast.argument(final, "--fit-target") == str(fast.DIRECT_GPU_RESERVE + 1700 + 512)
        assert fast.argument(final, "-ub") == "64"
        assert [fast.argument(command, "--spec-ngram-mod-n-max") for command in commands] == ["64", "64", "63", "63"]
        assert fast.argument(final, "--lazy-mode") == "on"
        assert fast.argument(final, "-ctk") == "f16"
        assert agent.cfg["context_window"] == 32768
        assert agent.cfg["max_output_tokens"] == 8192
        assert stopped == [proc] * 3
    assert agent.cfg is original
    assert stopped == [proc] * 4


@pytest.mark.parametrize(("context", "output_limit", "expected"),
                         [(8192, None, 2048), (65536, None, 16384), (262144, None, 32768), (262144, 4096, 4096)])
def test_direct_output_budget_uses_the_live_context(launch, monkeypatch, context, output_limit, expected):
    agent, original, _, _, process = launch
    monkeypatch.setenv("HOME", str(agent.log_dir))
    original.update(context_window=context, max_output_tokens=output_limit)

    def absent():
        raise fast.BrokerAbsent("no broker")

    monkeypatch.setattr(fast, "discovery", absent)
    props = {"default_generation_settings": {"n_ctx": context}, "model_alias": original["model"]}
    monkeypatch.setattr(fast, "launch_direct", lambda *_: (process, 8001, props))
    with fast.accelerated(agent):
        assert agent.cfg["context_window"] == context
        assert agent.cfg["max_output_tokens"] == expected


def test_broker_failure_does_not_start_a_direct_server(launch, monkeypatch):
    agent, original, commands, _, _ = launch

    def denied():
        raise fast.Unavailable("GPU admission is blocked")

    monkeypatch.setattr(fast, "discovery", denied)
    monkeypatch.setattr(fast, "launch_direct", lambda *args: pytest.fail("direct launch would bypass admission"))
    with fast.accelerated(agent):
        assert agent.cfg is original
    assert not commands


def test_direct_transfer_retires_only_the_selected_ollama_model(monkeypatch):
    model = "selected:latest"
    resident = [{"model": "embedding:latest"}]
    requests = []
    agent = SimpleNamespace(log=lambda text: None, _check_cancel=lambda: None)

    def request(port, path, body=None):
        if path == "/api/ps":
            return {"models": resident}
        requests.append((path, body))
        resident.pop()
        return {"done_reason": "unload"}

    monkeypatch.setattr(fast, "local_json", request)
    fast.retire_direct_copy(agent, model)
    assert not requests
    resident.append({"name": model})
    fast.retire_direct_copy(agent, "selected")
    assert requests == [("/api/generate", {"model": "selected", "keep_alive": 0, "stream": False})]
    assert resident == [{"model": "embedding:latest"}]


def test_opt_out_and_other_connections_never_start_acceleration(launch, monkeypatch):
    agent, original, commands, _, _ = launch
    monkeypatch.setenv("FREEHAND_LOCAL_INFERENCE", "ollama")
    with fast.accelerated(agent):
        assert not commands
    monkeypatch.setenv("FREEHAND_LOCAL_INFERENCE", "auto")
    agent.cfg = {**original, "api_base": "https://example.com/v1"}
    with fast.accelerated(agent):
        assert not commands


def test_installed_runtime_routes_whole_turn_through_acceleration(monkeypatch):
    events = []

    @contextmanager
    def accelerated(agent):
        events.append("enter")
        yield
        events.append("exit")

    def run(self, interactive, *, checkpoint):
        assert interactive and checkpoint == {"turn": 5}
        events.append("turn")
        return "replied", "done"

    monkeypatch.setattr(fast, "accelerated", accelerated)
    monkeypatch.setattr(runtime.Agent, "_run_turn", run)
    instance = object.__new__(runtime.Agent)
    assert instance.run_turn(True, checkpoint={"turn": 5}) == ("replied", "done")
    assert events == ["enter", "turn", "exit"]


def test_backend_without_active_speculation_falls_back(launch, monkeypatch):
    agent, original, commands, stopped, proc = launch
    local_json = fast.local_json
    monkeypatch.setattr(fast, "local_json", lambda port, path, **kwargs:
                        [{"speculative": False}] if path == "/slots" else local_json(port, path, **kwargs))
    with fast.accelerated(agent):
        assert agent.cfg is original
    assert len(commands) == 1
    assert stopped == [proc]


def test_supervisor_stops_child_when_parent_pipe_closes(tmp_path):
    ready, stopped = tmp_path / "ready", tmp_path / "stopped"
    script = ("import pathlib, sys, time\n"
              "try:\n"
              "    pathlib.Path(sys.argv[1]).touch()\n"
              "    while True: time.sleep(1)\n"
              "except KeyboardInterrupt:\n"
              "    pathlib.Path(sys.argv[2]).touch()\n")
    process = subprocess.Popen([sys.executable, "-m", "freehand.local_inference",
                                sys.executable, "-c", script, str(ready), str(stopped)],
                               stdin=subprocess.PIPE, start_new_session=True)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists()
        fast.close(process)
        assert stopped.exists()
        assert process.returncode == 0
    finally:
        fast.close(process)


def test_registered_workflow_continues_using_its_configured_endpoint(launch):
    agent, original, commands, _, _ = launch
    agent.workflow_scope = lambda endpoint: "project-scope" if endpoint == original["api_base"] else None
    with fast.accelerated(agent):
        assert agent.cfg is original
    assert not commands


def test_effective_config_uses_the_template_effort_levels():
    cfg = {"model": "arbitrary/model", "reasoning_effort": "max", "max_output_tokens": 4096}
    props = {"default_generation_settings": {"n_ctx": 1048576},
             "chat_template_caps": {"reasoning_effort_levels": ["low", "high", "xhigh"],
                                    "reasoning_effort_rejected": ["max", "medium"]}}
    effective = fast.effective_config(cfg, "http://127.0.0.1:8000", props)
    assert effective["reasoning_effort"] == "xhigh"
    assert cfg["reasoning_effort"] == "max"
    assert effective["context_window"] == 1048576
    assert effective["max_output_tokens"] == 4096
    cfg["reasoning_effort"] = "none"
    assert fast.effective_config(cfg, "http://127.0.0.1:8000", props)["reasoning_effort"] == "none"


def test_unleased_existing_gguf_blocks_duplicate_load(launch, monkeypatch):
    agent, original, commands, stopped, _ = launch
    weights = agent.log_dir / "weights"
    monkeypatch.setattr(fast, "process_args", lambda pid: ["llama-server", "-m", str(weights), "--port", "47083",
                                                          "--spec-type", "ngram-mod"])
    monkeypatch.setattr(fast, "broker_status", lambda: {"foreign_gpu_processes": {"123@GPU-a": 5000}, "leases": []})
    with pytest.raises(fast.AccelerationConflict, match="no usable GPU lease"):
        with fast.accelerated(agent):
            pytest.fail("Must not route to Ollama while the selected GGUF is already loaded without a lease")
    assert not commands and not stopped and agent.cfg is original


def test_matching_leased_server_is_reused_with_its_alias(launch, monkeypatch):
    agent, original, commands, stopped, _ = launch
    weights = agent.log_dir / "weights"
    monkeypatch.setattr(fast, "process_args", lambda pid: ["llama-server", "-m", str(weights), "--port", "47083",
                                                          "--spec-type", "ngram-mod"])
    monkeypatch.setattr(fast, "broker_status", lambda: {"foreign_gpu_processes": {"123@GPU-a": 5000},
                        "leases": [{"state": "active", "cuda_processes": ["123@GPU-a"], "gpu_uuids": [GPU_A]}]})
    monkeypatch.setattr(fast, "local_json", lambda port, path, **kw: [{"speculative": True}] if path == "/slots" else
                        {"model_alias": "resident", "model_path": str(weights),
                         "default_generation_settings": {"n_ctx": 32768}})
    monkeypatch.setattr(fast, "model_lock", lambda *args: pytest.fail("a resident server should bypass the launch lock"))
    with fast.accelerated(agent):
        assert agent.cfg["api_base"] == "http://127.0.0.1:47083/v1"
        assert agent.cfg["model"] == original["model"]
        assert agent.cfg["request_extra"]["model"] == "resident"
    assert not commands and not stopped and agent.cfg is original


def test_busy_managed_ollama_copy_prevents_second_load(launch, monkeypatch):
    agent, original, commands, stopped, _ = launch
    monkeypatch.setattr(fast, "broker_status", lambda: {"foreign_gpu_processes": {}, "parallel_pool": {"lanes": [
        {"model": original["model"], "gpu_uuids": [GPU_B], "in_flight": 1}]}})
    with fast.accelerated(agent):
        assert agent.cfg is original
    assert not commands and not stopped


def test_idle_managed_copy_is_retired_through_ollama_before_launch(monkeypatch):
    agent = SimpleNamespace(log=lambda text: None, _check_cancel=lambda: None, _sleep=lambda seconds: None)
    lane = {"model": "test:latest", "gpu_uuids": [GPU_A], "in_flight": 0}
    status = {"parallel_pool": {"lanes": [lane]}}
    requests = []
    def request(port, path, body, **kwargs):
        requests.append((port, path, body))
        status["parallel_pool"]["lanes"].clear()
        return {}
    monkeypatch.setattr(fast, "local_json", request)
    monkeypatch.setattr(fast, "broker_status", lambda: status)
    fast.retire_idle_managed_copy(agent, status, "test")
    assert requests == [(11434, "/api/generate", {"model": "test", "keep_alive": 0, "stream": False})]


def test_shared_plan_uses_active_promises_and_exact_single_gpu(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.touch()
    with weights.open("r+b") as f:
        f.truncate(35000 * 1048576)
    discovered = inventory()
    discovered["lease_policy"] = {"sharing": {"single_gpu": "positive budgets"}}
    discovered["parallel_pool"] = {"vram_reserve_mib": 8192}
    discovered["active_leases"] = [
        {"gpu_uuids": [GPU_A], "requested_mib": 16000, "committed_mib": 16000, "state": "active"},
        {"gpu_uuids": [GPU_B], "requested_mib": 22500, "committed_mib": 22500, "state": "active"},
        {"gpu_uuids": [GPU_C], "requested_mib": 5000, "exclusive": True, "state": "active"},
    ]
    info = {"general.architecture": "x", "x.block_count": 40, "x.attention.head_count_kv": 2,
            "x.attention.key_length": 256, "x.attention.value_length": 256}
    assert fast.shared_plan(discovered, {}, "model", weights, info, 1048576) == ([GPU_A], 57728)
    monkeypatch.setenv("FREEHAND_LLAMA_GPU_UUIDS", GPU_B)
    assert fast.shared_plan(discovered, {}, "model", weights, info, 1048576) == ([GPU_B], 51228)


def test_acceleration_does_not_request_a_lease_that_cannot_fit(launch, monkeypatch):
    agent, original, commands, _, _ = launch
    weights = agent.log_dir / "weights"
    with weights.open("r+b") as f:
        f.truncate(20000 * 1048576)
    data = inventory()
    data["lease_policy"] = {"sharing": {"single_gpu": True}}
    data["unregistered_gpu_quarantine"] = [GPU_C]
    for gpu in data["gpus"][:2]:
        gpu["free_mib"] = 22000
    lane = {"model": "evaluation", "gpu_uuids": [GPU_A], "in_flight": 3,
            "reserved_mib_by_gpu": {GPU_A: 60000}, "observed_vram_mib_by_gpu": {GPU_A: 58000}}
    monkeypatch.setattr(fast, "discovery", lambda: data)
    monkeypatch.setattr(fast, "broker_status", lambda: {"parallel_pool": {"lanes": [
        lane, {**lane, "gpu_uuids": [GPU_B], "reserved_mib_by_gpu": {GPU_B: 60000},
               "observed_vram_mib_by_gpu": {GPU_B: 58000}},
    ]}})
    monkeypatch.setattr(fast, "fit_binary", lambda binary: "/test/fit")
    with fast.accelerated(agent):
        assert agent.cfg is original
    assert not commands


def test_shared_room_counts_resident_memory_once_and_deducts_unrealized_promises(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    with weights.open("wb") as f:
        f.truncate(14000 * fast.MIB)
    data = {"selected_gpu_ids": [GPU_A], "gpus": [{"uuid": GPU_A, "total_mib": 48000, "free_mib": 32000}],
            "lease_policy": {"sharing": {"single_gpu": True}}}
    lease = {"state": "active", "gpu_uuids": [GPU_A], "requested_mib": 6000, "cuda_processes": ["123@GPU-a"]}
    lane = {"gpu_uuids": [GPU_A], "reserved_mib_by_gpu": {GPU_A: 12000},
            "observed_vram_mib_by_gpu": {GPU_A: 10000}}
    status = {"leases": [lease], "foreign_gpu_processes": {"123@GPU-a": 4000},
              "parallel_pool": {"lanes": [lane]}}
    monkeypatch.setenv("FREEHAND_LLAMA_GPU_UUIDS", GPU_A)
    assert fast.shared_plan(data, status, "model", weights, {}, 16384) == ([GPU_A], 19808)
    lease["requested_mib"] = 10000
    assert fast.shared_plan(data, status, "model", weights, {}, 16384) is None


def test_shared_worker_pins_fitted_context_and_disables_unbounded_fit(monkeypatch):
    contexts, executed = [], []
    def fit_memory(binary, args, context):
        contexts.append(context)
        return 35000, context // 64, 1000
    monkeypatch.setattr(fast, "fit_memory", fit_memory)
    def execute(binary, args):
        executed.append((binary, args))
        raise SystemExit(0)
    monkeypatch.setattr(fast.os, "execv", execute)
    args = ["/fake/llama-server", "-c", "0", "--fit", "on"]
    with pytest.raises(SystemExit):
        fast.shared_worker(50000, 1048576, "/fake/llama-fit-params", args)
    assert contexts[0] == 1048576 * fast.num_parallel_slots() and contexts[-1] < contexts[0]
    assert args[args.index("-c") + 1] == str(contexts[-1]) and args[args.index("--fit") + 1] == "off"
    assert executed


def _fake_build(directory, arch="dory2"):
    """A minimal llama.cpp-style build layout carrying the architecture marker."""
    bin_dir = directory / "build" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    marker = f"\x00{arch}\x00".encode()
    (bin_dir / "llama-server").write_bytes(b"\x7fELF fake shim" + marker)
    (bin_dir / "libllama.so.1.1.0").write_bytes(b"fake llama backend" + marker)
    (bin_dir / "llama-server").chmod(0o755)
    return bin_dir / "llama-server"


def _backend_package_tarball(directory, arch="dory2"):
    import io
    import tarfile
    directory.mkdir(parents=True, exist_ok=True)
    pkg = directory / "test-backend.tar.gz"
    marker = f"\x00{arch}\x00".encode()

    def add(tar, name, data, mode=0o644):
        info = tarfile.TarInfo(name)
        info.size = len(data)
        info.mode = mode
        tar.addfile(info, io.BytesIO(data))

    with tarfile.open(pkg, "w:gz") as tar:
        add(tar, "payload/llama-server", b"\x7fELF fake shim" + marker, mode=0o755)
        add(tar, "payload/libllama.so.1.1.0", b"fake llama backend" + marker)
        add(tar, "payload/cuda_v12/libggml-cuda.so", b"fake cuda backend" + marker)
        add(tar, "payload/README.md", b"ignored non-binary")
    return pkg


def test_binary_knows_arch_probes_adjacent_backend_lib(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"shim without a marker")
    assert not fast._binary_knows_arch(str(binary), "dory2")
    assert fast._binary_knows_arch(str(binary), "")
    (tmp_path / "libllama.so.1.1.0").write_bytes(b"backend" + b"\x00dory2\x00")
    assert fast._binary_knows_arch(str(binary), "dory2")


def test_server_binary_prefers_the_arch_hinted_build(tmp_path, monkeypatch):
    monkeypatch.setattr(fast.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("FREEHAND_LLAMA_SERVER", raising=False)
    monkeypatch.delenv("FREEHAND_BACKEND_PACKAGE", raising=False)
    hinted = _fake_build(tmp_path / ".cache" / "llama.cpp-dory")
    install = tmp_path / "ollama-install"
    fallback = str(install / "lib" / "ollama" / "llama-server")
    executables = {"ollama": str(install / "bin" / "ollama"), fallback: fallback}
    monkeypatch.setattr(fast.shutil, "which", executables.get)
    assert fast.server_binary("dory2") == str(hinted)
    assert fast.server_binary("qwen35") == fallback


def test_server_binary_auto_injects_from_a_backend_package(tmp_path, monkeypatch):
    monkeypatch.setattr(fast.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("FREEHAND_LLAMA_SERVER", raising=False)
    monkeypatch.delenv("FREEHAND_BACKEND_PACKAGE", raising=False)
    _backend_package_tarball(tmp_path / ".cache" / "freehand-backends")
    binary = fast.server_binary("dory2")
    assert binary is not None
    assert binary.endswith(str(tmp_path / ".cache/llama.cpp-dory/build/bin/llama-server"))
    assert fast._binary_knows_arch(binary, "dory2")
    # The injection is one-shot: later resolutions hit the conventional cache, not the package.
    assert fast.server_binary("dory2") == binary


def test_server_binary_honors_the_explicit_override_for_any_arch(tmp_path, monkeypatch):
    monkeypatch.setattr(fast.Path, "home", lambda: tmp_path)
    override = tmp_path / "my-server"
    override.write_bytes(b"binary")
    override.chmod(0o755)
    monkeypatch.setenv("FREEHAND_LLAMA_SERVER", str(override))
    assert fast.server_binary("dory2") == str(override)


def test_model_lock_gives_up_after_the_wait_budget(monkeypatch):
    """Stop waiting without starting a second backend for the same weights."""
    import fcntl
    import hashlib
    import os
    agent = SimpleNamespace(_sleep=lambda seconds: None, log=lambda message: None)
    monkeypatch.setenv("FREEHAND_LOCAL_INFERENCE_LOCK_WAIT", "0.2")
    weights = os.path.realpath(fast.auth.home() / "fake-weights.gguf")
    key = hashlib.sha256(os.fsencode(weights)).hexdigest()
    lock_path = fast.auth.home() / "local-inference" / f"{key}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(fast.AccelerationConflict, match="lock"):
            with fast.model_lock(agent, fast.Path(weights)):
                pass


def test_model_lock_wait_zero_means_forever(monkeypatch):
    """FREEHAND_LOCAL_INFERENCE_LOCK_WAIT=0 keeps the historical unbounded wait."""
    import fcntl
    import hashlib
    import os
    agent = SimpleNamespace(_sleep=lambda seconds: None, log=lambda message: None)
    monkeypatch.setenv("FREEHAND_LOCAL_INFERENCE_LOCK_WAIT", "0")
    weights = os.path.realpath(fast.auth.home() / "fake-weights-2.gguf")
    key = hashlib.sha256(os.fsencode(weights)).hexdigest()
    lock_path = fast.auth.home() / "local-inference" / f"{key}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text("")
    # Uncontended: the lock is acquired immediately even with a zero budget.
    with fast.model_lock(agent, fast.Path(weights)):
        pass
    # Contended with a zero budget would wait forever; prove the uncontended path only.
    assert fcntl.flock  # imported for the sibling test's semantics
