"""Scoped, model-independent llama.cpp acceleration of local Ollama chat sessions."""
from __future__ import annotations

import contextlib
import copy
import ctypes
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Iterator

from freehand import session
from freehand.runtime import auth

try:
    import fcntl
except ImportError:
    fcntl = None


class Unavailable(ValueError):
    """The fast backend could not be started before inference began."""


class AccelerationConflict(Unavailable):
    """An existing copy cannot safely be used or duplicated."""


class BrokerAbsent(Unavailable):
    """Docker or its GPU plugin is missing."""


class StartupFailed(Unavailable):
    """The selected runtime configuration did not start."""


MIB = 1024 * 1024
DIRECT_GPU_RESERVE = 1536
DIRECT_RAM_RESERVE = 2048


# GGUF architectures the stock accelerated llama.cpp build predates, mapped to the conventional
# backend cache directory under ~/.cache (<dir>/build/bin/llama-server). Resolution order:
# FREEHAND_LLAMA_SERVER override -> the arch-hinted build (auto-injected from a backend package on
# first use) -> the stock a100 cache build -> PATH. The table is the general seam: a future
# architecture needs only a hint entry and a matching package, no further code changes.
ARCH_BACKEND_HINTS = {"dory2": "llama.cpp-dory"}

# Parallel context slots for the shared local llama-server, mirroring Ollama's native
# parallel sessions: one warm model instance serves concurrent Freehand sessions, and
# -c sizes the total pool that the slots split (llama-server: per-slot ctx = -c / -np).
def num_parallel_slots() -> int:
    try:
        value = int(os.environ.get("FREEHAND_LLAMA_NUM_PARALLEL", "2") or 1)
    except ValueError:
        value = 1
    return max(1, min(value, 16))


def _binary_knows_arch(binary: str, arch: str) -> bool:
    """Probe a llama.cpp build (the shim plus its adjacent llama backend library) for an architecture."""
    if not arch:
        return True
    needle = arch.encode()
    for path in (Path(binary), *sorted(Path(binary).parent.glob("libllama.so*"))[:2]):
        try:
            if needle in path.read_bytes():
                return True
        except OSError:
            continue
    return False


def _find_backend_package() -> Path | None:
    """Locate a backend package: the FREEHAND_BACKEND_PACKAGE override or the conventional cache directory."""
    env = os.environ.get("FREEHAND_BACKEND_PACKAGE")
    if env:
        path = Path(os.path.expanduser(env))
        if path.is_dir() and (path / "payload").is_dir():
            return path
        if path.is_file():
            return path
    directory = Path.home() / ".cache" / "freehand-backends"
    if directory.is_dir():
        for entry in sorted(directory.iterdir()):
            if entry.name.endswith(".tar.gz"):
                return entry
    return None


def _ensure_arch_backend(hint: str, arch: str) -> str | None:
    """Resolve the llama.cpp build that knows *arch*, auto-injecting it from a backend package."""
    binary = Path.home() / ".cache" / hint / "build" / "bin" / "llama-server"
    if binary.is_file() and _binary_knows_arch(binary, arch):
        return str(binary)
    package = _find_backend_package()
    if package is None:
        return str(binary) if binary.is_file() else None
    sources: list[Path] = []
    with contextlib.ExitStack() as stack:
        if package.is_dir():
            payload = package / "payload"
            sources = [f for f in payload.iterdir() if f.is_file()] if payload.is_dir() else []
        else:
            import tarfile
            import tempfile
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            with tarfile.open(package, "r:gz") as archive:
                members = [m for m in archive.getmembers()
                           if m.isfile() and (m.name == "payload/llama-server" or
                                              (m.name.startswith("payload/") and ".so" in Path(m.name).name
                                               and m.name.count("/") == 1))]
                archive.extractall(tmp, members=members, filter="tar")
            sources = [f for f in (tmp / "payload").glob("*") if f.is_file()]
        if not sources:
            return str(binary) if binary.is_file() else None
        binary.parent.mkdir(parents=True, exist_ok=True)
        for source in sources:
            shutil.copy2(source, binary.parent / source.name)
    return str(binary) if binary.is_file() and _binary_knows_arch(binary, arch) else None


def server_binary(arch: str = "") -> str | None:
    configured = os.environ.get("FREEHAND_LLAMA_SERVER")
    if configured:
        return shutil.which(os.path.expanduser(configured))
    hint = ARCH_BACKEND_HINTS.get(arch)
    if hint:
        backend = _ensure_arch_backend(hint, arch)
        if backend:
            return backend
    cached = Path.home() / ".cache/llama.cpp-a100/build/bin/llama-server"
    binary = shutil.which("llama-server") or shutil.which(str(cached))
    if binary:
        return binary
    ollama = shutil.which("ollama")
    if ollama:
        bundled = Path(ollama).resolve().parent.parent / "lib/ollama/llama-server"
        return shutil.which(str(bundled))
    return None


def local_json(port: int, path: str, body: dict | None = None, *, expected: type = dict,
               timeout: float = 3) -> Any:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("POST" if body is not None else "GET", path,
                           body=json.dumps(body) if body is not None else None,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise Unavailable(f"{path} returned HTTP {response.status}")
        data = json.loads(response.read(8 * 1024 * 1024))
        if not isinstance(data, expected):
            raise Unavailable(f"{path} returned invalid data")
        return data
    finally:
        connection.close()


def model_files(model: str) -> tuple[list[Path], dict]:
    shown = local_json(11434, "/api/show", {"model": model})
    details = shown.get("details") or {}
    if details.get("format") != "gguf" or (shown.get("capabilities") and
                                           "completion" not in shown["capabilities"]):
        raise Unavailable("the selected model is not a GGUF chat model")
    files = []
    for line in str(shown.get("modelfile") or "").splitlines():
        if line.startswith("ADAPTER "):
            raise Unavailable("the model uses an Ollama adapter")
        if line.startswith("FROM "):
            path = Path(line[5:].strip().strip('"'))
            if not path.is_absolute() or not path.is_file():
                raise Unavailable("the model's local GGUF is inaccessible")
            with path.open("rb") as source:
                if source.read(4) != b"GGUF":
                    raise Unavailable("the model's weights are not GGUF")
            files.append(path)
    if len(files) != 1 and not (len(files) == 2 and shown.get("projector_info")):
        raise Unavailable("the model's GGUF components could not be resolved")
    info = dict(shown.get("model_info") or {})
    if "vision" in (shown.get("capabilities") or []):
        info["freehand.requires_vision"] = True
    projector_type = (shown.get("projector_info") or {}).get("clip.projector_type")
    if isinstance(projector_type, str):
        info["clip.projector_type"] = projector_type
    return files, info


def discovery() -> dict:
    try:
        result = subprocess.run(["docker", "gpu", "discover"], capture_output=True, text=True, timeout=10, check=True)
    except FileNotFoundError as exc:
        raise BrokerAbsent("Docker is not installed") from exc
    except subprocess.CalledProcessError as exc:
        if re.search(r"unknown command: docker gpu|['\"](?:docker )?gpu['\"] is not a docker command",
                     exc.stderr or "", re.I):
            raise BrokerAbsent("Docker has no GPU broker plugin") from exc
        raise
    data = json.loads(result.stdout)
    if not isinstance(data, dict) or not data.get("available"):
        raise Unavailable("the GPU broker is unavailable")
    return data


def broker_status() -> dict:
    result = subprocess.run(["docker", "gpu", "status"], capture_output=True, text=True, timeout=10, check=True)
    status = json.loads(result.stdout)
    if not isinstance(status, dict) or not status.get("ok"):
        raise Unavailable("the GPU broker did not report its runtime state")
    return status


def argument(args: list[str], *names: str) -> str | None:
    for index, arg in enumerate(args):
        key, sep, value = arg.partition("=")
        if key in names:
            return value if sep else (args[index + 1] if index + 1 < len(args) else None)
    return None


def process_args(pid: int) -> list[str]:
    proc = Path("/proc") / str(pid)
    try:
        if not (proc / "exe").resolve(strict=True).name.startswith("llama-server"):
            return []
        return [part.decode(errors="replace") for part in (proc / "cmdline").read_bytes().split(b"\0") if part]
    except OSError:
        return []


def existing_server(status: dict, weights: Path, projector: Path | None = None) -> tuple[int, dict] | None:
    """Reuse a matching loopback server only when the broker verifies its resident CUDA process."""
    foreign = status.get("foreign_gpu_processes") or {}
    pids = {int(key.split("@", 1)[0]) for key in foreign if key.split("@", 1)[0].isdigit()}
    for pid in sorted(pids):
        args = process_args(pid)
        model_path = argument(args, "-m", "--model")
        if not model_path or Path(model_path).resolve() != weights.resolve():
            continue
        resident_projector = argument(args, "--mmproj")
        if projector is not None and (not resident_projector or Path(resident_projector).resolve() != projector):
            raise AccelerationConflict("The selected GGUF already has a server using a different vision projector.")
        identities = {key for key in foreign if key.startswith(f"{pid}@")}
        scope = {key.split("@", 1)[1] for key in identities}
        leased = any(lease.get("state") == "active" and identities <= set(lease.get("cuda_processes") or [])
                     and scope == set(lease.get("gpu_uuids") or []) for lease in status.get("leases") or [])
        if not leased or scope.intersection(status.get("unregistered_gpu_quarantine") or []):
            raise AccelerationConflict(f"The selected GGUF is already resident in llama-server PID {pid}, "
                                       "which has no usable GPU lease. Stop or re-lease that server before retrying.")
        requested = os.environ.get("FREEHAND_LLAMA_GPU_UUIDS")
        if requested and {gpu.strip() for gpu in requested.split(",")} != scope:
            raise AccelerationConflict("The selected model is already served on a different GPU scope.")
        host = argument(args, "--host") or "127.0.0.1"
        port = int(argument(args, "--port") or 8080)
        if host not in ("127.0.0.1", "localhost") or not 1 <= port <= 65535:
            raise AccelerationConflict("The selected GGUF is already served at a different address.")
        try:
            props = local_json(port, "/props")
            slots = local_json(port, "/slots", expected=list)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise AccelerationConflict(
                f"The selected GGUF already has a server on port {port} that is not ready.") from exc
        modes = (argument(args, "--spec-type") or "").split(",")
        if (Path(str(props.get("model_path") or "")).resolve() != weights.resolve()
                or "ngram-mod" not in modes or not isinstance(props.get("model_alias"), str)
                or not props.get("model_alias") or not slots
                or not all(slot.get("speculative") is True for slot in slots)):
            raise AccelerationConflict("The selected GGUF already has a server without verified speculative decoding.")
        return port, props
    return None


def managed_copies(status: dict, model: str) -> list[dict]:
    from freehand.contextwindow import tagged
    return [lane for lane in (status.get("parallel_pool") or {}).get("lanes", [])
            if lane.get("model") and tagged(lane["model"]) == tagged(model)]


def retire_idle_managed_copy(agent: Any, status: dict, model: str) -> None:
    """Transfer a selected idle Ollama model through its brokered unload API before loading the fast copy."""
    copies = managed_copies(status, model)
    if not copies:
        return
    if any(lane.get("in_flight") for lane in copies):
        raise Unavailable("Ollama is currently serving the selected model")
    report(agent, "Transferring the idle managed Ollama model to the accelerated backend.")
    agent._check_cancel()
    # Ollama's public broker retires its runner through the guarded lifecycle. An explicit unload does not
    # remove the model or change its cache policy; a later regular inference request can reload it.
    local_json(11434, "/api/generate", {"model": model, "keep_alive": 0, "stream": False}, timeout=30)
    deadline = time.monotonic() + 30
    while managed_copies(broker_status(), model):
        if time.monotonic() >= deadline:
            raise Unavailable("Ollama did not retire the idle model copy")
        agent._sleep(0.5)


def report(agent: Any, message: str, *, warning: bool = False) -> None:
    agent.log(message)
    observer = getattr(agent, "observe", None)
    if observer is not None:
        observer("local_inference", message=message, warning=warning)


@contextlib.contextmanager
def model_lock(agent: Any, weights: Path | None = None) -> Iterator[None]:
    """Bound waits for the same weights or for the direct CUDA device."""
    root = auth.home() / "local-inference" if weights is not None else Path.home() / ".cache/freehand/local-inference"
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.fsencode(weights.resolve())).hexdigest() if weights is not None else "direct-cuda"
    target = "the same local model" if weights is not None else "the local GPU"
    try:
        seconds = float(os.environ.get("FREEHAND_LOCAL_INFERENCE_LOCK_WAIT", "180"))
    except ValueError:
        seconds = 180.0
    deadline = time.monotonic() + seconds if seconds > 0 and math.isfinite(seconds) else float("inf")
    with (root / f"{key}.lock").open("a") as lock:
        waiting = False
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise AccelerationConflict(f"Another Freehand turn still holds the lock for {target} "
                                               f"after {seconds:g}s. Retry after that turn releases the backend.")
                if not waiting:
                    report(agent, f"Waiting for another Freehand turn using {target}.")
                    waiting = True
                agent._sleep(0.25)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def broker_lanes(status: dict) -> list[dict]:
    return [lane for lane in (status.get("parallel_pool") or {}).get("lanes", [])
            if lane.get("state") != "stopped" and lane.get("gpu_uuids")]


def gpu_scope(data: dict, files: list[Path], info: dict, context: int, *, status: dict | None = None) -> list[str]:
    if (data.get("inference_hold") or {}).get("active") or (data.get("gpu_health") or {}).get("admission_blocked"):
        raise Unavailable("the GPU broker is withholding CUDA admission")
    status = status or {}
    busy = set(data.get("unregistered_gpu_quarantine") or [])
    busy.update(status.get("unregistered_gpu_quarantine") or [])
    selected_devices = data.get("selected_gpu_ids") or []
    for lease in status.get("leases", data.get("active_leases")) or []:
        busy.update(lease.get("gpu_uuids") or selected_devices)
    for lane in broker_lanes(status):
        busy.update(lane["gpu_uuids"])
        busy.update(lane.get("observed_vram_mib_by_gpu") or {})
    capacities = {gpu["uuid"]: min(gpu["total_mib"], gpu.get("free_mib", gpu["total_mib"]))
                  for gpu in data.get("gpus") or []
                  if gpu.get("uuid") in selected_devices and gpu["uuid"] not in busy}
    requested = os.environ.get("FREEHAND_LLAMA_GPU_UUIDS")
    ordered = sorted(capacities, key=capacities.get, reverse=True)
    if requested:
        ordered = list(dict.fromkeys(value.strip() for value in requested.split(",") if value.strip()))
        if not ordered or any(gpu not in capacities for gpu in ordered):
            raise Unavailable("the requested GPU scope is unavailable for an exclusive lease")
    # Pick the smallest available scope likely to fit weights and the desired context. The actual memory fit
    # runs inside the exclusive reservation; no decision uses instantaneous free VRAM as a lease.
    weights = sum(path.stat().st_size for path in files) / MIB
    kv = kv_bytes_per_token(info, "q8_0") * context * num_parallel_slots() / MIB
    selected, capacity = [], 0
    for gpu in ordered:
        if capacities[gpu] <= 4096 and not requested:
            continue
        selected.append(gpu)
        capacity += max(0, capacities[gpu] - 4096)
        if capacity >= weights + kv and not requested:
            break
    if not selected or capacity < weights:
        raise Unavailable("there is no idle GPU scope with enough free memory for the model weights")
    return selected


def fit_binary(binary: str) -> str | None:
    configured = os.environ.get("FREEHAND_LLAMA_FIT_PARAMS")
    if configured:
        return shutil.which(os.path.expanduser(configured))
    return shutil.which(str(Path(binary).with_name("llama-fit-params"))) or shutil.which("llama-fit-params")


def shared_plan(discovered: dict, status: dict, model: str, weights: Path,
                info: dict, context: int) -> tuple[list[str], int] | None:
    """Select a positive single-GPU budget using outstanding promises. The broker makes admission final."""
    if (discovered.get("inference_hold") or {}).get("active") or (discovered.get("gpu_health") or {}).get(
            "admission_blocked"):
        raise Unavailable("the GPU broker is withholding CUDA admission")
    sharing = (discovered.get("lease_policy") or {}).get("sharing") or {}
    if not sharing.get("single_gpu"):
        return None
    copies = managed_copies(status, model)
    if any(lane.get("in_flight") for lane in copies):
        raise Unavailable("Ollama is currently serving the selected model")
    requested = {gpu.strip() for gpu in os.environ.get("FREEHAND_LLAMA_GPU_UUIDS", "").split(",") if gpu.strip()}
    if len(requested) > 1:
        return None
    reserve = int((discovered.get("parallel_pool") or {}).get("vram_reserve_mib") or 8192)
    quarantine = set(discovered.get("unregistered_gpu_quarantine") or [])
    quarantine.update(status.get("unregistered_gpu_quarantine") or [])
    leases = status.get("leases", discovered.get("active_leases")) or []
    model_mib = math.ceil(weights.stat().st_size / 1048576)
    lanes = broker_lanes(status)
    foreign = status.get("foreign_gpu_processes") or {}
    # The fit probe inside the lease measures the final weight, cache and graph allocation.
    kv = math.ceil(kv_bytes_per_token(info, "q8_0") * context * num_parallel_slots() / MIB)
    estimate = model_mib + kv + 8192
    candidates = []
    for gpu in discovered.get("gpus") or []:
        uuid = gpu.get("uuid")
        if (uuid not in (discovered.get("selected_gpu_ids") or []) or uuid in quarantine
                or requested and uuid not in requested):
            continue
        peers = [lease for lease in leases if not lease.get("gpu_uuids") or uuid in lease["gpu_uuids"]]
        if any(len(lease.get("gpu_uuids") or []) != 1 or lease.get("exclusive")
               or lease.get("state") == "revoking" or not lease.get("requested_mib") for lease in peers):
            continue
        reservations = []
        for lease in peers:
            promised = max(int(lease.get("committed_mib") or 0), int(lease.get("requested_mib") or 0))
            resident = sum(int(foreign.get(key) or 0) for key in lease.get("cuda_processes") or []
                           if key.endswith(f"@{uuid}"))
            reservations.append((promised, resident))
        for lane in lanes:
            resident = int((lane.get("observed_vram_mib_by_gpu") or {}).get(uuid) or 0)
            if uuid in lane["gpu_uuids"] or resident:
                promised = int((lane.get("reserved_mib_by_gpu") or {}).get(uuid, lane.get("reserved_mib") or 0))
                reservations.append((promised, resident))
        # Live free memory already excludes resident allocations. Count each outstanding promise once.
        total_capacity = int(gpu["total_mib"]) - sum(max(promised, resident) for promised, resident in reservations)
        live_capacity = int(gpu.get("free_mib", gpu["total_mib"])) - sum(
            max(0, promised - resident) for promised, resident in reservations)
        budget = min(min(total_capacity, live_capacity) - reserve, estimate)
        if budget >= model_mib + 4096:
            candidates.append((budget, uuid))
    if candidates:
        budget, uuid = max(candidates)
        return [uuid], budget
    return None


def broker_plan(discovered: dict, status: dict, model: str, files: list[Path], info: dict,
                context: int, fit: str | None) -> tuple[list[str], int]:
    if fit:
        plan = shared_plan(discovered, status, model, files[0], info, context)
        if plan is not None:
            return plan
    return gpu_scope(discovered, files, info, context, status=status), 0


def fit_memory(fit: str, args: list[str], context: int) -> tuple[int, int, int]:
    """Measure the weight, KV and graph allocation on the already-reserved CUDA device."""
    probe = [fit, "--fit-print", "on", "-c", str(context)]
    for flag in ("-m", "--device", "-ngl", "--split-mode", "-fa", "-np", "-b", "-ub", "-ctk", "-ctv",
                 "--lazy-mode"):
        value = argument(args, flag)
        if value is not None:
            probe.extend([flag, value])
    result = subprocess.run(probe, capture_output=True, text=True, timeout=35, check=True)
    rows = re.findall(r"^CUDA0\s+(\d+)\s+(\d+)\s+(\d+)\s*$", result.stdout, re.M)
    if len(rows) != 1:
        raise Unavailable("llama-fit-params did not report the reserved CUDA device's memory breakdown")
    return tuple(map(int, rows[0]))


def shared_worker(budget: int, native_context: int, fit: str, args: list[str]) -> None:
    """Run *inside* the foreground broker lease. Pin a measured fixed context before any weights are loaded."""
    margin = 4096  # CUDA runtime, speculative output, graph variability and rounding beyond the fit report.
    # -c carries the total slot pool (per-session context × FREEHAND_LLAMA_NUM_PARALLEL).
    context = int(argument(args, "-c") or 0) or native_context * num_parallel_slots()
    minimum = min(context, 4096 * num_parallel_slots())
    for _ in range(5):
        weights, kv, compute = fit_memory(fit, args, context)
        projected = weights + kv + compute + margin
        if projected <= budget:
            args[args.index("-c") + 1] = str(context)
            args[args.index("--fit") + 1] = "off"
            print(f"Shared GPU fit: {projected} MiB including margin / {budget} MiB reserved, {context} context",
                  flush=True)
            os.execv(args[0], args)
        remaining = budget - margin - weights - compute
        if not kv or remaining <= 0 or context == minimum:
            break
        adjusted = min(context - 256, context * remaining // kv)
        context = max(minimum, adjusted // 256 * 256)
    raise Unavailable("The model's measured GPU allocation exceeds the shared VRAM reservation")


def server_help(binary: str) -> str:
    # A capabilities probe must not initialize any unreserved CUDA device.
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}
    result = subprocess.run([binary, "--help"], env=env, capture_output=True, text=True, timeout=10, check=True)
    help_text = result.stdout + result.stderr
    required = ("ngram-mod", "--spec-ngram-mod-n-max", "--fit", "--jinja", "--device", "--slots")
    if not all(flag in help_text for flag in required):
        raise Unavailable("llama-server does not support the accelerated decoding profile")
    return help_text


def cuda_devices(binary: str, env: dict) -> dict[str, int]:
    probe = subprocess.run([binary, "--list-devices"], env=env, capture_output=True, text=True, timeout=10)
    rows = re.findall(r"^\s*(CUDA\d+):.*\(\d+ MiB, (\d+) MiB free\)", probe.stdout + probe.stderr, re.M)
    return {name: int(free) for name, free in rows} if probe.returncode == 0 else {}


def cuda_environment(binary: str) -> tuple[dict, dict[str, int]]:
    """Ollama installs its dynamically loaded CUDA backend beside its server libraries."""
    env = os.environ.copy()
    if requested := env.get("FREEHAND_LLAMA_GPU_UUIDS"):
        selected = ",".join(uuid.strip() for uuid in requested.split(",") if uuid.strip())
        if env.get("CUDA_VISIBLE_DEVICES", selected) != selected:
            raise Unavailable("the requested GPUs differ from the CUDA visibility mask")
        env["CUDA_VISIBLE_DEVICES"] = selected
    root = Path(binary).resolve().parent
    candidates = [env]
    if root.name == "ollama" and not env.get("GGML_BACKEND_PATH"):
        for backend in sorted(root.glob("cuda_v*/libggml-cuda.so"), reverse=True):
            library_path = os.pathsep.join(filter(None, (str(backend.parent), env.get("LD_LIBRARY_PATH"))))
            candidates.append({**env, "GGML_BACKEND_PATH": str(backend), "LD_LIBRARY_PATH": library_path})
    for candidate in candidates:
        if devices := cuda_devices(binary, candidate):
            return candidate, devices
    raise Unavailable("llama-server could not load a CUDA backend")


def cuda_topology() -> dict[str, bool]:
    """Read CUDA's integrated-memory attribute using the server's device visibility."""
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)):
        raise Unavailable("CUDA device topology is unavailable")
    topology = {}
    for ordinal in range(count.value):
        device, integrated = ctypes.c_int(), ctypes.c_int()
        if (driver.cuDeviceGet(ctypes.byref(device), ordinal)
                or driver.cuDeviceGetAttribute(ctypes.byref(integrated), 18, device)):  # CU_DEVICE_ATTRIBUTE_INTEGRATED
            raise Unavailable("CUDA device topology is unavailable")
        topology[f"CUDA{ordinal}"] = bool(integrated.value)
    return topology


def check_direct_copies(weights: Path) -> None:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        model_path = argument(process_args(int(proc.name)), "-m", "--model")
        if model_path and Path(model_path).resolve() == weights.resolve():
            raise AccelerationConflict(f"The selected GGUF is already running in llama-server PID {proc.name}.")


def ollama_has_model(model: str) -> bool:
    from freehand.contextwindow import tagged
    resident = local_json(11434, "/api/ps").get("models") or []
    target = tagged(model)
    return any(target in (tagged(str(entry.get("name") or "")), tagged(str(entry.get("model") or "")))
               for entry in resident)


def retire_direct_copy(agent: Any, model: str) -> None:
    if not ollama_has_model(model):
        return
    report(agent, "Waiting for Ollama to release the selected model for direct acceleration.")
    agent._check_cancel()
    # Ollama's scheduler waits for outstanding requests before expiring the runner.
    local_json(11434, "/api/generate", {"model": model, "keep_alive": 0, "stream": False})
    deadline = time.monotonic() + 15
    while ollama_has_model(model):
        if time.monotonic() >= deadline:
            raise Unavailable("Ollama is still serving the selected model")
        agent._sleep(0.5)


def host_memory() -> tuple[int, int]:
    meminfo = Path("/proc/meminfo").read_text()
    ram = {name: int(kib) // 1024 for name, kib in re.findall(r"^(MemTotal|MemAvailable):\s+(\d+) kB", meminfo, re.M)}
    total, available = ram["MemTotal"], ram["MemAvailable"]
    root = Path("/sys/fs/cgroup")
    group = re.search(r"^0::(/.*)$", Path("/proc/self/cgroup").read_text(), re.M)
    if group:
        directory = root / group[1].lstrip("/")
        for path in (directory, *directory.parents):
            if not path.is_relative_to(root):
                break
            limit_file = path / "memory.max"
            if limit_file.is_file() and (limit := limit_file.read_text().strip()).isdigit():
                current = int((path / "memory.current").read_text())
                inactive = re.search(r"^inactive_file (\d+)$", (path / "memory.stat").read_text(), re.M)
                reclaimable = min(current, int(inactive[1])) if inactive else 0
                total = min(total, int(limit) // MIB)
                available = min(available, max(0, int(limit) - current + reclaimable) // MIB)
    return total, min(total, available)


def kv_bytes_per_token(info: dict, cache: str) -> float:
    arch = info.get("general.architecture", "")
    recurrent = info.get(f"{arch}.attention.recurrent_layers")
    layers = (recurrent.count(False) if isinstance(recurrent, list) else info.get(f"{arch}.block_count"))
    heads, key, value = (info.get(f"{arch}.attention.{field}")
                         for field in ("head_count_kv", "key_length", "value_length"))
    if all(type(dimension) is int and dimension > 0 for dimension in (layers, heads, key, value)):
        return layers * heads * (key + value) * {"f16": 2, "q8_0": 1.0625, "q4_0": 0.5625}[cache]
    return 0


def direct_contexts(weights_mib: int, per_token: float, requested: int, trained: int,
                    ram: tuple[int, int], devices: dict[str, int], unified: dict[str, bool]) -> list[int]:
    total, available = ram
    dedicated = sum(max(0, free - DIRECT_GPU_RESERVE) for device, free in devices.items() if not unified[device])
    shared = [free for device, free in devices.items() if unified[device]]
    if not dedicated and shared:
        # A shared GPU can only draw from memory already reported as system RAM.
        available = min(available, max(shared))
    if available < DIRECT_RAM_RESERVE + 1024 or not any(free > DIRECT_GPU_RESERVE for free in devices.values()):
        raise Unavailable("there is insufficient free RAM or GPU memory for direct acceleration")
    if weights_mib > total + dedicated - DIRECT_RAM_RESERVE:
        raise Unavailable("the model weights exceed system RAM plus available dedicated VRAM")
    budget = available + dedicated - DIRECT_RAM_RESERVE
    # Full residency beyond this estimate is optional with mmap. llama.cpp fits actual placement and graph buffers.
    resident_context = int(max(0, budget - weights_mib) * MIB / per_token) if per_token else 0
    automatic = min(trained or 65536, max(65536, resident_context // 4096 * 4096))
    target = requested if requested and requested != trained else automatic
    minimum = min(target, 4096)
    candidates = [target]
    while candidates[-1] > minimum:
        candidates.append(max(minimum, candidates[-1] // 2))
    return [tokens for tokens in candidates if tokens == minimum or tokens * per_token <= budget * MIB]


def direct_batch_size(weights_mib: int, kv_mib: float | None, ram_available: int,
                      devices: dict[str, int], unified: dict[str, bool]) -> int:
    if kv_mib is None:
        return 64
    dedicated = [max(0, free - DIRECT_GPU_RESERVE) for device, free in devices.items() if not unified[device]]
    shared = max((free - DIRECT_GPU_RESERVE for device, free in devices.items() if unified[device]), default=0)
    shared = max(0, min(shared, ram_available - DIRECT_RAM_RESERVE))
    # Use accelerator memory for the compute estimate. CPU-backed weights are left to llama.cpp's fit.
    slack = min(max(dedicated + [shared]), sum(dedicated) + shared - weights_mib - kv_mib)
    for margin, batch in ((16384, 512), (8192, 256), (4096, 128)):
        if slack >= margin:
            return batch
    return 64


def launch_args(binary: str, help_text: str, files: list[Path], model: str, context: int, port: int,
                scope: list[str], projector_type: str = "", *, direct_cache: str = "",
                direct_batch: int = 64, cpu_projector: bool = False) -> list[str]:
    # The broker exposes the reserved UUIDs as local CUDA device ordinals.
    devices = ",".join(scope if direct_cache else [f"CUDA{i}" for i in range(len(scope))])
    slots = 1 if direct_cache else num_parallel_slots()
    batch, ubatch = (direct_batch, direct_batch) if direct_cache else (4096, 1024)
    # The verifier adds the sampled token to the same batch as the draft.
    draft_max = min(64, batch - 1, ubatch - 1, (context - 1) if context else 64)
    if draft_max < 1 or (draft_max < 48 and "--spec-ngram-mod-n-min" not in help_text):
        raise Unavailable("the requested context or batch is too small for speculative decoding")
    cache = direct_cache or "q8_0"
    args = [binary, "-m", str(files[0]), "--alias", model, "--device", devices,
            "-ngl", "auto" if direct_cache else "all", "--split-mode", "layer",
            "--fit", "on", "-fa", "on", "-c", str(context * slots), "-np", str(slots),
            "-b", str(batch), "-ub", str(ubatch),
            "-ctk", cache, "-ctv", cache, "--spec-type", "ngram-mod", "--spec-ngram-mod-n-max", str(draft_max),
            "--jinja", "--metrics", "--slots", "--no-context-shift", "--host", "127.0.0.1", "--port", str(port)]
    if draft_max < 48:
        args.extend(["--spec-ngram-mod-n-min", str(draft_max)])
    if direct_cache:
        margins = [DIRECT_GPU_RESERVE] * len(scope)
        if len(files) == 2 and not cpu_projector:
            # The projector loads after the main model fit and uses the first device's remaining space.
            margins[0] += math.ceil(files[1].stat().st_size / MIB) + 512
        args.extend(["--fit-target", ",".join(map(str, margins))])
        if "--load-mode" in help_text:
            args.extend(["--load-mode", "mmap"])
        if "--cache-ram" in help_text:
            args.extend(["--cache-ram", "0"])
    if "--lazy-mode" in help_text:
        args.extend(["--lazy-mode", "on" if direct_cache else "off"])
    if len(files) == 2:
        args.extend(["--mmproj", str(files[1])])
        if cpu_projector:
            args.append("--no-mmproj-offload")
        if projector_type.startswith(("qwen2vl", "qwen2.5vl", "qwen25vl", "qwen3vl")):
            if "--image-min-tokens" in help_text:
                args.extend(["--image-min-tokens", "1024"])
    return args


def verify_vision(props: dict, info: dict) -> None:
    if info.get("freehand.requires_vision") and (props.get("modalities") or {}).get("vision") is not True:
        raise Unavailable("llama-server did not initialize the model's vision capability")


def effective_config(cfg: dict, url: str, props: dict, model_alias: str | None = None) -> dict:
    """Use the running template's supported effort and context while preserving the saved model selection."""
    actual = props.get("default_generation_settings", {}).get("n_ctx")
    if type(actual) is not int or actual <= 0:
        raise Unavailable("llama-server did not report its context window")
    output = min(int(cfg.get("max_output_tokens") or 32768), max(1, actual // 4))
    effective = {**cfg, "api_base": url + "/v1", "context_window": actual, "max_output_tokens": output}
    from freehand.modelmetadata import LEVELS
    caps = props.get("chat_template_caps") or {}
    levels = [level for level in caps.get("reasoning_effort_levels", []) if level in LEVELS]
    rejected = caps.get("reasoning_effort_rejected", [])
    extra = dict(cfg.get("request_extra") or {})
    effort = extra.get("reasoning_effort", cfg.get("reasoning_effort"))
    if effort and effort not in ("none", "off"):
        if levels:
            fitted = session.fit_effort(effort, levels)
        elif effort in rejected:
            fitted = None
        else:
            fitted = effort
        effective["reasoning_effort"] = fitted
        if "reasoning_effort" in extra:
            if fitted is None:
                extra.pop("reasoning_effort")
            else:
                extra["reasoning_effort"] = fitted
    if model_alias and model_alias != cfg["model"]:
        extra["model"] = model_alias
    for key in ("max_tokens", "max_completion_tokens"):
        if type(extra.get(key)) is int and extra[key] > 0:
            extra[key] = min(extra[key], output)
    if extra or "request_extra" in cfg:
        effective["request_extra"] = extra
    return effective


def prompt_tokens(port: int, agent: Any, items: list[dict] | None = None) -> int | None:
    """Count the formatted text request on the resident model without running inference."""
    try:
        if items is not None:
            agent = copy.copy(agent)
            agent.items = items
        body = agent.provider.body(agent)
        if any(isinstance(part, dict) and part.get("type") == "image_url"
               for message in body["messages"] if isinstance(message.get("content"), list)
               for part in message["content"]):
            return None
        prompt = local_json(port, "/apply-template", body, timeout=5).get("prompt")
        if not isinstance(prompt, str):
            return None
        data = local_json(port, "/tokenize", {"content": prompt, "add_special": True}, timeout=5)
        tokens = data.get("tokens")
        return len(tokens) if isinstance(tokens, list) and tokens else None
    except (OSError, http.client.HTTPException, AttributeError, KeyError, TypeError, ValueError):
        return None


def close(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    # The supervisor observes EOF even when Freehand exits without running its finally blocks.
    if process.stdin is not None:
        process.stdin.close()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=20)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def loopback_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start_server(agent: Any, command: list[str], env: dict | None = None) -> subprocess.Popen:
    with (agent.log_dir / "local-inference.log").open("ab") as log:
        return subprocess.Popen([sys.executable, "-m", "freehand.local_inference", *command],
                                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)


def wait_for_server(agent: Any, process: subprocess.Popen, port: int, model: str, info: dict,
                    scope: list[str] = (), owner: str = "") -> dict:
    deadline = time.monotonic() + 185
    while time.monotonic() < deadline:
        agent._check_cancel()
        if (status := process.poll()) is not None:
            detail = " or GPU admission" if owner else ""
            raise StartupFailed(f"llama-server{detail} exited during startup (status {status})")
        try:
            healthy = local_json(port, "/health").get("status") == "ok"
        except (OSError, http.client.HTTPException, ValueError):
            healthy = False
        if healthy:
            props = local_json(port, "/props")
            verify_vision(props, info)
            actual = props.get("default_generation_settings", {}).get("n_ctx")
            if props.get("model_alias") != model or type(actual) is not int or actual <= 0:
                raise Unavailable("llama-server did not report the selected model and context")
            slots = local_json(port, "/slots", expected=list)
            if not slots or not all(slot.get("speculative") is True for slot in slots):
                raise Unavailable("the model did not initialize speculative decoding")
            if not owner:
                if ollama_has_model(model):
                    raise Unavailable("Ollama reloaded the selected model during direct acceleration startup")
                return props
            leases = discovery().get("active_leases") or []
            if any(lease.get("owner") == owner and lease.get("state") == "active"
                   and set(lease.get("gpu_uuids") or []) == set(scope) for lease in leases):
                if managed_copies(broker_status(), model):
                    raise Unavailable("Ollama still has a managed copy of the selected model resident")
                return props
        agent._sleep(1)
    raise StartupFailed("llama-server did not become ready")


def launch_direct(agent: Any, binary: str, help_text: str, files: list[Path], model: str, info: dict,
                  requested: int, trained: int) -> tuple[subprocess.Popen, int, dict]:
    if not sys.platform.startswith("linux"):
        raise Unavailable("direct acceleration requires Linux with a CUDA device")
    if "--fit-target" not in help_text:
        raise Unavailable("llama-server cannot reserve a CUDA memory margin")
    cache = os.environ.get("FREEHAND_LLAMA_KV_TYPE", "f16")
    if cache not in ("f16", "q8_0", "q4_0"):
        raise Unavailable("FREEHAND_LLAMA_KV_TYPE must be f16, q8_0, or q4_0")
    env, devices = cuda_environment(binary)
    env.setdefault("GGML_NO_BACKTRACE", "1")
    topology = subprocess.run([sys.executable, "-m", "freehand.local_inference", "--cuda-topology"],
                              env=env, capture_output=True, check=True, timeout=10)
    unified = json.loads(topology.stdout)
    if not devices.keys() <= unified.keys():
        raise Unavailable("llama-server and CUDA disagree on visible device topology")
    retire_direct_copy(agent, model)
    weights_mib = math.ceil(sum(file.stat().st_size for file in files) / MIB)
    per_token = kv_bytes_per_token(info, cache)
    check_direct_copies(files[0])
    ram = host_memory()
    devices = cuda_devices(binary, env)
    contexts = direct_contexts(weights_mib, per_token, requested, trained, ram, devices, unified)
    projector_mib = math.ceil(files[1].stat().st_size / MIB) if len(files) == 2 else 0
    batch_ceiling = None
    while contexts:
        context = contexts[0]
        agent._check_cancel()
        scope = sorted((device for device, free in devices.items() if free > DIRECT_GPU_RESERVE),
                       key=devices.get, reverse=True)
        cpu_projector = (projector_mib > 0 and devices[scope[0]] < DIRECT_GPU_RESERVE + projector_mib + 1536
                         and "--no-mmproj-offload" in help_text)
        kv_mib = context * per_token / MIB if per_token else None
        batch = direct_batch_size(weights_mib, kv_mib, ram[1], devices, unified)
        if batch_ceiling is not None:
            batch = min(batch, batch_ceiling)
        port = loopback_port()
        args = launch_args(binary, help_text, files, model, context, port, scope,
                           info.get("clip.projector_type", ""), direct_cache=cache, direct_batch=batch,
                           cpu_projector=cpu_projector)
        vram = sum(devices[device] for device in scope if not unified[device])
        shared = ", plus shared GPU memory" if any(unified[device] for device in scope) else ""
        report(agent, f"Trying direct llama.cpp with {context:,} context tokens "
                      f"({ram[1]:,} MiB available system RAM, {vram:,} MiB free dedicated VRAM{shared}, "
                      f"batch {batch}).")
        process = start_server(agent, args, env)
        ready = False
        try:
            props = wait_for_server(agent, process, port, model, info)
            if Path(str(props.get("model_path") or "")).resolve() != files[0].resolve():
                raise AccelerationConflict("The direct server reported a different GGUF.")
            ready = True
            return process, port, props
        except StartupFailed as exc:
            if batch > 64:
                batch_ceiling = batch // 2
            else:
                contexts.pop(0)
            if not contexts:
                raise
            report(agent, f"Direct llama.cpp startup at {context:,} context tokens with batch {batch} failed ({exc}).",
                   warning=True)
        finally:
            if not ready:
                close(process)
        if ollama_has_model(model):
            raise Unavailable("Ollama reloaded the selected model during direct acceleration startup")
        check_direct_copies(files[0])
        ram, devices = host_memory(), cuda_devices(binary, env)
        fit = direct_contexts(weights_mib, per_token, context, trained, ram, devices, unified)
        contexts = [tokens for tokens in contexts if tokens in fit]
    raise Unavailable("direct llama.cpp did not become ready")


def supervise(command: list[str]) -> int:
    """A foreground broker invocation whose lifetime is tied to its parent's pipe."""
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    # The broker handles SIGINT itself and releases the lease after stopping its child. The supervisor waits
    # for that cleanup, even if Freehand was killed or another thread was interrupted during server startup.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    def watch_parent() -> None:
        os.read(sys.stdin.fileno(), 1)
        if child.poll() is None:
            os.killpg(os.getpgrp(), signal.SIGINT)
            try:
                child.wait(timeout=25)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgrp(), signal.SIGKILL)

    threading.Thread(target=watch_parent, daemon=True).start()
    return child.wait()


@contextlib.contextmanager
def accelerated(agent: Any) -> Iterator[None]:
    """Use a temporary endpoint for a whole agent turn, including its tool and compaction calls."""
    cfg = agent.cfg
    if (getattr(agent, "transfer_origin", None) or not session.uses_ollama(cfg) or not cfg.get("model") or cfg.get("auth") != "none" or fcntl is None
            or os.environ.get("FREEHAND_LOCAL_INFERENCE", cfg.get("local_inference", "auto")) != "auto"
            or (cfg.get("request_extra") or {}).get("model")):
        yield
        return
    workflow_scope = getattr(agent, "workflow_scope", None)
    if workflow_scope is not None and workflow_scope(cfg["api_base"]):
        yield
        return
    model = str(cfg["model"])
    binary = None
    files: list[Path] = []
    info: dict = {}
    try:
        files, info = model_files(model)
        arch = str(info.get("general.architecture") or "")
        binary = server_binary(arch)
    except (Unavailable, OSError, http.client.HTTPException, ValueError, KeyError, TypeError,
            AttributeError) as exc:
        report(agent, f"Accelerated local inference unavailable ({exc}); using Ollama.", warning=True)
    if not binary:
        yield
        return
    process = None
    effective = None
    previous_counter = getattr(agent, "measure_context", None)
    locks = contextlib.ExitStack()
    try:
        try:
            help_text = server_help(binary)
            if arch in ARCH_BACKEND_HINTS and not _binary_knows_arch(binary, arch):
                raise Unavailable(f"{arch} needs a llama.cpp backend newer than the stock build; "
                                  "install a backend package or set FREEHAND_LLAMA_SERVER")
            weights = files[0].resolve()
            projector = files[1].resolve() if len(files) == 2 else None
            trained = info.get(f"{arch}.context_length")
            trained = trained if type(trained) is int and trained > 0 else 0
            requested = cfg.get("context_window")
            requested = requested if type(requested) is int and requested > 0 else 0
            if requested and trained:
                requested = min(requested, trained)
            resident = None
            try:
                discovered = discovery()
            except BrokerAbsent:
                locks.enter_context(model_lock(agent, weights))
                locks.enter_context(model_lock(agent))
                process, port, props = launch_direct(agent, binary, help_text, files, model, info, requested, trained)
                effective = effective_config(cfg, f"http://127.0.0.1:{port}", props)
            else:
                status = broker_status()
                resident = existing_server(status, weights, projector)
                if resident is None:
                    # A resident broker-managed server can be shared without waiting for its owner.
                    locks.enter_context(model_lock(agent, weights))
                    discovered, status = discovery(), broker_status()
                    resident = existing_server(status, weights, projector)
            if resident is not None:
                port, props = resident
                try:
                    verify_vision(props, info)
                except Unavailable as exc:
                    raise AccelerationConflict(str(exc)) from exc
                effective = effective_config(cfg, f"http://127.0.0.1:{port}", props, props["model_alias"])
                report(agent, f"Reusing broker-leased llama.cpp on port {port} for {model}.")
            if effective is None:
                fit = fit_binary(binary)
                target = requested or trained or 8192
                scope, budget = broker_plan(discovered, status, model, files, info, target, fit)
                if managed_copies(status, model):
                    retire_idle_managed_copy(agent, status, model)
                    # Discovery is refreshed after the broker retires the selected model. Other lease holders
                    # may have changed while that transition was pending.
                    discovered, status = discovery(), broker_status()
                    scope, budget = broker_plan(discovered, status, model, files, info, target, fit)
                    plan = shared_plan(discovered, status, model, files[0], info,
                                       requested or trained or 8192) if fit else None
                    if plan:
                        scope, budget = plan
                    else:
                        scope, budget = gpu_scope(discovered, files, info, requested or trained or 8192), 0
                # A request for the full native window can use llama.cpp's automatic memory fit.
                context = 0 if requested == trained else requested
                port = loopback_port()
                owner = f"freehand-local-{os.getpid()}-{port}"
                url = f"http://127.0.0.1:{port}"
                ready = shlex.join([sys.executable, "-c", "import urllib.request; "
                                    f"urllib.request.urlopen('{url}/health', timeout=2).close()"])
                command = ["docker", "gpu", "run", "--owner", owner, "--justification",
                           f"Freehand local inference ({model})", "--expected-duration", "1800",
                           "--ready-timeout", "180", "--ready-command", ready]
                command.extend(["--vram-mib", str(budget)] if budget else ["--exclusive"])
                for gpu in scope:
                    command.extend(["--gpu", gpu])
                args = launch_args(binary, help_text, files, model, context, port, scope,
                                   info.get("clip.projector_type", ""))
                if budget:
                    # Keep a multimodal projector on the CPU in shared mode, outside the GPU graph's measured budget.
                    if len(files) == 2:
                        if "--no-mmproj-offload" not in help_text:
                            raise Unavailable("Shared multimodal loading requires CPU projector support")
                        args.append("--no-mmproj-offload")
                    args = [sys.executable, "-m", "freehand.local_inference", "--shared-worker", str(budget),
                            str(trained or requested or 8192), fit, "--", *args]
                command.extend(["--", *args])
                allocation = f" ({budget:,} MiB shared GPU reservation)" if budget else ""
                report(agent, f"Starting accelerated local inference for {model}{allocation}.")
                process = start_server(agent, command)
                props = wait_for_server(agent, process, port, model, info, scope, owner)
                effective = effective_config(cfg, url, props)
        except AccelerationConflict:
            raise
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError,
                subprocess.SubprocessError) as exc:
            if process is not None:
                close(process)
                process = None
            report(agent, f"Accelerated local inference unavailable ({exc}); using Ollama.", warning=True)
        if effective is not None:
            report(agent, f"Using llama.cpp ngram-mod with {effective['context_window']:,} context tokens.")
            if effective.get("reasoning_effort") != cfg.get("reasoning_effort"):
                agent.log(f"Template reasoning effort: {cfg.get('reasoning_effort')} → "
                          f"{effective.get('reasoning_effort') or 'default'}.")
            agent.cfg = effective
            agent.measure_context = lambda request, items=None: prompt_tokens(port, request, items)
            agent.accelerated_endpoint = {"api_base": effective["api_base"], "source": cfg["api_base"],
                                          "model": model, "alias": props["model_alias"],
                                          "weights": str(weights)}
        yield
    finally:
        agent.cfg = cfg
        agent.measure_context = previous_counter
        agent.accelerated_endpoint = None
        try:
            if process is not None:
                close(process)
        finally:
            locks.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["--cuda-topology"]:
        try:
            print(json.dumps(cuda_topology()))
        except (Unavailable, OSError) as exc:
            sys.exit(str(exc))
        sys.exit(0)
    if sys.argv[1:2] == ["--shared-worker"]:
        try:
            shared_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[6:])
        except (Unavailable, OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"Shared GPU preflight: {exc}", file=sys.stderr)
            sys.exit(1)
    sys.exit(supervise(sys.argv[1:]))
