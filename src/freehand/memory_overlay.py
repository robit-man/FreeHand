"""Read a qualified Neural Commits overlay using the operator's research Python."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def snapshot() -> dict | None:
    configured = os.environ.get("FREEHAND_NEURAL_COMMITS_STORE")
    if not configured:
        return None
    root = Path(configured).expanduser().absolute()
    ref = os.environ.get("FREEHAND_NEURAL_COMMITS_REF", "main")
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", ref):
        raise ValueError("Invalid Neural Commits branch name.")
    if root.is_symlink() or not root.is_dir() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("The Neural Commits store must be private and owned by this account.")
    if (root / "refs").is_symlink():
        raise ValueError("The Neural Commits refs directory must be local to the store.")
    fd = os.open(root / "refs" / ref, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        pin = stream.read(65537)
    if len(pin) > 65536:
        raise ValueError("The Neural Commits reference exceeds its size limit.")
    python = os.environ.get("FREEHAND_NEURAL_COMMITS_PYTHON", sys.executable)
    return _compute(python, str(root), ref, pin)


@lru_cache(maxsize=8)
def _compute(python: str, root: str, ref: str, pin: bytes) -> dict:
    result = subprocess.run([python, str(Path(__file__).resolve()), root, ref], input=pin,
                            capture_output=True, timeout=30, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    if result.returncode:
        if result.stderr.startswith(b"Missing research dependencies"):
            raise ValueError("Point FREEHAND_NEURAL_COMMITS_PYTHON at a Python with neural_commits and NumPy.")
        raise ValueError("Could not verify or compare the active Neural Commits overlay.")
    return json.loads(result.stdout)


def output_deltas(a, b, core, bias):
    """Compare output rows of B ΔM A and the signed per-output offsets B Δc."""
    import numpy as np

    factors = b @ core
    gram = a @ a.T
    squared = np.einsum("ij,ij->i", factors @ gram, factors)
    return np.sqrt(np.maximum(squared, 0)), b @ bias


def compare(root: Path, ref: str, pin: dict) -> dict:
    import numpy as np
    from neural_commits.codecs import id_hex, tensor_values
    from neural_commits.store import Store, read_at

    store = Store(root)
    if store.ref(ref) != pin:
        raise ValueError("The Neural Commits reference advanced.")
    head = pin["head"]
    after = store.graph(head)
    store._allowed(after)
    parent = next(iter(after.objects[head]["parents"]), None)
    before_id, transition = parent, "parent"
    if event := pin.get("event"):
        try:
            journal = read_at(root / "journal", id_hex(event))
        except FileNotFoundError:
            journal = None
        if journal and journal["to_ref"] == pin and journal["branch"] == ref:
            before_id, transition = journal["from_ref"]["head"], "previous ref"
    result = dict(ref=ref, epoch=pin["epoch"], head=head, before=before_id, transition=transition, sites=[])
    if not before_id:
        return result
    before = store.graph(before_id)
    norms = {change["id"]: change["changes"] for change in store.diff(before_id, head)["changed"]}

    def tensor(graph, key):
        obj = graph.objects[key]
        return np.asarray(tensor_values(obj), dtype=np.float64).reshape(obj["shape"])

    for site, left, right in zip(after.binding["sites"], before.state["sites"], after.state["sites"]):
        changes = norms.get(site["id"])
        if not changes:
            continue
        rows, count = [], 0
        if "M" in changes or "c" in changes:
            core = tensor(after, right["M"]) - tensor(before, left["M"])
            bias = tensor(after, right["c"]) - tensor(before, left["c"])
            weights, offsets = output_deltas(tensor(after, site["A"]), tensor(after, site["B"]), core, bias)
            changed = np.flatnonzero((weights > 0) | (offsets != 0))
            largest = sorted(changed, key=lambda row: max(weights[row], abs(offsets[row])), reverse=True)[:12]
            rows = [dict(output=int(row), weight_l2=float(weights[row]), bias_delta=float(offsets[row]))
                    for row in largest]
            count = int(changed.size)
        result["sites"].append(dict(id=site["id"], module=site["module"], tensors=changes,
                                    changed=count, outputs=site["output"], rows=rows))
    return result


if __name__ == "__main__":
    try:
        print(json.dumps(compare(Path(sys.argv[1]), sys.argv[2], json.load(sys.stdin)), allow_nan=False))
    except ImportError:
        sys.exit("Missing research dependencies")
