"""Read recent turn observations from the private session journals."""

import json
import math
import os
from pathlib import Path
import stat

from freehand import session

TAIL_BYTES = 128 * 1024


def _events(directory: Path):
    log = directory / "log"
    path = log / "journal.jsonl"
    if directory.is_symlink() or log.is_symlink() or path.is_symlink():
        return
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        with os.fdopen(os.open(path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                return
            start = max(0, info.st_size - TAIL_BYTES)
            stream.seek(start)
            lines = stream.read(TAIL_BYTES).splitlines()
    except OSError:
        return
    for line in reversed(lines[1:] if start else lines):
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("kind") != "run_outcome":
                continue
            status, model, provider = (row[key] for key in ("status", "model", "provider"))
            start_turn, end_turn = row["start_turn"], row["turn"]
            elapsed, timestamp = row["elapsed_s"], row["ts"]
            if (not all(isinstance(part, str) and len(part) <= 240 for part in (status, model, provider))
                    or type(start_turn) is not int or type(end_turn) is not int or not 0 <= start_turn <= end_turn
                    or type(elapsed) not in (int, float) or type(timestamp) not in (int, float)
                    or not math.isfinite(elapsed) or not 0 <= timestamp <= 8_640_000_000
                    or elapsed < 0):
                continue
            yield dict(session=directory.name, status=status, model=model, provider=provider,
                       start_turn=start_turn, turn=end_turn, elapsed_s=elapsed, observed_at=timestamp)
        except (ValueError, KeyError, OverflowError, RecursionError):
            continue


def recent():
    root = session.sessions_dir()
    runs = []
    for record in session.all_sessions()[:12]:
        runs.extend(_events(root / record["id"]))
    return sorted(runs, key=lambda row: row["observed_at"], reverse=True)[:20]
