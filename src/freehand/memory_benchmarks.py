"""List completed Neural Commits benchmark reports from the user's Freehand home."""

import json
import math
import os
import re
import stat

from freehand.runtime.auth import home

SCHEMA = "freehand-neural-benchmark/v1"
MAX_BYTES = 128 * 1024
MAX_REPORTS = 20


def _text(row, key):
    value = row[key]
    if not isinstance(value, str) or not 1 <= len(value) <= 200 or not value.isprintable():
        raise ValueError(key)
    return value


def _integer(row, key, low, high):
    value = row[key]
    if type(value) is not int or not low <= value <= high:
        raise ValueError(key)
    return value


def _boolean(row, key):
    value = row[key]
    if type(value) is not bool:
        raise ValueError(key)
    return value


def _rows(report, key, parse, low=0):
    rows = report.get(key, [])
    if not isinstance(rows, list) or not low <= len(rows) <= 100:
        raise ValueError(key)
    return [parse(row) for row in rows]


def _comparison(row):
    total = _integer(row, "total", 1, 10_000_000)
    return dict(label=_text(row, "label"), total=total, frozen=_integer(row, "frozen", 0, total),
                active=_integer(row, "active", 0, total))


def _check(row):
    return {**_comparison(row), "exact": _boolean(row, "exact")}


def _output(row):
    weight, bias = row["weight_l2"], row["bias_delta"]
    if (type(weight) not in (int, float) or type(bias) not in (int, float)
            or not 0 <= weight <= 1e20 or not math.isfinite(bias) or abs(bias) > 1e20):
        raise ValueError("output")
    return dict(label=_text(row, "label"), weight_l2=weight, bias_delta=bias)


def _report(path):
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    if path.is_symlink():
        raise ValueError("report link")
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("report file")
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("report size")
    report = json.loads(raw)
    head = _text(report, "revision")
    if report["schema"] != SCHEMA or not re.fullmatch(r"sha256:[a-f0-9]{64}", head):
        raise ValueError("report schema or revision")
    return dict(title=_text(report, "title"), model=_text(report, "model"), scope=_text(report, "scope"),
                revision=head, finished_at=_integer(report, "finished_at", 0, 8_640_000_000_000_000),
                site=_text(report, "site") if "site" in report else "",
                cold_cache=_boolean(report, "cold_cache"),
                processes=_integer(report, "processes", 1, 10_000),
                runs=_rows(report, "runs", _comparison, low=1), breakdown=_rows(report, "breakdown", _comparison),
                controls=_rows(report, "controls", _check), rollback=_rows(report, "rollback", _check),
                outputs=_rows(report, "outputs", _output))


def catalog():
    root = home() / "neural-benchmarks"
    if root.is_symlink() or not root.is_dir():
        return {"reports": [], "skipped": 0}
    files = sorted(root.glob("*.json"), reverse=True)[:MAX_REPORTS]
    reports = []
    for path in files:
        try:
            reports.append(_report(path))
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
            continue
    reports.sort(key=lambda report: report["finished_at"], reverse=True)
    return {"reports": reports, "skipped": len(files) - len(reports)}
