"""Read-only Neural Commits views for the interactive terminal."""
from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from rich.console import Group
from rich.table import Table
from rich.text import Text

from freehand import hooks, memory_native, memory_overlay, memory_transfer
from freehand.memory import MemoryError
from freehand.ui import clean

if TYPE_CHECKING:
    from freehand.ui import Interactive


def _summary(title: str, fields: list[tuple[str, str]]) -> Table:
    table = Table(title=Text(title), box=None, show_header=False, padding=(0, 1))
    table.add_column(style="dim")
    table.add_column()
    for name, value in fields:
        table.add_row(name, Text(clean(value)))
    return table


def _claim(revision: dict) -> Table:
    claim, before = revision["claim"], revision["before"]
    value = claim["value"]
    if before and before["value"] != value:
        value = f"{before['value']} → {value}"
    fields = [("State", _stage(revision)), ("Value", value), ("Verification", claim["status"]),
              ("Revision", revision["id"]), ("Parent", revision["parent"] or "First revision"),
              ("Evidence", claim["evidence_digest"]), ("Source", claim["source"])]
    if revision["active"]:
        fields.insert(1, ("Active epoch", str(revision["epoch"])))
    if claim.get("projector"):
        fields.append(("Projector", claim["projector"]))
    return _summary(clean(claim["scope"]), fields)


def _stage(revision: dict) -> str:
    return "Active" if revision["active"] else "Approved" if revision["approved"] else "Staged"


def _overlay(overlay: dict) -> Group:
    tables = [_summary("Native overlay", [("Branch", overlay["ref"]), ("Epoch", str(overlay["epoch"])),
                                          ("Head", overlay["head"]), ("Compared with", overlay["before"] or "Genesis")])]
    for site in overlay["sites"]:
        table = Table(title=Text(clean(f"{site['module']} · {site['changed']}/{site['outputs']} outputs")),
                      caption="Changed tensors: " + ", ".join(site["tensors"]), box=None, padding=(0, 1))
        for column in ("Output", "Weight Δ L2", "Bias Δ"):
            table.add_column(column, justify="right")
        for row in site["rows"]:
            table.add_row(str(row["output"]), f"{row['weight_l2']:.4g}", f"{row['bias_delta']:+.4g}")
        tables.append(table)
    return Group(*tables)


def _transfer_state(engine: dict) -> str:
    if engine.get("state") == "available":
        return f"{engine['model']} · {engine['context']:,} context · {engine['approved']} approved"
    if engine.get("state") == "trial":
        return f"{engine['model']} · {engine['context']:,} context · qualification trial"
    return {
        "bridge_unavailable": "Bridge unavailable",
        "disabled": "Disabled",
    }.get(engine.get("state"), "Recording run references")


def _transfer(data: dict) -> Group:
    engine = data.get("engine") or {}
    panels = [_summary("Behavior transfer", [("Engine", _transfer_state(engine))])]
    for review in engine.get("verification", []):
        status = review["status"].replace("_", " ").capitalize()
        receipt = review.get("receipt") or {}
        details = [("Status", status), ("Session", review["session"])]
        progress = review.get("progress") or {}
        arm, completed, total = (progress.get(key) for key in ("arm", "completed", "total"))
        if arm in ("frozen", "text", "native") and type(completed) is int and completed >= 0:
            limit = f" of {total}" if type(total) is int and total > completed else ""
            details.append(("Progress", f"{completed}{limit} evaluations completed · {arm.capitalize()} running"))
        if revision := review.get("revision"):
            details.append(("Revision", revision))
        if reason := receipt.get("reason") or review.get("code"):
            details.append(("Reason", reason.replace("_", " ").capitalize()))
        scores = receipt.get("rows", [])
        if scores:
            details.append(("Cold cases", f"{len(scores)} / {receipt.get('scheduled', len(scores))}"))
            for arm in ("frozen", "text", "native"):
                correct = sum(row[arm]["correct"] for row in scores)
                tools = sum(row[arm]["tool_calls"] for row in scores)
                seconds = [row[arm].get("elapsed_s") for row in scores]
                duration = f" · {sum(seconds):.1f} s" if all(value is not None for value in seconds) else ""
                details.append((arm.capitalize(), f"{correct}/{len(scores)} correct · {tools} tool calls{duration}"))
        panels.append(_summary("Independent verification", details))
    for run in data["runs"]:
        activation = run.get("activation")
        if not activation:
            continue
        positioned = activation.get("position_edit")
        peaks = (positioned or activation)["peaks"]
        if not peaks:
            continue
        title = clean(activation["site"])
        if positioned:
            title += f" · {positioned['count']} prompt positions"
        channels = Table(title=Text(title), box=None, padding=(0, 1))
        if positioned:
            channels.add_column("Position", justify="right")
        channels.add_column("Channel", justify="right")
        channels.add_column("Activation Δ", justify="right")
        channels.add_column("Magnitude")
        peak = max(abs(row["delta"]) for row in peaks)
        for row in peaks:
            delta = row["delta"]
            width = round(16 * abs(delta) / peak) if peak else 0
            coordinates = (str(row["position"] + 1), str(row["channel"])) if positioned else (str(row["channel"]),)
            channels.add_row(*coordinates, f"{delta:+.4g}", Text("█" * width, "green" if delta > 0 else "red"))
        panels.append(_summary("Recent application", [("Session", run["session"]), ("Revision", run["revision"])]))
        panels.append(channels)
        break
    return Group(*panels)


def inspect_memory(host: Interactive) -> None:
    def load() -> tuple[dict, dict | None, dict, str, str]:
        try:
            claims, claim_error = memory_native.catalog(), ""
        except MemoryError as exc:
            claims, claim_error = {"binding": None, "revisions": [], "more": False}, str(exc)
        try:
            overlay, overlay_error = memory_overlay.snapshot(), ""
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            overlay, overlay_error = None, str(exc)
        transfer = memory_transfer.inspect(config=host.agent.cfg)
        return claims, overlay, transfer, claim_error, overlay_error

    while True:
        done, inspected = host.wait("Reading Neural Commits", load)
        if not done:
            return
        catalog, overlay, transfer, claim_error, overlay_error = inspected
        binding = catalog["binding"]
        revisions = catalog["revisions"]
        scope = hooks.workflow_scope(host.cwd, str(host.agent.cfg.get("api_base") or ""))
        claim_state = claim_error or (binding["model"] if binding else "/memory init creates a claims catalog")
        overlay_state = overlay_error or (f"{overlay['ref']} · epoch {overlay['epoch']}" if overlay
                                          else "Set FREEHAND_NEURAL_COMMITS_STORE to inspect a native overlay")
        rows = [("Capabilities", clean(claim_state)), ("Native overlay", clean(overlay_state)),
                ("Behavior transfer", clean(_transfer_state(transfer.get("engine") or {})))]
        for revision in revisions:
            claim = revision["claim"]
            detail = f"{_stage(revision)} · {claim['status']} · {claim['value']}"
            rows.append((clean(claim["scope"]), " ".join(clean(detail).split())))
        subtitle = f"{len(revisions)} recent claim revisions" + (" · showing newest 40" if catalog["more"] else "")
        picked = host.select("Neural Commits", rows, subtitle=subtitle, actions={"c-r": "refresh"},
                             keys="Ctrl-R refresh")
        if isinstance(picked, tuple) and picked[0] == "refresh":
            continue
        if picked == 0:
            fields = [("Scoped recall", claim_state), ("Workflow routing", scope or "Requires a registered scope"),
                      ("Overlay inspection", overlay_state)]
            if model := host.agent.cfg.get("model"):
                fields.append(("Conversation model", model))
            if binding:
                fields.extend([("Adapter", binding["kind"]), ("Model digest", binding["digest"]),
                               ("Publication", "Independent approval advances the active scope revision.")])
            host.renderer.info(_summary("Capabilities", fields))
        elif picked == 1:
            host.renderer.info(_overlay(overlay) if overlay else Text(clean(overlay_state)))
        elif picked == 2:
            host.renderer.info(_transfer(transfer))
        elif isinstance(picked, int):
            host.renderer.info(_claim(revisions[picked - 3]))
        return
