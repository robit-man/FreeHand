"""Read-only Neural Commits views for the interactive terminal."""
from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from rich.console import Group
from rich.table import Table
from rich.text import Text

from freehand import hooks, memory_native, memory_overlay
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


def inspect_memory(host: Interactive) -> None:
    def load() -> tuple[dict, dict | None, str, str]:
        try:
            claims, claim_error = memory_native.catalog(), ""
        except MemoryError as exc:
            claims, claim_error = {"binding": None, "revisions": [], "more": False}, str(exc)
        try:
            overlay, overlay_error = memory_overlay.snapshot(), ""
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            overlay, overlay_error = None, str(exc)
        return claims, overlay, claim_error, overlay_error

    while True:
        done, inspected = host.wait("Reading Neural Commits", load)
        if not done:
            return
        catalog, overlay, claim_error, overlay_error = inspected
        binding = catalog["binding"]
        revisions = catalog["revisions"]
        scope = hooks.workflow_scope(host.cwd, str(host.agent.cfg.get("api_base") or ""))
        claim_state = claim_error or (binding["model"] if binding else "/memory init creates a claims catalog")
        overlay_state = overlay_error or (f"{overlay['ref']} · epoch {overlay['epoch']}" if overlay
                                          else "Set FREEHAND_NEURAL_COMMITS_STORE to inspect a native overlay")
        rows = [("Capabilities", clean(claim_state)), ("Native overlay", clean(overlay_state))]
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
        elif isinstance(picked, int):
            host.renderer.info(_claim(revisions[picked - 2]))
        return
