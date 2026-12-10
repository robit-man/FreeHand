"""The header in a terminal: a monochrome ouroboros in the top left, and what this session is beside it."""
from __future__ import annotations

from rich.text import Text

MARK = ["   ,--~~~--,",
        "  /  ,---,  \\",
        " |  /     \\  |",
        " |  \\     /  <:",
        "  \\  '---'  /~",
        "   '--...--'"]
WIDTH = max(len(row) for row in MARK)


def banner(rows: list[tuple[str, Text]], drawn: bool = True) -> list[Text]:
    """A Text per terminal row: the snake with labelled *rows* beside it. Without *drawn* only the rows."""
    label = max((len(name) for name, _ in rows), default=0)
    beside = [Text(name.ljust(label) + "  ", style="dim") + value for name, value in rows]
    if not drawn:
        return [Text("  ") + row for row in beside]
    start = max(0, (len(MARK) - len(beside)) // 2)
    lines = []
    for i in range(max(len(MARK), start + len(beside))):
        snake = Text((MARK[i] if i < len(MARK) else "").ljust(WIDTH), style="bold")
        text = beside[i - start] if 0 <= i - start < len(beside) else Text()
        lines.append(Text("  ") + snake + (Text("   ") + text if text.plain else Text()))
    return lines
