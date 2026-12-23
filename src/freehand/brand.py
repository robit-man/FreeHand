"""The terminal header and the current session details."""
from __future__ import annotations

from rich.text import Text

# Converted with ASCII Magic from the supplied snake-and-A100 illustration. Braille packs
# the image into eight terminal rows with its caption. Keep an ASCII set for narrow encodings.
_PICTURE = (
    "  ⠈⢓⣶⡦⣤⣤⣄⡀",
    "    ⣤⣀⡀ ⠈⠙⠻⢗⣆",
    "  ⣠⣤⣿ A100 ⢩⣭⣭⠁",
    "  ⢠⢬⣽⠛⠚⠙⠛⠛⠊⢵⣐⣠",
    "  ⡀⢸⣿⡔⢶⠶⠦⠔⠿⢿⠞⠛",
    " ⠘⢻⣿⢿⠆ ⢇⣀⣀⣀⣽⣤⠶     ⡀",
    "   ⠾⢨⠟⠛⠂⠋⠉⠉⠹⠈⠛⠃⠤⠶⠖⠊⠁",
)
_ASCII_PICTURE = (
    "   ::==-::. ",
    "    ::..:-==.",
    "  :== A100 ==:",
    "  :+===--==-:.",
    "  :-+=--++-=-.",
    " :-:===+=+==-.     .",
    "  .-=--=-==:.::...:",
)
WIDTH = max(map(len, _PICTURE + _ASCII_PICTURE))
_CAPTION = "DON'T TREAD ON ME".center(WIDTH)
MARK = (*_PICTURE, _CAPTION)


def banner(rows: list[tuple[str, Text]], drawn: bool = True, *, ascii_only: bool = False,
           ink: str = "#F2B84B") -> list[Text]:
    """A Text per terminal row, with the illustration beside the session details when it fits."""
    label = max((len(name) for name, _ in rows), default=0)
    beside = [Text(name.ljust(label) + "  ", style="dim") + value for name, value in rows]
    if not drawn:
        return [Text("  ") + row for row in beside]
    mark = (*_ASCII_PICTURE, _CAPTION) if ascii_only else MARK
    start = max(0, (len(mark) - len(beside)) // 2)
    lines = []
    for i in range(max(len(mark), start + len(beside))):
        snake = Text((mark[i] if i < len(mark) else "").ljust(WIDTH), style=ink)
        text = beside[i - start] if 0 <= i - start < len(beside) else Text()
        lines.append(Text("  ") + snake + (Text("   ") + text if text.plain else Text()))
    return lines
