"""Render inline image data as compact colored ASCII for terminal views."""
from __future__ import annotations

import base64
from io import BytesIO

from rich.text import Text

_MAX_BASE64 = 6_000_000
_MAX_PIXELS = 16_000_000
_CELL_ASPECT = 2.2


def preview(payload: str, *, columns: int, rows: int = 10) -> Text | None:
    """Convert an inline base64 image within a terminal-sized box."""
    from ascii_magic import AsciiArt
    from PIL import Image, ImageOps

    if payload.startswith("data:"):
        header, _, payload = payload.partition(",")
        if not header.startswith("data:image/") or not header.endswith(";base64"):
            return None
    if not payload or len(payload) > _MAX_BASE64 or min(columns, rows) < 1:
        return None
    try:
        raw = base64.b64decode(payload, validate=True)
        with Image.open(BytesIO(raw), formats=("PNG", "JPEG", "GIF", "WEBP")) as source:
            if source.width * source.height > _MAX_PIXELS:
                return None
            image = ImageOps.exif_transpose(source)
            scale = min(columns / image.width, rows * _CELL_ASPECT / image.height)
            size = max(1, round(image.width * scale)), max(1, round(image.height * scale / _CELL_ASPECT))
            image = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        background = Image.new("RGB", size, "#111318")
        background.paste(image, mask=image.getchannel("A"))
        grid = AsciiArt.from_pillow_image(background).to_character_list(
            columns=size[0], width_ratio=1, char=" .:-=+*#%@", full_color=True)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    art = Text(style="on #111318")
    for i, line in enumerate(grid):
        if i:
            art.append("\n")
        for cell in line:
            art.append(cell["character"], style=cell["full-hex-color"])
    return art
