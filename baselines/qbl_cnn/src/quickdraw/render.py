from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

Stroke = Sequence[Sequence[int]]
Drawing = Sequence[Stroke]


def _map_coordinate(value: int, canvas_size: int, margin: int) -> float:
    usable = canvas_size - 1 - 2 * margin
    return margin + (float(value) / 255.0) * usable


def render_drawing(
    drawing: Drawing,
    num_strokes: int | None = None,
    image_size: int = 64,
    line_width: int = 3,
    margin: int = 2,
    render_scale: int = 4,
) -> np.ndarray:
    """Render a causal prefix in the fixed published Quick Draw coordinate frame."""
    if image_size <= 2 * margin:
        raise ValueError("image_size must be larger than twice the margin")
    count = len(drawing) if num_strokes is None else num_strokes
    if count < 0 or count > len(drawing):
        raise ValueError("num_strokes must be between 0 and len(drawing)")

    canvas_size = image_size * render_scale
    scaled_margin = margin * render_scale
    image = Image.new("L", (canvas_size, canvas_size), color=0)
    draw = ImageDraw.Draw(image)

    for stroke in drawing[:count]:
        if len(stroke) != 2 or len(stroke[0]) != len(stroke[1]):
            raise ValueError("each stroke must contain equally sized x and y arrays")
        points = [
            (
                _map_coordinate(x, canvas_size, scaled_margin),
                _map_coordinate(y, canvas_size, scaled_margin),
            )
            for x, y in zip(stroke[0], stroke[1], strict=True)
        ]
        if not points:
            continue
        width = max(1, line_width * render_scale)
        if len(points) == 1:
            x, y = points[0]
            radius = width / 2
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
        else:
            draw.line(points, fill=255, width=width, joint="curve")

    image = image.resize((image_size, image_size), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0

