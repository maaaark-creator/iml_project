"""Render every arrived stroke in the fixed published [0,255] coordinate system."""

from dataclasses import asdict, dataclass

from PIL import Image, ImageChops, ImageDraw


@dataclass(frozen=True)
class RenderConfig:
    size: int = 64
    margin: float = 2.0
    line_width: float = 1.5
    supersample: int = 4

    def to_dict(self):
        return {
            **asdict(self),
            "coordinate_range": [0, 255],
            "background": 0,
            "ink": 1,
            "normalization": "PNG uint8 / 255 -> float32 [0,1]",
            "prefix_update": "pixelwise maximum with the next stroke",
        }


def render_stroke(stroke, config=RenderConfig()):
    xs, ys = stroke
    if not xs or len(xs) != len(ys):
        raise ValueError("A stroke must contain matching, nonempty x/y arrays.")
    supersample = config.supersample
    image = Image.new("L", (config.size * supersample,) * 2, 0)
    scale = (config.size - 1 - 2 * config.margin) / 255
    points = [
        ((config.margin + x * scale) * supersample,
         (config.margin + y * scale) * supersample)
        for x, y in zip(xs, ys)
    ]
    painter = ImageDraw.Draw(image)
    width = max(1, round(config.line_width * supersample))
    if len(points) > 1:
        painter.line(points, fill=255, width=width, joint="curve")
    radius = width / 2
    for x, y in (points[:1] if len(points) == 1 else [points[0], points[-1]]):
        painter.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return image.resize((config.size, config.size), Image.Resampling.LANCZOS)


def iter_prefix_images(drawing, config=RenderConfig()):
    """Yield I_1,...,I_T. Future strokes cannot affect an earlier image."""
    canvas = Image.new("L", (config.size,) * 2, 0)
    for stroke in drawing:
        canvas = ImageChops.lighter(canvas, render_stroke(stroke, config))
        yield canvas.copy()
