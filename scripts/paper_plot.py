"""
A very small plotting helper for the paper figures, drawn with Pillow.

Why not matplotlib? The repo's rule is numpy, pandas and streamlit only, with no new
dependencies, and Pillow already comes with streamlit (streamlit needs it to show images), so
drawing with it adds nothing to install. The price is that this file has to do by hand the few
things the figures need: axes with round-number ticks, lines with a shaded range, error bars,
grouped bars, a dashed reference line and a legend. Nothing more.

How it draws: every panel collects what it has been asked to draw, works out its own axis
limits from the data once everything is in, and only then paints. Everything is painted at
three times the final size and shrunk at the end, which smooths the edges of lines and text
(Pillow's own lines have jagged edges).
"""
import math

from PIL import Image, ImageDraw, ImageFont

# Colours, from a palette checked for colour-blind readers: the first three slots are
# distinguishable from each other even with the commonest kinds of colour blindness.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# One hue from light to dark, for series that are an amount (a noise level, say), not a name.
BLUES = ["#9cc7f4", "#5aa1ea", "#257de0", "#174f8f"]
INK, SOFT_INK, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#9a9a9a"

SUPERSAMPLE = 3


def _font(size):
    """Pillow's built-in font at a given pixel size (newer Pillow), or its tiny fixed font."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                     # Pillow older than 10.1 has only the fixed font
        return ImageFont.load_default()


def _rgb(colour):
    colour = colour.lstrip("#")
    return tuple(int(colour[i:i + 2], 16) for i in (0, 2, 4))


def nice_ticks(low, high, count=5):
    """Round-number tick positions covering low..high: steps of 1, 2 or 5 times a power of ten."""
    if high <= low:
        high = low + 1.0
    raw = (high - low) / count
    power = 10 ** math.floor(math.log10(raw))
    step = min((m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw), default=10 * power)
    first = math.floor(low / step + 1e-9) * step
    ticks, value = [], first
    while value <= high + step * 1e-6:
        ticks.append(round(value, 10))
        value += step
    if ticks[-1] < high - 1e-9:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


def _label(value):
    """A tick label with no more decimals than it needs."""
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value))}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


class Panel:
    """One set of axes. Call the drawing methods, then Figure.save paints it."""

    def __init__(self):
        self.items = []
        self.title = self.xlabel = self.ylabel = ""
        self.xlim = self.ylim = None
        self.xticks = None                  # (positions, labels) to override the automatic ones
        self.legend_at = "upper right"

    # ---- what to draw -------------------------------------------------------------------
    def line(self, xs, ys, colour, label=None, marker=True, dashed=False):
        self.items.append(("line", list(xs), list(ys), colour, label, marker, dashed))

    def band(self, xs, low, high, colour):
        """A shaded range, for "the middle 80% of the simulations fell in here"."""
        self.items.append(("band", list(xs), list(low), list(high), colour))

    def error_bars(self, xs, low, high, colour):
        self.items.append(("errors", list(xs), list(low), list(high), colour))

    def bars(self, xs, heights, colour, width, label=None):
        self.items.append(("bars", list(xs), list(heights), colour, width, label))

    def reference(self, xs, ys, label=None):
        """A thin dashed grey line for "what a perfect answer would be"."""
        self.items.append(("line", list(xs), list(ys), SOFT_INK, label, False, True))

    # ---- limits -------------------------------------------------------------------------
    def _data_range(self, axis):
        values = []
        for item in self.items:
            kind = item[0]
            if axis == "x":
                values += item[1]
                if kind == "bars":
                    values += [x - item[4] / 2 for x in item[1]] + [x + item[4] / 2 for x in item[1]]
            elif kind == "line":
                values += item[2]
            elif kind in ("band", "errors"):
                values += item[2] + item[3]
            elif kind == "bars":
                values += item[2] + [0.0]
        values = [v for v in values if v is not None and math.isfinite(v)]
        return (min(values), max(values)) if values else (0.0, 1.0)


class Figure:
    """A white picture holding one or more panels side by side."""

    def __init__(self, width=1100, height=700, panels=1, title=""):
        self.width, self.height, self.title = width, height, title
        self.panels = [Panel() for _ in range(panels)]

    def save(self, path):
        s = SUPERSAMPLE
        image = Image.new("RGB", (self.width * s, self.height * s), "white")
        top = 70 if self.title else 20
        if self.title:
            ImageDraw.Draw(image).text((30 * s, 22 * s), self.title, fill=INK, font=_font(26 * s))
        slot = self.width / len(self.panels)
        for i, panel in enumerate(self.panels):
            box = (i * slot + 95, top + 45, (i + 1) * slot - 30, self.height - 85)
            image = _paint(image, panel, [v * s for v in box], s)
        image = image.resize((self.width, self.height), Image.LANCZOS)
        image.save(path, optimize=True)


def _paint(image, panel, box, s):
    left, top, right, bottom = box
    draw = ImageDraw.Draw(image)
    small, normal = _font(15 * s), _font(18 * s)

    xlow, xhigh = panel.xlim or panel._data_range("x")
    if panel.xlim is None and panel.xticks is None:
        xt = nice_ticks(xlow, xhigh)
        xlow, xhigh = xt[0], xt[-1]
    ylow, yhigh = panel.ylim or panel._data_range("y")
    yt = nice_ticks(ylow, yhigh)
    if panel.ylim is None:
        ylow, yhigh = yt[0], yt[-1]
    yt = [v for v in yt if ylow - 1e-9 <= v <= yhigh + 1e-9]
    if panel.xticks is not None:
        xt_pos, xt_lab = panel.xticks
        if panel.xlim is None:
            pad = 0.6 if any(item[0] == "bars" for item in panel.items) else 0.3
            xlow, xhigh = min(xt_pos) - pad, max(xt_pos) + pad
    else:
        xt_pos = [v for v in nice_ticks(xlow, xhigh) if xlow - 1e-9 <= v <= xhigh + 1e-9]
        xt_lab = [_label(v) for v in xt_pos]

    def X(v):
        return left + (v - xlow) / (xhigh - xlow) * (right - left)

    def Y(v):
        v = min(max(v, ylow), yhigh)            # anything off the top is drawn at the edge
        return bottom - (v - ylow) / (yhigh - ylow) * (bottom - top)

    # grid and axes: quiet, so the data stands out
    for v in yt:
        draw.line([(left, Y(v)), (right, Y(v))], fill=GRID, width=s)
        text = _label(v)
        w = draw.textlength(text, font=small)
        draw.text((left - w - 10 * s, Y(v) - 9 * s), text, fill=SOFT_INK, font=small)
    draw.line([(left, bottom), (right, bottom)], fill=AXIS, width=s)
    for v, text in zip(xt_pos, xt_lab):
        draw.line([(X(v), bottom), (X(v), bottom + 6 * s)], fill=AXIS, width=s)
        w = draw.textlength(text, font=small)
        draw.text((X(v) - w / 2, bottom + 10 * s), text, fill=SOFT_INK, font=small)

    # see-through shading goes on its own layer, then is blended in
    shade = Image.new("RGBA", image.size, (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)
    for item in panel.items:
        if item[0] == "band":
            _, xs, lo, hi, colour = item
            outline = [(X(x), Y(y)) for x, y in zip(xs, hi)] + [(X(x), Y(y)) for x, y in zip(xs[::-1], lo[::-1])]
            shade_draw.polygon(outline, fill=_rgb(colour) + (48,))
    image = Image.alpha_composite(image.convert("RGBA"), shade).convert("RGB")
    draw = ImageDraw.Draw(image)

    legend = []
    for item in panel.items:
        kind = item[0]
        if kind == "bars":
            _, xs, heights, colour, width, label = item
            for x, h in zip(xs, heights):
                x0, x1 = X(x - width / 2) + s, X(x + width / 2) - s     # a hairline gap between bars
                draw.rounded_rectangle([x0, min(Y(h), Y(0)), x1, max(Y(h), Y(0))],
                                       radius=4 * s, fill=colour)
            if label:
                legend.append(("box", colour, label))
        elif kind == "errors":
            _, xs, lo, hi, colour = item
            for x, a, b in zip(xs, lo, hi):
                draw.line([(X(x), Y(a)), (X(x), Y(b))], fill=colour, width=2 * s)
                for end in (a, b):
                    draw.line([(X(x) - 7 * s, Y(end)), (X(x) + 7 * s, Y(end))], fill=colour, width=2 * s)
        elif kind == "line":
            _, xs, ys, colour, label, marker, dashed = item
            points = [(X(x), Y(y)) for x, y in zip(xs, ys) if y is not None and math.isfinite(y)]
            width = 2 * s if dashed else 3 * s
            if dashed:
                _dashed(draw, points, colour, width, 10 * s, 7 * s)
            else:
                draw.line(points, fill=colour, width=width, joint="curve")
            if marker:
                r = 5 * s
                for px, py in points:
                    draw.ellipse([px - r - s, py - r - s, px + r + s, py + r + s], fill="white")
                    draw.ellipse([px - r, py - r, px + r, py + r], fill=colour)
            if label:
                legend.append(("dash" if dashed else "line", colour, label))

    if panel.title:
        draw.text((left, top - 38 * s), panel.title, fill=INK, font=normal)
    if panel.xlabel:
        w = draw.textlength(panel.xlabel, font=normal)
        draw.text(((left + right) / 2 - w / 2, bottom + 40 * s), panel.xlabel, fill=INK, font=normal)
    if panel.ylabel:
        w = int(draw.textlength(panel.ylabel, font=normal)) + 4 * s
        text = Image.new("RGB", (w, 26 * s), "white")
        ImageDraw.Draw(text).text((0, 0), panel.ylabel, fill=INK, font=normal)
        text = text.rotate(90, expand=True)
        image.paste(text, (int(left - 85 * s), int((top + bottom) / 2 - w / 2)))
        draw = ImageDraw.Draw(image)

    if legend:
        row = 26 * s
        widest = max(draw.textlength(label, font=small) for _, _, label in legend)
        width = widest + 60 * s
        x0 = right - width - 10 * s if "right" in panel.legend_at else left + 10 * s
        y0 = top + 8 * s if "upper" in panel.legend_at else bottom - row * len(legend) - 18 * s
        draw.rounded_rectangle([x0, y0, x0 + width, y0 + row * len(legend) + 10 * s],
                               radius=6 * s, fill="white", outline=GRID, width=s)
        for i, (kind, colour, label) in enumerate(legend):
            y = y0 + 5 * s + i * row + row / 2
            if kind == "box":
                draw.rounded_rectangle([x0 + 12 * s, y - 7 * s, x0 + 36 * s, y + 7 * s], radius=3 * s, fill=colour)
            elif kind == "dash":
                _dashed(draw, [(x0 + 10 * s, y), (x0 + 40 * s, y)], colour, 2 * s, 8 * s, 5 * s)
            else:
                draw.line([(x0 + 10 * s, y), (x0 + 40 * s, y)], fill=colour, width=3 * s)
            draw.text((x0 + 48 * s, y - 9 * s), label, fill=INK, font=small)
    return image


def _dashed(draw, points, colour, width, on, off):
    """A dashed polyline: Pillow has no dashes of its own, so walk along it in steps."""
    carry, drawing = 0.0, True
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        at = 0.0
        while at < length:
            step = min((on if drawing else off) - carry, length - at)
            if drawing:
                a, b = at / length, (at + step) / length
                draw.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                           (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)], fill=colour, width=width)
            at += step
            carry += step
            if carry >= (on if drawing else off) - 1e-9:
                carry, drawing = 0.0, not drawing
