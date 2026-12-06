"""On-screen legend for the SUMO GUI.

TraCI has no screen-coordinate overlay: everything it can draw lives in world
coordinates.  A legend is therefore built as a small PNG and attached as a single
point of interest whose position and size are recomputed from
``traci.gui.getBoundary()``, so it stays pinned to a corner of the window as the
user pans and zooms.

Rendering the panel as an image rather than as SUMO primitives buys real text.
The alternative -- one POI per entry, relying on the GUI's "show POI names" --
would also label every drone and hub on the map, which is exactly the clutter a
legend is supposed to remove.

The panel is drawn with Pillow, which is fast enough (about a millisecond) to
regenerate whenever the live counts change.
"""

from __future__ import annotations

import hashlib
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["LegendEntry", "LegendSpec", "render_legend", "DEFAULT_ENTRIES"]


@dataclass(frozen=True)
class LegendEntry:
    """One row: a swatch plus its label.

    ``kind`` is ``"dot"`` or ``"line"``.  ``size`` is the on-map marker width in
    metres for dots, which the panel converts to a proportional radius so the
    legend preserves the *relative* sizes the user sees on the network.
    """

    label: str
    colour: tuple[int, int, int]
    kind: str = "dot"
    size: float = 45.0


#: Matches the marker colours and widths ``SumoRun`` actually uses.
#:
#: Every colour a viewer can see on the map appears here -- including the flight
#: phases.  A legend that covers only two of the five drone colours leaves the
#: reader guessing at the green and amber dots, which is the failure it exists to
#: prevent.  ``tests/test_legend.py`` asserts the correspondence, so a colour
#: change in the simulator cannot silently desynchronise the panel.
DEFAULT_ENTRIES: tuple[LegendEntry, ...] = (
    LegendEntry("truck hub (depot)", (150, 25, 110), "dot", 110.0),
    LegendEntry("drone hub", (255, 205, 0), "dot", 90.0),
    LegendEntry("delivery truck", (205, 40, 150), "dot", 70.0),
    LegendEntry("drone, outbound", (255, 60, 60), "dot", 45.0),
    LegendEntry("drone, returning", (60, 160, 255), "dot", 45.0),
    LegendEntry("drone, climb/descend", (255, 180, 40), "dot", 45.0),
    LegendEntry("drone, hovering", (60, 220, 60), "dot", 45.0),
    LegendEntry("drone, landing", (200, 200, 200), "dot", 45.0),
    LegendEntry("drone, at the hub", (128, 128, 128), "dot", 20.0),
    LegendEntry("truck trajectory", (205, 40, 150), "line"),
    LegendEntry("drone trajectory", (255, 90, 90), "line"),
)


@dataclass
class LegendSpec:
    """Everything the panel needs to draw itself."""

    entries: tuple[LegendEntry, ...] = DEFAULT_ENTRIES
    title: str = "airfreight"
    summary: tuple[tuple[str, str], ...] = ()
    """``(label, value)`` rows shown under a rule, e.g. live counts."""
    scale: int = 4
    """Supersampling factor.

    SUMO rescales the PNG to whatever world size the panel occupies, so the image
    is almost always drawn larger than it was authored.  Rendering at 4x keeps
    the labels crisp instead of soft.
    """

    def key(self) -> str:
        """Identity of the rendered image, so it is only redrawn when it changes."""
        blob = repr((self.title, self.entries, self.summary, self.scale))
        return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _font(size: int):
    from PIL import ImageFont
    for name in ("DejaVuSans.ttf", "Helvetica.ttc", "Arial.ttf",
                 "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_legend(spec: LegendSpec, path: str | Path | None = None) -> Path:
    """Draw the legend to a PNG and return its path.

    The file name embeds :meth:`LegendSpec.key`, so an unchanged legend maps to
    an unchanged path and the caller can skip the TraCI round trip.
    """
    from PIL import Image, ImageDraw

    s = spec.scale
    pad, row_h, swatch_w = 10 * s, 19 * s, 34 * s
    title_h = 22 * s
    rule_h = 9 * s

    f_title = _font(13 * s)
    f_row = _font(11 * s)
    f_small = _font(10 * s)

    # width from the widest label, so long city names do not get clipped
    probe = Image.new("RGBA", (8, 8))
    dp = ImageDraw.Draw(probe)
    def textw(txt, fnt):
        return dp.textbbox((0, 0), txt, font=fnt)[2]
    label_w = max([textw(e.label, f_row) for e in spec.entries] or [0])
    sum_w = max([textw(f"{k}  {v}", f_small) for k, v in spec.summary] or [0])
    inner = max(label_w + swatch_w + 8 * s, sum_w, textw(spec.title, f_title))
    W = inner + 2 * pad
    H = (pad + title_h + len(spec.entries) * row_h
         + (rule_h + len(spec.summary) * row_h if spec.summary else 0) + pad)

    img = Image.new("RGBA", (int(W), int(H)), (255, 255, 255, 0))
    d = ImageDraw.Draw(img)
    # Near-opaque: SUMO draws vehicles above POIs whatever the layer, so
    # background traffic will cross the panel wherever it is pinned.  A solid
    # backdrop is what keeps the labels readable when that happens.
    d.rounded_rectangle([0, 0, W - 1, H - 1], radius=6 * s,
                        fill=(255, 255, 255, 246), outline=(70, 70, 70, 255),
                        width=max(1, s))

    y = pad
    d.text((pad, y), spec.title, font=f_title, fill=(25, 25, 25, 255))
    y += title_h

    # dot radii are proportional to the on-map marker widths, so the legend
    # preserves the size ordering the user actually sees
    dots = [e.size for e in spec.entries if e.kind == "dot"] or [1.0]
    r_max, big = 6.0 * s, max(dots)
    for e in spec.entries:
        cx, cy = pad + swatch_w / 2, y + row_h / 2
        if e.kind == "line":
            d.line([(pad + 3 * s, cy), (pad + swatch_w - 3 * s, cy)],
                   fill=e.colour + (255,), width=max(2, 3 * s))
        else:
            r = max(2.0 * s, r_max * (e.size / big) ** 0.5)
            d.ellipse([cx - r, cy - r, cx + r, cy + r],
                      fill=e.colour + (255,), outline=(60, 60, 60, 255),
                      width=max(1, s // 2))
        d.text((pad + swatch_w + 4 * s, cy - 7 * s), e.label,
               font=f_row, fill=(35, 35, 35, 255))
        y += row_h

    if spec.summary:
        y += rule_h // 2
        d.line([(pad, y), (W - pad, y)], fill=(150, 150, 150, 255), width=max(1, s))
        y += rule_h // 2
        for k, v in spec.summary:
            d.text((pad, y + 2 * s), k, font=f_small, fill=(55, 55, 55, 255))
            vw = textw(v, f_small)
            d.text((W - pad - vw, y + 2 * s), v, font=f_small,
                   fill=(25, 25, 25, 255))
            y += row_h

    if path is None:
        path = Path(tempfile.gettempdir()) / f"skyfreight_legend_{spec.key()}.png"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path
