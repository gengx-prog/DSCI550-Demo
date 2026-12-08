"""One visual system for the five stage figures.

Every figure is a 16 x 9 inch page rendered at 2560 x 1440 pixels. ``canvas`` returns the
figure and a full-page axes whose coordinates are inches from the bottom-left corner,
so titles, panels and notes are placed in the same units on every stage.

Colours follow a validated palette: blue / orange separate the two models, a single-hue
blue ramp orders the data partitions in time, grey marks rows that are set aside.
The cardinal header repeats the course's five-stage flow and marks the current stage.
"""
from __future__ import annotations

import logging
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402

from . import LANG, STAGES, T, fmt_seconds  # noqa: E402

# The fallback fonts have no semibold cut; matplotlib substitutes bold and says so on every text.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

W, H, DPI = 16.0, 9.0, 160
LEFT, RIGHT = 0.55, 15.45

INK = "#191919"          # primary text
INK2 = "#666666"         # secondary text: axes, legends, subtitles
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#c2c2c2"        # rows that are set aside
SOFT = "#f6f6f6"         # quiet panel background
BLUE = "#257de0"         # Baseline, and single-series charts
ORANGE = "#f47230"       # Q79
RAMP = ("#84b9f3", "#257de0", "#0f4a96")   # train -> tuning -> holdout (older = lighter)
GOOD = "#0aac23"
GOOD_TEXT = "#006c10"
CARDINAL = "#990000"
PALE = "#f4ecec"
FUTURE_EDGE = "#dcc9c9"
FUTURE_TEXT = "#b08a8a"

plt.rcParams.update({
    "font.family": ["Segoe UI", "Microsoft YaHei", "Segoe UI Symbol", "DejaVu Sans"],
    "font.size": 12,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK2,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "white",
    "axes.axisbelow": True,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "xtick.major.size": 4,
    "xtick.major.width": 0.9,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.9,
    "lines.linewidth": 1.9,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 12,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.unicode_minus": True,
})


def canvas(stage, title: str, subtitle: str = ""):
    """Start a stage figure: header with the five stages, title and subtitle."""
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    page = fig.add_axes([0, 0, 1, 1])
    page.set_xlim(0, W)
    page.set_ylim(0, H)
    page.axis("off")
    _tracker(page, stage.number)
    heading = page.text(LEFT, 7.74, title, fontsize=24.5, fontweight="semibold", va="center", ha="left")
    fit(fig, heading, RIGHT - LEFT)
    if subtitle:
        fit(fig, page.text(LEFT, 7.27, subtitle, fontsize=13.6, color=INK2, va="center", ha="left"), RIGHT - LEFT)
    return fig, page


def _tracker(page, current: int) -> None:
    gap = 0.34
    box_w = (RIGHT - LEFT - 4 * gap) / 5
    y0, box_h = 8.3, 0.46
    for number in range(1, 6):
        x0 = LEFT + (number - 1) * (box_w + gap)
        if number == current:
            fill, edge, ink = CARDINAL, CARDINAL, "white"
        elif number < current:
            fill, edge, ink = PALE, CARDINAL, CARDINAL
        else:
            fill, edge, ink = "white", FUTURE_EDGE, FUTURE_TEXT
        page.add_patch(FancyBboxPatch((x0, y0), box_w, box_h, boxstyle="round,pad=0,rounding_size=0.1",
                                      facecolor=fill, edgecolor=edge, linewidth=1.3))
        page.text(x0 + box_w / 2, y0 + box_h / 2 - 0.005, f"{number}   {T(*STAGES[number])}", fontsize=11.3,
                  fontweight="semibold", color=ink, ha="center", va="center")
        if number < 5:
            ax, ay = x0 + box_w + 0.07, y0 + box_h / 2
            color = CARDINAL if number < current else FUTURE_EDGE
            page.add_patch(Rectangle((ax, ay - 0.035), 0.1, 0.07, facecolor=color, edgecolor="none"))
            page.add_patch(Polygon([(ax + 0.1, ay - 0.095), (ax + 0.2, ay), (ax + 0.1, ay + 0.095)],
                                   closed=True, facecolor=color, edgecolor="none"))


def fit(fig, text, width_in: float, floor: float = 8.0):
    """Shrink a text object until it is no wider than ``width_in`` inches."""
    renderer = fig.canvas.get_renderer()
    while text.get_window_extent(renderer).width > width_in * fig.dpi and text.get_fontsize() > floor:
        text.set_fontsize(text.get_fontsize() - 0.4)
    return text


def fit_together(fig, texts, width_in: float, floor: float = 8.0) -> float:
    """Give a group of text objects one common size at which each is no wider than ``width_in`` inches."""
    size = min(fit(fig, text, width_in, floor).get_fontsize() for text in texts)
    for text in texts:
        text.set_fontsize(size)
    return size


def keep_between(fig, ax, label, low, high, margin: float = 0.06) -> None:
    """Slide an annotation sideways so that its text stays between the x positions ``low`` and ``high`` of ``ax``."""
    extent = label.get_window_extent(fig.canvas.get_renderer())
    left = ax.transData.transform((ax.convert_xunits(low), 0))[0] + margin * fig.dpi
    right = ax.transData.transform((ax.convert_xunits(high), 0))[0] - margin * fig.dpi
    shift = max(left - extent.x0, 0) or min(right - extent.x1, 0)
    if shift:
        dx, dy = label.xyann
        label.xyann = (dx + shift * 72 / fig.dpi, dy)


def panel(fig, x: float, y: float, w: float, h: float, grid: str | None = "y"):
    """Add a plot area; position and size in inches from the bottom-left corner."""
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    if grid:
        ax.grid(axis=grid)
    ax.tick_params(axis="y", pad=6)
    ax.tick_params(axis="x", pad=5)
    return ax


def heading(page, x: float, y: float, text: str, sub: str = "", width: float | None = None):
    """Panel heading: the takeaway in bold, the description underneath."""
    head = page.text(x, y, text, fontsize=15.2, fontweight="semibold", va="center", ha="left")
    if width:
        fit(page.figure, head, width)
    if sub:
        note = page.text(x, y - 0.33, sub, fontsize=11.8, color=INK2, va="center", ha="left")
        if width:
            fit(page.figure, note, width)


def footer(page, stage, loop_note: str = "", source: str = "") -> None:
    """Bottom line: where the numbers come from and when they were computed; loop-back note on the right."""
    stamp = T(f"Computed live  ·  {datetime.now():%Y-%m-%d %H:%M:%S}  ·  {fmt_seconds(stage.elapsed())}",
              f"现场计算  ·  {datetime.now():%Y-%m-%d %H:%M:%S}  ·  用时 {fmt_seconds(stage.elapsed())}")
    left = f"{source}   ·   {stamp}" if source else stamp
    page.plot([LEFT, RIGHT], [0.56, 0.56], color=GRID, linewidth=0.9, solid_capstyle="butt")
    left_text = page.text(LEFT, 0.31, left, fontsize=10.6, color=INK2, va="center", ha="left")
    if loop_note:
        loop_icon(page, RIGHT - 0.12, 0.31, 0.105)
        note = page.text(RIGHT - 0.33, 0.31, loop_note, fontsize=10.8, color=CARDINAL, fontweight="semibold",
                         va="center", ha="right")
        fit(page.figure, note, 8.6)
        fit(page.figure, left_text, RIGHT - LEFT - 8.9)
    else:
        fit(page.figure, left_text, RIGHT - LEFT)


def loop_icon(page, x: float, y: float, r: float, color: str = CARDINAL) -> None:
    """A small 'loop back' arrow: three quarters of a circle with an arrow head."""
    import numpy as np

    angles = np.radians(np.linspace(70, 360, 60))
    page.plot(x + r * np.cos(angles), y + r * np.sin(angles), color=color, linewidth=1.5, solid_capstyle="butt")
    tip_x, tip_y = x + r * np.cos(np.radians(70)), y + r * np.sin(np.radians(70))
    page.add_patch(Polygon([(tip_x - 0.085, tip_y + 0.012), (tip_x + 0.02, tip_y + 0.075), (tip_x + 0.035, tip_y - 0.05)],
                           closed=True, facecolor=color, edgecolor="none"))


def check(page, x: float, y: float, size: float = 0.105, color: str = GOOD) -> None:
    """A check badge drawn as shapes (independent of font glyphs); (x, y) is its centre."""
    page.add_patch(Circle((x, y), size, facecolor=color, edgecolor="none"))
    page.plot([x - 0.5 * size, x - 0.12 * size, x + 0.52 * size], [y + 0.02 * size, y - 0.38 * size, y + 0.4 * size],
              color="white", linewidth=1.5, solid_capstyle="round", solid_joinstyle="round")


def checklist(page, x: float, y: float, items, row: float = 0.42, size: float = 12.4, width: float | None = None):
    """Rows of 'check + label + value'. ``items`` holds (label, value) pairs."""
    for label, value in items:
        check(page, x + 0.11, y)
        text = page.text(x + 0.36, y, label, fontsize=size, va="center", ha="left")
        if value:
            end = x + (width or 0)
            if width:
                page.text(end, y, value, fontsize=size, va="center", ha="right", fontweight="semibold")
                fit(page.figure, text, width - 0.36 - 0.15 - _width_in(page, value, size, "semibold"))
            else:
                page.text(x + 0.36 + _width_in(page, label, size) + 0.18, y, value, fontsize=size, va="center",
                          ha="left", fontweight="semibold")
        y -= row


def _width_in(page, text: str, size: float, weight: str = "normal") -> float:
    probe = page.text(0, 0, text, fontsize=size, fontweight=weight, alpha=0)
    width = probe.get_window_extent(page.figure.canvas.get_renderer()).width / page.figure.dpi
    probe.remove()
    return width


def tile(page, x: float, y: float, w: float, label: str, value: str, sub: str = "", value_size: float = 33):
    """A headline number: label on top, big value, one line of context. (x, y) is the top-left corner."""
    page.plot([x, x + w], [y, y], color=AXIS, linewidth=0.9, solid_capstyle="butt")
    fit(page.figure, page.text(x, y - 0.3, label, fontsize=12.2, color=INK2, va="center", ha="left"), w)
    fit(page.figure, page.text(x, y - 0.93, value, fontsize=value_size, fontweight="semibold", va="center", ha="left"), w)
    if sub:
        fit(page.figure, page.text(x, y - 1.52, sub, fontsize=11.8, color=INK2, va="center", ha="left"), w)


def box(page, x: float, y: float, w: float, h: float, fill: str = SOFT, edge: str = "none", radius: float = 0.12):
    """A quiet rounded background; (x, y) is the bottom-left corner."""
    page.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=fill,
                                  edgecolor=edge, linewidth=1.0))


def bars(ax, positions, values, thickness: float = 0.26, color=BLUE, horizontal: bool = False,
         radius: float = 0.05, base: float = 0.0):
    """Bars with a rounded data end and a square baseline. Set the axis limits first.

    ``thickness`` and ``radius`` are in inches, so bars look the same in every panel.
    """
    fig = ax.figure
    area = ax.get_position()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    per_in_x = (x1 - x0) / (area.width * W)
    per_in_y = (y1 - y0) / (area.height * H)
    colors = color if isinstance(color, (list, tuple)) and len(color) == len(list(positions)) else None
    for i, (pos, val) in enumerate(zip(positions, values)):
        if val is None or val != val:
            continue
        length = val - base
        if horizontal:
            half, r_len, r_cross = thickness / 2 * abs(per_in_y), radius * abs(per_in_x), radius * abs(per_in_y)
        else:
            half, r_len, r_cross = thickness / 2 * abs(per_in_x), radius * abs(per_in_y), radius * abs(per_in_x)
        r_len = min(r_len, abs(length))
        r_cross = min(r_cross, half)
        s = 1 if length >= 0 else -1
        end = base + length
        pts = [(pos - half, base), (pos - half, end - s * r_len), (pos - half, end), (pos - half + r_cross, end),
               (pos + half - r_cross, end), (pos + half, end), (pos + half, end - s * r_len), (pos + half, base),
               (pos - half, base)]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CURVE3,
                 MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
        if horizontal:
            pts = [(b, a) for a, b in pts]
        ax.add_patch(PathPatch(MplPath(pts, codes), facecolor=colors[i] if colors else color, edgecolor="none",
                               zorder=3))


def swatch_legend(page, x: float, y: float, entries, size: float = 12.2, gap: float = 0.45, line: bool = False):
    """Horizontal legend on the page: coloured key + label in text ink. Returns the right edge."""
    for color, label in entries:
        if line:
            page.plot([x, x + 0.34], [y, y], color=color, linewidth=2.4, solid_capstyle="round")
            x += 0.44
        else:
            page.add_patch(FancyBboxPatch((x, y - 0.075), 0.2, 0.15, boxstyle="round,pad=0,rounding_size=0.035",
                                          facecolor=color, edgecolor="none"))
            x += 0.29
        page.text(x, y, label, fontsize=size, color=INK, va="center", ha="left")
        x += _width_in(page, label, size) + gap
    return x


def lead_line(page, x: float, y: float, lead: str, rest: str, size: float = 12.6, width: float | None = None,
              color: str = INK, rest_color: str | None = None) -> float:
    """One line with a bold lead-in followed by normal text; the whole line shrinks to fit ``width`` inches.

    Returns the x position where the line ends.
    """
    while True:
        lead_w = _width_in(page, lead, size, "semibold") + size / 72 * 0.6
        rest_w = _width_in(page, rest, size) if rest else 0.0
        if width is None or lead_w + rest_w <= width or size <= 8:
            break
        size -= 0.4
    page.text(x, y, lead, fontsize=size, fontweight="semibold", color=color, va="center", ha="left")
    if rest:
        page.text(x + lead_w, y, rest, fontsize=size, color=rest_color or color, va="center", ha="left")
    return x + lead_w + rest_w


def signed(value: float, digits: int = 4) -> str:
    """+0.0123 / −0.0123 with a real minus sign; plain 0 for zero."""
    if abs(value) < 0.5 * 10 ** -digits:
        return "0"
    return f"{value:+.{digits}f}".replace("-", "−")


def number(value, digits: int = 0) -> str:
    """1,234,567 or 0.0123 with a fixed number of decimals."""
    return f"{value:,.{digits}f}"


def millions(value: float) -> str:
    return f"{value / 1e6:.2f}M" if LANG == "en" else f"{value / 1e4:,.0f} 万"
