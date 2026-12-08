"""Window for one demo stage: live progress while the program runs, then its figure.

Started by ``demokit.Stage`` as a separate process, so the computation never has to
wait for the screen. It only reads the stage's status file:

    python viewer.py <status.json> <ack file> <session id>

Keys: Esc or Q closes the window, F11 toggles full screen, L or a mouse click (after a
failure) shows the figure of the last successful run. The input method editor is switched
off for this window, so the letter keys work while a Chinese input method is active.

Test without opening a window:

    python viewer.py --render <status.json> <out.png> <width> <height>
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CARDINAL = "#990000"
PALE = "#f4ecec"
FUTURE_EDGE = "#dcc9c9"
FUTURE_TEXT = "#b08a8a"
INK = "#191919"
INK2 = "#666666"
HAIR = "#e7e7e7"
GOOD = "#0aac23"
CRITICAL = "#dc3c3d"
WHITE = "#ffffff"

TRACKER = {
    "en": [("Data", "collection"), ("Data", "processing"), ("Exploration /", "visualization"),
           ("Analysis /", "machine learning"), ("Insight /", "decisions")],
    "zh": [("数据采集",), ("数据处理",), ("探索 / 可视化",), ("分析 / 机器学习",), ("洞察 / 决策",)],
}
TEXT = {
    "en": dict(caption="DSCI 550  ·  Numerai Classic  ·  live demo", stage="STAGE {n} OF 5",
               running="running", done="finished", error="stopped", note="note",
               hint="Esc  close      F11  full screen", started="computed live on this laptop  ·  started {t}",
               failed_title="This stage did not finish", lost="The program stopped unexpectedly. See its console window.",
               last_good="Press L or click to show the figure of the last successful run ({when}).",
               banner="EARLIER RUN  ·  figure saved {when}  ·  not produced by this run",
               waiting="starting …"),
    "zh": dict(caption="DSCI 550  ·  Numerai Classic  ·  现场演示", stage="阶段 {n} / 5",
               running="运行中", done="已完成", error="已停止", note="说明",
               hint="Esc  关闭窗口      F11  全屏", started="在本机现场计算  ·  开始于 {t}",
               failed_title="本阶段未完成", lost="程序意外停止，请查看它的命令行窗口。",
               last_good="按 L 或点击鼠标，显示上一次成功运行生成的图片（{when}）。",
               banner="早先的运行结果  ·  图片保存于 {when}  ·  不是本次运行生成的",
               waiting="正在启动 …"),
}
FONT_FILES = {
    "en": dict(regular=("segoeui.ttf",), semibold=("seguisb.ttf", "segoeuib.ttf"), bold=("segoeuib.ttf",)),
    "zh": dict(regular=("msyh.ttc", "segoeui.ttf"), semibold=("msyhbd.ttc", "msyh.ttc"), bold=("msyhbd.ttc", "msyh.ttc")),
}
FONT_DIR = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"


@lru_cache(maxsize=None)
def font(lang: str, weight: str, size: int):
    for name in FONT_FILES.get(lang, FONT_FILES["en"])[weight]:
        try:
            return ImageFont.truetype(str(FONT_DIR / name), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def read_status(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def clip_text(draw, text: str, fnt, width: float) -> str:
    """Shorten text with an ellipsis so that it fits the given pixel width."""
    if draw.textlength(text, font=fnt) <= width:
        return text
    while text and draw.textlength(text + " …", font=fnt) > width:
        text = text[:-1]
    return text.rstrip() + " …"


@lru_cache(maxsize=8)
def tracker_layer(width: int, height: int, number: int, lang: str) -> Image.Image:
    """White page with the five stage boxes; shapes drawn at 2x and reduced for smooth edges."""
    s = 2
    page = Image.new("RGB", (width * s, height * s), WHITE)
    draw = ImageDraw.Draw(page)
    u = height * s / 100
    margin, gap = 6 * u, 3.2 * u
    top, box_h = 11.5 * u, 15 * u
    box_w = (width * s - 2 * margin - 4 * gap) / 5
    labels = TRACKER.get(lang, TRACKER["en"])
    label_font = font(lang, "bold", int(2.75 * u))
    line_h = 3.7 * u
    for i, lines in enumerate(labels, start=1):
        x0 = margin + (i - 1) * (box_w + gap)
        fill, edge, ink = (CARDINAL, CARDINAL, WHITE) if i == number else \
                          (PALE, CARDINAL, CARDINAL) if i < number else (WHITE, FUTURE_EDGE, FUTURE_TEXT)
        draw.rounded_rectangle([x0, top, x0 + box_w, top + box_h], radius=1.9 * u, fill=fill,
                               outline=edge, width=max(2, int(0.22 * u)))
        y = top + box_h / 2 - line_h * len(lines) / 2
        for line in lines:
            w = draw.textlength(line, font=label_font)
            draw.text((x0 + box_w / 2 - w / 2, y + line_h * 0.08), line, font=label_font, fill=ink)
            y += line_h
        if i < number:  # finished stage: small check in the corner
            cx, cy, r = x0 + box_w - 2.3 * u, top + 2.3 * u, 1.15 * u
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=CARDINAL)
            draw.line([(cx - 0.55 * r, cy + 0.02 * r), (cx - 0.12 * r, cy + 0.45 * r), (cx + 0.58 * r, cy - 0.42 * r)],
                      fill=WHITE, width=max(2, int(0.26 * r)), joint="curve")
        if i < 5:  # arrow to the next stage
            ax, ay = x0 + box_w + gap * 0.16, top + box_h / 2
            aw, shaft = gap * 0.68, 0.55 * u
            color = CARDINAL if i < number else FUTURE_EDGE
            draw.rectangle([ax, ay - shaft, ax + aw * 0.5, ay + shaft], fill=color)
            draw.polygon([(ax + aw * 0.5, ay - 1.35 * u), (ax + aw, ay), (ax + aw * 0.5, ay + 1.35 * u)], fill=color)
    return page.resize((width, height), Image.LANCZOS)


@lru_cache(maxsize=4)
def badge(kind: str, size: int) -> Image.Image:
    """Small status icon (done / active / failed / note) with smooth edges."""
    s = 4
    n = size * s
    icon = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    draw = ImageDraw.Draw(icon)
    if kind == "done":
        draw.ellipse([0, 0, n - 1, n - 1], fill=GOOD)
        draw.line([(n * 0.27, n * 0.52), (n * 0.44, n * 0.69), (n * 0.74, n * 0.33)], fill=WHITE,
                  width=int(n * 0.11), joint="curve")
    elif kind == "failed":
        draw.ellipse([0, 0, n - 1, n - 1], fill=CRITICAL)
        draw.line([(n * 0.32, n * 0.32), (n * 0.68, n * 0.68)], fill=WHITE, width=int(n * 0.11))
        draw.line([(n * 0.68, n * 0.32), (n * 0.32, n * 0.68)], fill=WHITE, width=int(n * 0.11))
    elif kind == "active":
        draw.ellipse([n * 0.18, n * 0.18, n * 0.82, n * 0.82], fill=CARDINAL)
    else:  # note
        draw.ellipse([n * 0.3, n * 0.3, n * 0.7, n * 0.7], fill=INK2)
    return icon.resize((size, size), Image.LANCZOS)


def render_progress(status: dict, width: int, height: int, now: float | None = None,
                    worker_lost: bool = False) -> Image.Image:
    """The page shown while the program runs (or after it failed)."""
    lang = status.get("lang", "en")
    words = TEXT.get(lang, TEXT["en"])
    number = int(status.get("number", 1))
    state = "error" if worker_lost else status.get("state", "running")
    page = tracker_layer(width, height, number, lang).copy()
    draw = ImageDraw.Draw(page)
    u = height / 100
    margin = 6 * u
    now = time.time() if now is None else now
    elapsed = max(0.0, now - float(status.get("started", now)))

    draw.text((margin, 4.4 * u), words["caption"], font=font(lang, "regular", int(2.3 * u)), fill=INK2)
    draw.text((margin, 31.5 * u), words["stage"].format(n=number), font=font(lang, "semibold", int(2.3 * u)),
              fill=CARDINAL)
    title_font = font(lang, "semibold", int(5.4 * u))
    draw.text((margin, 34.6 * u), status.get("name", ""), font=title_font, fill=INK)

    # state pill, right aligned on the title line
    pill_font = font(lang, "semibold", int(2.5 * u))
    if state == "running":
        pill, pill_fill, pill_ink = f"{words['running']}  ·  {elapsed:.0f} s", PALE, CARDINAL
    elif state == "done":
        pill, pill_fill, pill_ink = words["done"], "#e8f6ea", "#006c10"
    else:
        pill, pill_fill, pill_ink = words["error"], "#fbe9e9", "#a4161a"
    pw = draw.textlength(pill, font=pill_font) + 3.6 * u
    px1 = width - margin
    draw.rounded_rectangle([px1 - pw, 36.0 * u, px1, 41.2 * u], radius=2.6 * u, fill=pill_fill)
    draw.text((px1 - pw + 1.8 * u, 36.85 * u), pill, font=pill_font, fill=pill_ink)
    draw.line([(margin, 44.6 * u), (width - margin, 44.6 * u)], fill=HAIR, width=max(1, int(0.12 * u)))

    steps = list(status.get("steps", []))
    area_top, area_bottom = 47.0 * u, 90.5 * u
    if state == "error":
        area_bottom = 74.0 * u
    row_h = min(5.6 * u, (area_bottom - area_top) / max(1, len(steps)))
    row_h = max(row_h, 4.3 * u)
    visible = max(1, int((area_bottom - area_top) // row_h))
    steps = steps[-visible:]
    size = int(min(2.9 * u, row_h * 0.56))
    text_font, detail_font = font(lang, "semibold", size), font(lang, "regular", size)
    secs_font = font(lang, "regular", int(size * 0.92))
    icon = int(size * 1.12)
    y = area_top
    if not steps and state == "running":
        draw.text((margin, y), words["waiting"], font=detail_font, fill=INK2)
    for step in steps:
        kind = step.get("state", "done")
        page.paste(badge(kind if kind in ("done", "active", "failed") else "note", icon),
                   (int(margin), int(y + size * 0.16)), badge(kind if kind in ("done", "active", "failed") else "note", icon))
        x = margin + icon + 1.5 * u
        right = width - margin
        secs = f"{step.get('secs', 0):.1f} s" if kind in ("done", "failed") and step.get("secs", 0) >= 0.05 else ""
        if secs:
            sw = draw.textlength(secs, font=secs_font)
            draw.text((right - sw, y + size * 0.05), secs, font=secs_font, fill=INK2)
            right -= sw + 2.5 * u
        text = step.get("text", "")
        if kind == "active":
            text += " " + "." * (1 + int(now * 2) % 3)
        text = clip_text(draw, text, text_font, right - x)
        draw.text((x, y), text, font=text_font, fill=INK if kind != "note" else INK2)
        detail = step.get("detail", "")
        if detail:
            dx = x + draw.textlength(text, font=text_font) + 1.6 * u
            if right - dx > 12 * u:
                draw.text((dx, y), clip_text(draw, "→  " + detail, detail_font, right - dx), font=detail_font, fill=INK2)
        y += row_h

    if state == "error":
        box_top = 76.5 * u
        draw.rounded_rectangle([margin, box_top, width - margin, 91.0 * u], radius=1.5 * u, fill="#fbe9e9")
        draw.text((margin + 2.2 * u, box_top + 1.5 * u), words["failed_title"],
                  font=font(lang, "semibold", int(2.9 * u)), fill="#a4161a")
        message = words["lost"] if worker_lost and not status.get("error") else str(status.get("error", ""))
        body = font(lang, "regular", int(2.3 * u))
        draw.text((margin + 2.2 * u, box_top + 5.6 * u), clip_text(draw, message, body, width - 2 * margin - 4.4 * u),
                  font=body, fill=INK)
        last = status.get("last_good")
        if last:
            draw.text((margin + 2.2 * u, box_top + 9.4 * u), words["last_good"].format(when=last.get("when", "")),
                      font=body, fill=INK)

    small = font(lang, "regular", int(1.9 * u))
    draw.text((margin, 94.3 * u), words["hint"], font=small, fill=INK2)
    started = time.strftime("%H:%M:%S", time.localtime(float(status.get("started", now))))
    label = words["started"].format(t=started)
    draw.text((width - margin - draw.textlength(label, font=small), 94.3 * u), label, font=small, fill=INK2)
    return page


def fit_figure(image: Image.Image, width: int, height: int, banner: str = "", lang: str = "en") -> Image.Image:
    """The finished figure, scaled to the window on a white page."""
    page = Image.new("RGB", (width, height), WHITE)
    strip = int(height * 0.045) if banner else 0
    scale = min(width / image.width, (height - strip) / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    scaled = image if size == image.size else image.resize(size, Image.LANCZOS)
    page.paste(scaled, ((width - size[0]) // 2, strip + (height - strip - size[1]) // 2))
    if banner:
        draw = ImageDraw.Draw(page)
        draw.rectangle([0, 0, width, strip], fill="#fff3d6")
        fnt = font(lang, "semibold", int(strip * 0.5))
        draw.text(((width - draw.textlength(banner, font=fnt)) / 2, strip * 0.2), banner, font=fnt, fill="#5c4300")
    return page


def render(status: dict, width: int, height: int, show_last_good: bool = False, worker_lost: bool = False):
    """Return (page image, True when the page is the finished figure of this run)."""
    lang = status.get("lang", "en")
    if status.get("state") == "done" and status.get("image"):
        try:
            with Image.open(status["image"]) as figure:
                return fit_figure(figure.convert("RGB"), width, height), True
        except OSError:
            pass
    last = status.get("last_good")
    if show_last_good and last:
        try:
            with Image.open(last["image"]) as figure:
                banner = TEXT.get(lang, TEXT["en"])["banner"].format(when=last.get("when", ""))
                return fit_figure(figure.convert("RGB"), width, height, banner, lang), False
        except OSError:
            pass
    return render_progress(status, width, height, worker_lost=worker_lost), False


def process_alive(pid: int) -> bool:
    try:
        handle = ctypes.windll.kernel32.OpenProcess(0x1000 | 0x00100000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259
    except Exception:
        return True


def plain_keys(handles=()) -> None:
    """Switch the input method editor (IME) off, so that letter keys reach the window as key presses.

    With a Chinese input method active, L or Q would open a text composition instead of acting as a
    shortcut. Call once before the first window exists, then again with the window handles.
    """
    try:
        imm = ctypes.windll.imm32
        if not handles:
            imm.ImmDisableIME(-1)                       # every thread of this process
            return
        imm.ImmAssociateContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        imm.ImmAssociateContext.restype = ctypes.c_void_p
        for handle in handles:
            if handle:
                imm.ImmAssociateContext(handle, None)   # no input context: the IME stays out of this window
    except Exception:
        pass


def window(status_path: Path, ack_path: Path, session: str) -> None:
    for call in (lambda: ctypes.windll.shcore.SetProcessDpiAwareness(2),
                 lambda: ctypes.windll.user32.SetProcessDPIAware()):
        try:
            call()
            break
        except Exception:
            continue
    plain_keys()
    import tkinter as tk
    from PIL import ImageTk

    status = read_status(status_path) or dict(number=1, name="", lang="en", state="running", steps=[],
                                               started=time.time())
    number, lang = int(status.get("number", 1)), status.get("lang", "en")
    root = tk.Tk()
    root.title(f"DSCI 550  ·  {number}/5  ·  {status.get('name', '')}")
    root.configure(bg=WHITE)
    screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry(f"{int(screen_w * 0.8)}x{int(screen_h * 0.8)}+{int(screen_w * 0.1)}+{int(screen_h * 0.08)}")
    try:
        root.state("zoomed")
    except tk.TclError:
        pass
    try:
        icon = Image.new("RGB", (64, 64), CARDINAL)
        ImageDraw.Draw(icon).text((20, 2), str(number), font=font("en", "bold", 48), fill=WHITE)
        root._icon = ImageTk.PhotoImage(icon)
        root.iconphoto(False, root._icon)
    except Exception:
        pass
    label = tk.Label(root, bg=WHITE, bd=0, highlightthickness=0)
    label.pack(fill="both", expand=True)
    state = dict(status=status, mtime=0.0, key=None, drawn=0.0, full=False, last_good=False, acked=False,
                 lost=False, checked=0.0)

    def close(_event=None):
        root.destroy()

    def toggle_full(_event=None):
        state["full"] = not state["full"]
        root.attributes("-fullscreen", state["full"])

    def show_last(_event=None):
        current = state["status"]
        if (current.get("state") == "error" or state["lost"]) and current.get("last_good"):
            state["last_good"] = not state["last_good"]
            state["key"] = None

    for key in ("<Escape>", "q", "Q"):
        root.bind(key, close)
    root.bind("<F11>", toggle_full)
    root.bind("l", show_last)
    root.bind("L", show_last)
    root.bind("<Button-1>", show_last)                  # same as L, for a presenter holding the mouse
    root.update_idletasks()
    try:
        user32 = ctypes.windll.user32
        user32.GetParent.argtypes, user32.GetParent.restype = [ctypes.c_void_p], ctypes.c_void_p
        plain_keys((root.winfo_id(), user32.GetParent(root.winfo_id())))
    except Exception:
        pass

    def tick():
        try:
            mtime = status_path.stat().st_mtime
        except OSError:
            mtime = state["mtime"]
        if mtime != state["mtime"]:
            fresh = read_status(status_path)
            if fresh is not None:
                if fresh.get("session") != session:  # a newer run of this stage owns the file now
                    root.destroy()
                    return
                state["status"], state["mtime"] = fresh, mtime
        current = state["status"]
        now = time.time()
        if current.get("state") == "running" and now - state["checked"] > 1.0:
            state["checked"] = now
            state["lost"] = not process_alive(current.get("pid", 0))
        width, height = label.winfo_width(), label.winfo_height()
        if width > 50 and height > 50:
            running = current.get("state") == "running" and not state["lost"]
            key = (state["mtime"], width, height, state["last_good"], state["lost"])
            if key != state["key"] or (running and now - state["drawn"] > 0.45):
                page, final = render(current, width, height, state["last_good"], state["lost"])
                photo = ImageTk.PhotoImage(page)
                label.configure(image=photo)
                label.image = photo
                state["key"], state["drawn"] = key, now
                if final and not state["acked"]:
                    root.update_idletasks()
                    try:
                        ack_path.write_text(session, encoding="utf-8")
                    except OSError:
                        pass
                    state["acked"] = True
        root.after(90, tick)

    root.lift()
    root.attributes("-topmost", True)
    root.after(700, lambda: root.attributes("-topmost", False))
    root.after(60, root.focus_force)
    root.after(30, tick)
    root.mainloop()


def main(argv: list[str]) -> int:
    if len(argv) >= 6 and argv[1] == "--render":
        status = read_status(Path(argv[2])) or {}
        flags = argv[6:]
        page, _ = render(status, int(argv[4]), int(argv[5]), "--last-good" in flags, "--lost" in flags)
        page.save(argv[3])
        return 0
    if len(argv) != 4:
        print(__doc__)
        return 2
    window(Path(argv[1]), Path(argv[2]), argv[3])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
