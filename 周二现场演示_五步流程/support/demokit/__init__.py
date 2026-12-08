"""Shared plumbing for the five live-demo programs.

Each program imports this package first. It
  1. re-launches the program under the bundled Python, so every click runs the
     same tested environment whichever interpreter started it;
  2. defines where data, models and outputs live;
  3. picks the display language (English or Chinese);
  4. provides ``run`` / ``Stage``: the step-by-step progress window and the final
     figure window that each program reports to.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

SUPPORT = Path(__file__).resolve().parent.parent        # .../support
ROOT = SUPPORT.parent                                   # the demo folder: the five programs live here
PROGRAMS = ROOT
RUNTIME = SUPPORT / "runtime" / "python.exe"


def _relaunch_under_bundled_python() -> None:
    """Run the calling program with support/runtime/python.exe (UTF-8 mode)."""
    if os.environ.get("DEMO_BUNDLED_PYTHON") == "1" or not RUNTIME.is_file():
        return
    try:
        already = Path(sys.executable).resolve() == RUNTIME.resolve() and sys.flags.utf8_mode
    except OSError:
        already = False
    if already:
        os.environ["DEMO_BUNDLED_PYTHON"] = "1"
        return
    script = getattr(sys.modules.get("__main__"), "__file__", None)
    if not script:  # interactive session: keep the current interpreter
        return
    env = dict(os.environ, DEMO_BUNDLED_PYTHON="1")
    sys.exit(subprocess.call([str(RUNTIME), "-X", "utf8", "-B", str(script), *sys.argv[1:]], env=env))


_relaunch_under_bundled_python()

# ---------------------------------------------------------------------------
# Environment shared by every stage
# ---------------------------------------------------------------------------
os.environ.setdefault("MPLCONFIGDIR", str(SUPPORT / "mplconfig"))
os.environ.setdefault("MPLBACKEND", "Agg")
try:  # LightGBM hands UTF-8 file names to the C runtime; the demo folder has a Chinese name.
    import locale

    locale.setlocale(locale.LC_CTYPE, ".UTF-8")
except Exception:  # pragma: no cover - only affects non-ASCII model paths
    pass
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DATA = SUPPORT / "data" / "v6.0"            # raw Numerai v6.0 snapshot
MODELS = SUPPORT / "models"                 # Q79 package, archived baseline, archived scores
OUT = ROOT / "outputs"
FIGURES = OUT / "figures"                   # one PNG per stage
PROCESSED = OUT / "processed"               # written by stage 2
RESULTS = OUT / "results"                   # written by stages 1, 4, 5
LIVE = OUT / "live"                         # live rounds downloaded by stage 1
STATUS = OUT / "status"                     # progress files read by the window

STAGES = {
    1: ("Data collection", "数据采集"),
    2: ("Data processing", "数据处理"),
    3: ("Exploration / visualization", "探索 / 可视化"),
    4: ("Analysis / machine learning", "分析 / 机器学习"),
    5: ("Insight / decisions", "洞察 / 决策"),
}
FIGURE_FILES = {
    1: "1_data_collection.png",
    2: "2_data_processing.png",
    3: "3_exploration_visualization.png",
    4: "4_analysis_machine_learning.png",
    5: "5_insight_decisions.png",
}
PROGRAM_FILES = {
    1: "1_data_collection.py",
    2: "2_data_processing.py",
    3: "3_exploration_visualization.py",
    4: "4_analysis_machine_learning.py",
    5: "5_insight_decisions.py",
}


def _read_language() -> str:
    """'en' or 'zh', from the one-word file 显示语言.txt in the demo folder."""
    choice = os.environ.get("DEMO_LANG", "")
    if not choice:
        try:
            for line in (ROOT / "显示语言.txt").read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    choice = line.split()[0]
                    break
        except OSError:
            pass
    return "zh" if choice.lower().startswith(("zh", "cn", "中")) else "en"


LANG = _read_language()


def T(english: str, chinese: str) -> str:
    """Pick the text for the display language."""
    return chinese if LANG == "zh" else english


def stage_name(number: int) -> str:
    return T(*STAGES[number])


def figure_path(number: int) -> Path:
    return FIGURES / FIGURE_FILES[number]


def fmt_seconds(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds < 60 else f"{int(seconds // 60)} min {seconds % 60:.0f} s"


def write_json(path: Path, value) -> None:
    """Replace a JSON file atomically (the progress window may be reading it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(value, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for attempt in range(40):
        try:
            os.replace(staged, path)
            return
        except PermissionError:
            time.sleep(0.02)
    os.replace(staged, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class Stage:
    """Progress reporting for one program: console lines plus the progress window."""

    def __init__(self, number: int):
        self.number = number
        self.name = stage_name(number)
        self.show = "--no-show" not in sys.argv
        self.started = datetime.now()
        self._t0 = time.perf_counter()
        self.session = self.started.strftime("%Y%m%d-%H%M%S-") + str(os.getpid())
        self.steps: list[dict] = []
        self.state = "running"
        self.status_path = STATUS / f"stage{number}.json"
        self.ack_path = STATUS / f"stage{number}.ack"
        self._viewer = None
        for folder in (FIGURES, PROCESSED, RESULTS, LIVE, STATUS):
            folder.mkdir(parents=True, exist_ok=True)
        previous = figure_path(number)
        self._last_good = None
        if previous.is_file():
            self._last_good = dict(image=str(previous),
                                   when=datetime.fromtimestamp(previous.stat().st_mtime).strftime("%Y-%m-%d %H:%M"))
        print(f"\n=== DSCI 550 · {T('Stage', '阶段')} {number}/5 · {self.name} ===", flush=True)
        try:  # name the console window, so it is easy to tell apart on the taskbar
            import ctypes

            ctypes.windll.kernel32.SetConsoleTitleW(f"DSCI 550 - {number}/5 - {STAGES[number][0]}")
        except Exception:
            pass
        self._publish()
        if self.show:
            self._open_window()

    # -- progress ---------------------------------------------------------
    def elapsed(self) -> float:
        return time.perf_counter() - self._t0

    @contextmanager
    def step(self, text: str):
        """Time one step; set ``.detail`` inside the block to report its result."""
        record = dict(text=text, detail="", state="active", secs=0.0)
        self.steps.append(record)
        self._publish()
        print(f"  ...  {text}", flush=True)
        handle = _StepHandle(record)
        tick = time.perf_counter()
        try:
            yield handle
        except BaseException:
            record["state"] = "failed"
            record["secs"] = time.perf_counter() - tick
            self._publish()
            raise
        record["state"] = "note" if handle.fallback else "done"
        record["secs"] = time.perf_counter() - tick
        self._publish()
        tail = f"  ->  {record['detail']}" if record["detail"] else ""
        print(f"  [{'i' if handle.fallback else 'ok'}]{' ' * handle.fallback} {text}{tail}  ({fmt_seconds(record['secs'])})", flush=True)

    def note(self, text: str, detail: str = "") -> None:
        """Add a finished line without timing (for example: a fallback that was taken)."""
        self.steps.append(dict(text=text, detail=detail, state="note", secs=0.0))
        self._publish()
        print(f"  [i]  {text}{'  ->  ' + detail if detail else ''}", flush=True)

    # -- result -----------------------------------------------------------
    def finish(self, figure) -> Path:
        """Save the stage figure and hand it to the window."""
        target = figure_path(self.number)
        staged = target.with_name(target.stem + ".rendering.png")
        figure.savefig(staged, dpi=figure.dpi, facecolor=figure.get_facecolor())
        os.replace(staged, target)
        self.state = "done"
        self._publish(image=str(target))
        print(f"  {T('Figure saved', '图片已保存')}: {target}", flush=True)
        print(f"  {T('Stage finished in', '本阶段用时')} {fmt_seconds(self.elapsed())}", flush=True)
        if self.show and not self._wait_for_window():
            try:  # the window is unavailable: open the PNG with the default image viewer
                os.startfile(str(target))  # type: ignore[attr-defined]
            except OSError:
                print(f"  {T('Open the figure manually', '请手动打开图片')}: {target}", flush=True)
        return target

    def fail(self, message: str) -> None:
        self.state = "error"
        self._publish(error=message)

    # -- internals --------------------------------------------------------
    def _publish(self, **extra) -> None:
        status = dict(number=self.number, name=self.name, lang=LANG, state=self.state,
                      session=self.session, pid=os.getpid(), started=self.started.timestamp(),
                      steps=self.steps, last_good=self._last_good, **extra)
        try:
            write_json(self.status_path, status)
        except OSError:
            pass

    def _open_window(self) -> None:
        try:
            self.ack_path.unlink(missing_ok=True)
            log = open(STATUS / f"stage{self.number}_window.log", "w", encoding="utf-8")
            self._viewer = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-B", str(Path(__file__).with_name("viewer.py")),
                 str(self.status_path), str(self.ack_path), self.session],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            print(f"  [i]  {T('Progress window unavailable', '无法打开进度窗口')}: {exc}", flush=True)
            self._viewer = None

    def _wait_for_window(self, seconds: float = 8.0) -> bool:
        """True once the window confirms that it is showing the finished figure."""
        if self._viewer is None:
            return False
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            if self.ack_path.is_file():
                return True
            if self._viewer.poll() is not None:
                return False
            time.sleep(0.05)
        return False


class _StepHandle:
    def __init__(self, record: dict):
        self._record = record
        self.fallback = False           # set to True when the step could not do its job and the program carries on

    @property
    def detail(self) -> str:
        return self._record["detail"]

    @detail.setter
    def detail(self, value: str) -> None:
        self._record["detail"] = str(value)


def run(number: int, main) -> None:
    """Run ``main(stage)`` for one program and report success or failure."""
    stage = Stage(number)
    try:
        main(stage)
    except KeyboardInterrupt:
        stage.fail(T("Stopped by the presenter.", "已由主讲人中止。"))
        sys.exit(1)
    except Exception as exc:  # show the reason in the window and keep the console open
        traceback.print_exc()
        stage.fail(f"{type(exc).__name__}: {exc}")
        print(f"\n  {T('This stage did not finish', '本阶段未完成')}: {exc}", flush=True)
        hold_console(stage.show)
        sys.exit(1)


def hold_console(wanted: bool = True) -> None:
    """Keep a double-clicked console window open until Enter is pressed (for example after a failure)."""
    try:
        if wanted and not os.environ.get("DEMO_NO_PAUSE") and sys.stdin is not None and sys.stdin.isatty():
            input(T("  Press Enter to close this window ... ", "  按回车键关闭此窗口 ... "))
    except (EOFError, OSError):
        pass


def ensure_stage_outputs(number: int, required: list[Path], stage: Stage) -> None:
    """Run an earlier program without its window when its outputs are missing."""
    if all(path.is_file() for path in required):
        return
    text = T(f"Outputs of stage {number} not found: running program {number} first",
             f"未找到阶段 {number} 的输出：先运行程序 {number}")
    with stage.step(text) as step:
        result = subprocess.run([sys.executable, "-X", "utf8", "-B", str(PROGRAMS / PROGRAM_FILES[number]),
                                 "--no-show"], env=dict(os.environ, DEMO_BUNDLED_PYTHON="1"))
        if result.returncode or not all(path.is_file() for path in required):
            raise RuntimeError(T(f"Program {number} failed; run it on its own to see why.",
                                 f"程序 {number} 运行失败，请单独运行查看原因。"))
        step.detail = T("done", "完成")
