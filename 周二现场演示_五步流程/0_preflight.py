"""Before the demo - run all five programs once, without their windows, and report.

Run this once on the presentation laptop shortly before presenting. It

  1. checks that the bundled Python, the data snapshot and the models are in place;
  2. runs programs 1 to 5 in order (no windows) and times each one;
  3. checks that every program produced its figure;
  4. leaves the files in the disk cache, so the live runs start quickly.

Nothing here is part of the demo itself: every program computes its results again
when it is clicked.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "support"))  # noqa: E401,E702

from demokit import (DATA, FIGURES, LANG, MODELS, PROGRAM_FILES, RESULTS, ROOT, RUNTIME, STAGES, T, figure_path,
                     fmt_seconds, hold_console, read_json, stage_name)

import functools
import os
import subprocess
import time

print = functools.partial(print, flush=True)      # keep this report in order with the programs' own output

REQUIRED = [RUNTIME, DATA / "train.parquet", DATA / "validation.parquet", DATA / "features.json", DATA / "manifest.json",
            MODELS / "Q79" / "model.json", MODELS / "Q79" / "evidence" / "Q79_per_date_CORR.csv",
            MODELS / "historical" / "routes.json", MODELS / "baseline_checkpoint" / "per_date_CORR.csv",
            MODELS / "examples" / "round1399.parquet"]


def window_works():
    """Can this computer open the progress window? (Creates one off screen and closes it again.)"""
    code = ("import tkinter; from PIL import Image, ImageTk; root = tkinter.Tk(); root.withdraw(); "
            "ImageTk.PhotoImage(Image.new('RGB', (8, 8))); root.update(); root.destroy(); print('ok')")
    result = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", code], capture_output=True, text=True, timeout=60)
    return result.returncode == 0 and "ok" in result.stdout, (result.stderr or "").strip().splitlines()[-1:] or [""]


def main():
    line = "=" * 74
    print(f"\n{line}\n  DSCI 550 - {T('checks before the demo', '演示前检查')}\n{line}")
    print(f"  {T('Folder', '文件夹')}: {ROOT}")
    print(f"  {T('Display language', '显示语言')}: {'中文' if LANG == 'zh' else 'English'}"
          f"   ({T('change it in', '可在此文件中修改')} 显示语言.txt)")

    missing = [path for path in REQUIRED if not path.is_file()]
    for path in missing:
        print(f"  [!!] {T('missing', '缺少文件')}: {path}")
    if missing:
        print(f"\n  {T('The demo folder is incomplete. Copy the whole folder again.', '演示文件夹不完整，请重新复制整个文件夹。')}")
        return 1
    print(f"  [ok] {T('bundled Python, data snapshot and models are in place', '自带 Python、数据快照和模型文件齐全')}")
    works, why = window_works()
    print(f"  [{'ok' if works else '!!'}] " + (T("the progress window can be opened", "可以打开进度窗口") if works else
                                           T(f"the progress window cannot be opened ({why[0]}); figures will open in the image viewer",
                                             f"无法打开进度窗口（{why[0]}）；图片将改用系统看图程序打开")))

    results = []
    started = time.perf_counter()
    environment = dict(os.environ, DEMO_BUNDLED_PYTHON="1", DEMO_NO_PAUSE="1")
    for number in sorted(PROGRAM_FILES):
        tick = time.perf_counter()
        run_started = time.time()
        code = subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT / PROGRAM_FILES[number]), "--no-show"],
                              env=environment).returncode
        figure = figure_path(number)
        fresh = figure.is_file() and figure.stat().st_mtime >= run_started - 1
        results.append(dict(number=number, seconds=time.perf_counter() - tick, passed=code == 0 and fresh))
        if not results[-1]["passed"]:
            break                                       # the later programs build on this one

    total = time.perf_counter() - started
    print(f"\n{line}\n  {T('Result', '检查结果')}\n{line}")
    for item in results:
        mark = "ok" if item["passed"] else "!!"
        print(f"  [{mark}] {item['number']}  {stage_name(item['number']):<30} {fmt_seconds(item['seconds']):>10}   "
              f"{figure_path(item['number']).name if item['passed'] else T('did not finish - see the messages above', '未完成，请看上面的信息')}")
    everything = len(results) == len(PROGRAM_FILES) and all(item["passed"] for item in results)
    collection = read_json(RESULTS / "collection.json") or {}
    modelling = read_json(RESULTS / "modelling.json") or {}
    if everything:
        online = collection.get("api_online")
        live = modelling.get("live_round", {})
        recheck = (modelling.get("q79") or {}).get("recheck", {})
        print(f"\n  {T('Numerai API reachable', 'Numerai 接口可连接')}: {T('yes', '是') if online else T('NO - the demo will use the saved live round', '否——演示将使用已保存的实时轮次')}")
        print(f"  {T('Live round', '实时轮次')}: {live.get('round')}  ({live.get('date')}, {live.get('rows', 0):,} {T('stocks', '只股票')})"
              f"{'' if 'q79_seconds' in live else T('   Q79 could NOT rank it', '   Q79 未能给它排名')}")
        print(f"  {T('Q79 re-scored live', 'Q79 现场重算')}: {T('yes', '是') if recheck.get('done') else T('NO', '否')}")
        print(f"\n  {T('All five programs passed', '五个程序全部通过')}  ·  {T('total', '合计')} {fmt_seconds(total)}")
        print(f"  {T('Figures', '图片位置')}: {FIGURES}")
        print(f"\n  {T('Ready. During the demo, double-click the launchers 1 to 5 in order (the .cmd files).', '准备就绪。演示时按顺序双击“运行1”到“运行5”这五个 .cmd 文件。')}")
    else:
        print(f"\n  {T('NOT ready: fix the problem above and run this check again.', '尚未就绪：请先解决上面的问题，再重新运行本检查。')}")
    return 0 if everything else 1


if __name__ == "__main__":
    status = main()
    hold_console()
    sys.exit(status)
