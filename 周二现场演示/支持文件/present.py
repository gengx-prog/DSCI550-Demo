"""Run the numbered classroom demonstrations using the bundled CPU interpreter."""
import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import math
import msvcrt
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep

SUPPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(SUPPORT))
from checks import KIT, check_history, check_round, require, show_counterexample
from result_page import render_result

ROOT = SUPPORT.parent
RUNS = ROOT / "运行结果"
CURRENT = RUNS / "当前场次.txt"
PREDICT = "01_股票排名"
HISTORY = "02_单日复算"
SCORES = "03_历史成绩.txt"
PAGE = "最终结果.html"


def save_text(path, content, encoding="utf-8"):
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(content, encoding=encoding)
    staged.replace(path)


@contextmanager
def exclusive_run():
    RUNS.mkdir(exist_ok=True)
    with (RUNS / ".lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise ValueError("另一个演示程序正在运行。请等当前窗口显示完成后再启动下一项。") from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


class StageRequired(ValueError):
    def __init__(self, message, next_stage):
        super().__init__(message)
        self.next_stage = next_stage


def select_run(step, run_id=None):
    if step in ("all", "1"):
        if run_id is not None:
            raise StageRequired("演示程序1会建立新场次。请从程序1重新开始。", 1)
        folder = RUNS / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        folder.mkdir()
        save_text(CURRENT, folder.name)
        return folder
    if run_id is None and not CURRENT.is_file():
        raise StageRequired("请先运行演示程序1，为本次现场测试建立场次。", 1)
    name = CURRENT.read_text(encoding="utf-8").strip() if run_id is None else run_id
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}_[0-9]{6}", name):
        raise StageRequired("场次编号无效，请从演示程序1开始。", 1)
    folder = (RUNS / name).resolve()
    if folder.parent != RUNS.resolve() or folder.name != name or not folder.is_dir():
        raise StageRequired("找不到指定场次，请从演示程序1开始。", 1)
    if run_id is None and (folder / PAGE).is_file():
        raise StageRequired("上一场已完成三项测试。请先运行演示程序1，开始新的一场。", 1)
    if not all((folder / PREDICT / file).is_file() for file in ("run.json", "baseline.csv", "q79.csv")):
        raise StageRequired("本场的演示程序1尚未成功。请重新运行演示程序1。", 1)
    if step == "3" and not (folder / HISTORY / "scores.csv").is_file():
        raise StageRequired("本场的演示程序2尚未完成，请先运行演示程序2。", 2)
    return folder


def run_model(args, report):
    # Match LightGBM's UTF-8 model paths to the Windows C runtime.
    entry = ("import locale, runpy; locale.setlocale(locale.LC_CTYPE, '.UTF-8'); "
             "runpy.run_path('run.py', run_name='__main__')")
    report("运行 run.py " + " ".join(map(str, args[:args.index("--out")] if "--out" in args else args)))
    start = monotonic()
    proc = subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", "-c", entry, *args],
                          cwd=KIT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace",
                          creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    report("\n".join(line for line in proc.stdout.splitlines() if not line.startswith("Saved to ")))
    require(proc.returncode == 0, f"模型程序退出，代码 {proc.returncode}。")
    report(f"计算用时 {monotonic() - start:.1f} 秒。")
    return proc.stdout


def checked_model_output(run, name, args, check, reference, report):
    destination = run / name
    if destination.exists():
        report("本场已完成此项，复核已保存的结果。")
        return check(destination, reference, report)
    # Only a checked, complete output directory counts as a finished stage.
    with TemporaryDirectory(dir=run) as work:
        staged = Path(work) / name
        run_model([*args, "--device", "cpu", "--out", staged], report)
        data = check(staged, reference, report)
        staged.rename(destination)
    report(f"已保存到 {destination.relative_to(ROOT)}。")
    return data


def score_history(run, reference, report):
    output = run_model(["scores"], report)
    rows = {}
    for line in output.splitlines():
        split, _, fields = line.replace("Q79 higher=", "higher=").strip().partition(" ")
        if split in ("tuning", "holdout"):
            rows[split] = dict(item.split("=") for item in fields.split())
    holdout = rows["holdout"]
    dates, wins = int(holdout["dates"]), int(holdout["higher"])
    base, q79 = float(holdout["Baseline"]), float(holdout["Q79"])
    archive = reference["full_gpu_replay"]
    require(int(rows["tuning"]["dates"]) + dates == archive["dates"] and (dates, wins) == (187, 174)
            and math.isclose(base, archive["later_mean_baseline"], abs_tol=1e-10, rel_tol=0)
            and math.isclose(q79, archive["later_mean_q79"], abs_tol=1e-10, rel_tol=0),
            "归档逐日成绩的汇总与参考记录不符。")
    save_text(run / SCORES, output, "utf-8-sig")
    return dict(holdout_dates=dates, holdout_baseline=base, holdout_q79=q79, higher=wins)


def publish(run, data):
    files = dict(baseline_csv=run / PREDICT / "baseline.csv", q79_csv=run / PREDICT / "q79.csv",
                 history_csv=run / HISTORY / "scores.csv", scores_txt=run / SCORES)
    for folder in (run, ROOT):
        links = {key: path.relative_to(folder).as_posix() for key, path in files.items()}
        save_text(folder / PAGE, render_result(data, links))
    return ROOT / PAGE


def present(args):
    run = select_run(args.step, args.run_id)
    reference = json.loads((KIT / "VERIFICATION.json").read_text(encoding="utf-8"))
    timed = args.step == "all" and args.timed and not args.gui
    start = monotonic()
    with (run / "演示记录.txt").open("a", encoding="utf-8-sig") as log:
        def report(line):
            print(line, flush=True)
            print(line, file=log, flush=True)

        def cue(seconds, line):
            if timed:
                sleep(max(0, start + seconds - monotonic()))
            elapsed = int(monotonic() - start)
            report(f"\n[{elapsed // 60:02d}:{elapsed % 60:02d}] {line}")

        def silent_report(_line):
            pass  # Final assembly rechecks earlier stages without repeating console output.

        report(f"DSCI 550  |  Numerai 股票排名  |  场次 {run.name}")
        if timed:
            report("十分钟自动演示。03:45 开始程序2，06:30 开始程序3，10:00 打开最终结果。")
        live_ref = reference["round1399_cpu"]
        day_ref = reference["cpu_historical_date_check"]
        if args.step in ("all", "1"):
            cue(0, "演示程序1　给同一批股票打分")
            report("先猜一猜，两套模型会把同一只股票排在什么位置？")
            report("Baseline 读取 100 个特征。Q79 读取 1,039 个数值特征，组合 7 个树模型与 4 个神经网络。")
            data = checked_model_output(run, PREDICT, ["predict"], check_round, live_ref, report)
            cue(120, "对比 000100 KR 和 000120 KR。哪只股票的两套排名分歧更大？")
            if args.step == "1":
                report("演示程序1已完成。下一步请双击「演示程序2」。")
        if args.step in ("all", "2"):
            cue(225, "演示程序2　用后来取得的标签复算一个历史日期")
            data = checked_model_output(run, HISTORY, ["history", "--date", day_ref["date"]],
                                        check_history, day_ref, report)
            cue(315, "请比较现场 CORR 与归档 CORR。哪套模型在这一天与目标的相关性更高？")
            if args.step == "2":
                report("演示程序2已完成。下一步请双击「演示程序3」。")
        if args.step in ("all", "3"):
            cue(390, "演示程序3　比较 187 个后期日期，汇总本场结果")
            period = score_history(run, reference, report)
            report("请看 holdout 行。每个日期权重相同，每天各算一次 CORR。")
            cue(480, "举一个 Baseline 领先的日期。怎样解释单日与长期平均的差别？")
            counter = show_counterexample(report)
            cue(540, "读完两份排名，要判断 Round 1399 当天谁排得更好，还需要哪些标签？")
            report("请结合刚才的单日复算解释。最后一屏会列出本场的三项结果。")
            cue(600, "核对同一场次的三项输出，生成最终结果。")
            live = check_round(run / PREDICT, live_ref, silent_report)
            history = check_history(run / HISTORY, day_ref, silent_report)
            data = dict(run_label=f"三项全部通过　·　场次 {run.name}", **live, **history, **period, **counter)
            page = publish(run, data)
            data["page"] = str(run / PAGE)
            report(f"三项全部通过。后期平均 CORR 从 {period['holdout_baseline']:.5f} 到 "
                   f"{period['holdout_q79']:.5f}，Q79 在 {period['higher']}/{period['holdout_dates']} 天领先。")
            report(f"最终结果已保存到 {page}。演示结束。")
            if not args.no_open and not args.gui:
                try:
                    os.startfile(str(page))
                except OSError:
                    report("请双击文件夹中的「最终结果.html」查看。")
    return dict(stage=3 if args.step == "all" else int(args.step), run_id=run.name, folder=str(run), data=data)


def main():
    parser = argparse.ArgumentParser(description="按顺序运行 Numerai 现场演示")
    parser.add_argument("step", choices=("all", "1", "2", "3"))
    parser.add_argument("--timed", action="store_true", help="按十分钟讲解安排推进总流程")
    parser.add_argument("--no-open", action="store_true", help="保存结果页并在控制台结束")
    parser.add_argument("--gui", action="store_true", help="向图形演示窗口返回本步结果")
    parser.add_argument("--run-id", help="在指定场次继续演示程序2或3")
    try:
        args = parser.parse_args()
    except SystemExit as exc:
        if not exc.code or "--gui" not in sys.argv[1:]:
            raise
        error = dict(message="启动参数无效。请从演示程序入口重新启动。", next_stage=1)
        print("GUI_ERROR " + json.dumps(error, ensure_ascii=True), flush=True)
        return exc.code
    try:
        with exclusive_run():
            result = present(args)
        if args.gui:
            print("GUI_RESULT " + json.dumps(result, ensure_ascii=True, allow_nan=False), flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        message = str(exc) or "演示已中断。"
        if args.gui:
            error = dict(message=message, next_stage=getattr(exc, "next_stage", 0))
            print("GUI_ERROR " + json.dumps(error, ensure_ascii=True), flush=True)
        else:
            print(f"本场未完成。{message}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
