"""Run and check the three parts of the offline Numerai classroom demo."""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep


ROOT = Path(__file__).resolve().parent
KIT = ROOT / "Numerai_Baseline_Q79_Run_Kit" / "Numerai_Run_Kit"
PYTHON = KIT / ".venv" / "Scripts" / "python.exe"
# The package records an eight-place CPU/GPU difference for Round 1399.
RANK_TOLERANCE = 10
CORR_TOLERANCE = 1e-5


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def predictions(path, count):
    rows = read_csv(path)
    table = {row["numerai_ticker"]: float(row["prediction"]) for row in rows}
    require(len(rows) == len(table) == count and "" not in table,
            f"{path.name} 的行数或唯一股票数与参考值 {count} 不符。")
    require(all(0 <= score <= 1 for score in table.values()) and len(set(table.values())) > 1,
            f"{path.name} 的预测值需要在 0 到 1 之间，并能区分股票。")
    return table


def check_round(folder, reference, report):
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    for field in ("quarter", "date", "rows", "input_sha256", "device"):
        require(meta[field] == reference[field], f"run.json 的 {field} 与 Round 1399 记录不符。")
    count = reference["rows"]
    base = predictions(folder / "baseline.csv", count)
    q79 = predictions(folder / "q79.csv", count)
    saved = predictions(KIT / "examples" / "expected_q79_round1399.csv", count)
    require(base.keys() == q79.keys() == saved.keys(), "两套预测和参考文件中的股票集合需要相同。")
    distance = max(abs(q79[ticker] - saved[ticker]) for ticker in q79) * count
    require(distance <= RANK_TOLERANCE + 1e-8,
            f"Q79 与归档 GPU 排名的最大差为 {distance:.2f} 名，超过 {RANK_TOLERANCE} 名。")
    report(f"通过　两份预测各有 {count:,} 只不同股票，股票集合一致，预测值均在 [0, 1]。")
    report(f"Q79 与归档 GPU 结果逐只比对，最大相差 {distance:.2f} 名（现场容差 {RANK_TOLERANCE} 名）。")
    report("同一股票的预测百分位（数值越大，排名越靠前）")
    report(f"{'ticker':<14} {'Baseline':>10} {'Q79':>10}")
    for ticker in sorted(q79)[:3]:
        report(f"{ticker:<14} {base[ticker]:>10.2%} {q79[ticker]:>10.2%}")


def check_history(folder, reference, report):
    rows = read_csv(folder / "scores.csv")
    require(len(rows) == 1, "单日重算应产生一行成绩。")
    row = rows[0]
    require((row["date"], row["rows"]) == (reference["date"], reference["rows"]),
            "单日重算的日期或股票数与参考记录不符。")
    for name in ("Baseline", "Q79"):
        score = float(row[name])
        archived = "archive_" + name.lower()
        target = float(reference[archived])
        require(math.isclose(float(row[archived]), target, abs_tol=1e-12, rel_tol=0)
                and math.isclose(float(row["difference_" + name.lower()]), score - target,
                                 abs_tol=1e-12, rel_tol=0),
                f"{name} 的输出中归档成绩或差值与参考记录不符。")
        require(math.isclose(score, target, abs_tol=CORR_TOLERANCE, rel_tol=0),
                f"{name} 的历史 CORR 与归档相差超过 {CORR_TOLERANCE:g}。")
        report(f"{name:<8} 现场 CORR {score:.8f}    归档 {target:.8f}    差 {score - target:+.8f}")
    report(f"通过　{row['date']} 共 {int(row['rows']):,} 只股票，两项 CORR 均在绝对容差 {CORR_TOLERANCE:g} 内。")


def show_counterexample(report):
    date = "2023-04-14"
    report(f"后期反例　{date} 同日归档 CORR")
    scores = {}
    for name, relative in (("Baseline", "baseline_checkpoint/per_date_CORR.csv"),
                           ("Q79", "Q79/evidence/Q79_per_date_CORR.csv")):
        rows = [row for row in read_csv(KIT / relative) if row["split"] == "holdout" and row["date"] == date]
        require(len(rows) == 1, f"{name} 的后期成绩表应当包含 {date} 的唯一记录。")
        scores[name] = float(rows[0]["CORR"])
        report(f"{name:<8} {scores[name]:+.8f}")
    require(scores["Baseline"] > scores["Q79"], f"请核对反例 {date} 的两项 CORR。")


def run_step(args, report):
    report(f"> run.py {subprocess.list2cmdline([str(arg) for arg in args])}")
    started = perf_counter()
    # LightGBM passes UTF-8 filenames to the Windows C runtime. Match that
    # encoding before run.py loads the models from the Chinese project path.
    entry = (
        "import locale, runpy; locale.setlocale(locale.LC_CTYPE, '.UTF-8'); "
        "runpy.run_path('run.py', run_name='__main__')"
    )
    with subprocess.Popen(
        [PYTHON, "-u", "-c", entry, *args], cwd=KIT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        errors="replace",
    ) as process:
        lines = []
        for line in process.stdout:
            lines.append(line.rstrip())
            report(lines[-1])
        status = process.wait()
    report(f"{args[0]} 耗时 {perf_counter() - started:.1f} 秒")
    if status:
        raise RuntimeError(f"run.py {args[0]} 退出码为 {status}，详见上方输出。")
    return lines


def main():
    parser = argparse.ArgumentParser(description="分三步运行 Numerai 现场测试")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--manual", action="store_true", help="由主讲人按回车开始每项测试")
    modes.add_argument("--auto", action="store_true", help="快速自测，跳过全部讲解时间")
    args = parser.parse_args()
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("demo_%Y%m%d_%H%M%S_"), dir=outputs))
    with (folder / "summary.txt").open("w", encoding="utf-8-sig") as log:
        def report(line):
            print(line, flush=True)
            print(line, file=log, flush=True)

        def cue(seconds, title, manual_prompt=False):
            if not args.manual and not args.auto:
                sleep(max(0, started + seconds - perf_counter()))
            elapsed = int(perf_counter() - started)
            report(f"\n[{elapsed // 60:02}:{elapsed % 60:02}] {title}")
            if args.manual and manual_prompt:
                input("按回车开始本步测试 … ")

        try:
            started = perf_counter()
            report("Numerai 现场测试  |  Baseline 与 Q79")
            report(f"本次测试结果保存在 {folder}")
            if not args.manual and not args.auto:
                report("十分钟演示已开始。00:45 预测，03:45 复算，06:30 汇总，09:00 问答。")
            cue(0, "开场　同一天、同一批股票，两套模型会把它们排在什么位置？")
            report("Round 1399 是 2026-11-13 的归档输入。请先猜一猜，哪个证据能说明一套排序更好？")
            reference = json.loads((KIT / "VERIFICATION.json").read_text(encoding="utf-8"))

            cue(45, "1 / 3　给 Round 1399 的全部股票打分", manual_prompt=True)
            report("Baseline 用 100 个特征。Q79 用 1,039 个数值特征，组合 7 个树模型与 4 个神经网络。")
            live = folder / "round1399"
            run_step(["predict", "--device", "cpu", "--out", live], report)
            check_round(live, reference["round1399_cpu"], report)
            cue(120, "请看 000120 KR 这一行。哪套模型给它的排名更高？百分位表示它在当天股票中的相对位置。")

            cue(225, "2 / 3　用已有标签检验一个历史日期的预测", manual_prompt=True)
            report("回到 2023-01-06，加载该季度的权重。用同日股票的目标标签评估两套排名。")
            history = folder / "history"
            date = reference["cpu_historical_date_check"]["date"]
            run_step(["history", "--date", date, "--device", "cpu", "--out", history], report)
            check_history(history, reference["cpu_historical_date_check"], report)
            cue(315, "对照现场 CORR 和归档 CORR。正值表示当天的预测排序与目标整体同向。")

            cue(390, "3 / 3　按日期等权汇总两份历史成绩表", manual_prompt=True)
            lines = run_step(["scores"], report)
            summary = [" ".join(line.split()) for line in lines]
            require("tuning dates=183 Baseline=0.0121327028 Q79=0.0414132270 delta=+0.0292805242 Q79 higher=179" in summary
                    and "holdout dates=187 Baseline=0.0094964441 Q79=0.0353758964 delta=+0.0258794523 Q79 higher=174" in summary,
                    "两份历史成绩表的汇总与发布记录不符。")
            report("通过　187 个后期日期中 Q79 有 174 天的 CORR 高于 Baseline。")
            cue(480, "换个日期　后期平均分较高，每周都能领先吗？")
            show_counterexample(report)
            cue(540, "问答　要判断 Round 1399 当天哪套排序更好，还需要什么数据？")
            cue(580, "需要这一批股票随后成熟的目标标签，再计算当天的 CORR。")
            cue(600, "三项测试全部通过。预测、单日复算和归档汇总均已保存。")
            report(f"本次总用时 {perf_counter() - started:.1f} 秒（含讲解时段）。")
        except (OSError, ValueError, KeyError, RuntimeError, EOFError, KeyboardInterrupt) as exc:
            report(f"测试未完成　{exc or '运行已中断'}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
