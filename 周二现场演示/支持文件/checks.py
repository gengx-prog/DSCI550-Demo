"""Validate the results of the three bundled demonstrations."""
import csv
import json
import math
from pathlib import Path

KIT = Path(__file__).resolve().parent / "模型"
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
    samples = []
    for ticker in sorted(q79)[:3]:
        report(f"{ticker:<14} {base[ticker]:>10.2%} {q79[ticker]:>10.2%}")
        samples.append(dict(ticker=ticker, baseline=base[ticker], q79=q79[ticker]))
    return dict(live_date=meta["date"], live_rows=count, samples=samples)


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
    return dict(history_date=row["date"], history_rows=int(row["rows"]),
                history_baseline=float(row["Baseline"]), history_q79=float(row["Q79"]))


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
    return dict(counter_date=date, counter_baseline=scores["Baseline"], counter_q79=scores["Q79"])


