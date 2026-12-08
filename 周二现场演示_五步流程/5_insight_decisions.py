"""Stage 5 of 5 - Insight / decisions.

Answer the project's question and decide what happens next.

  Question: does the change of model improve out-of-sample CORR consistently
  across historical periods, and is it visible in live scoring yet?

  1. Read the date-by-date scores written by stage 4.
  2. Compare the two models on the same dates: the gain Q79 - Baseline on every week,
     how often Q79 is ahead, and whether that holds in every year.
  3. Find the stretches of weeks in which Q79 fell behind.
  4. State the decision, what cannot be claimed yet, and what the next loop is.

Output: outputs/figures/5_insight_decisions.png and outputs/results/insights.json
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "support"))  # noqa: E401,E702

from demokit import RESULTS, T, ensure_stage_outputs, read_json, run, write_json

import numpy as np
import pandas as pd

from demokit import theme

SPLITS = ("tuning", "holdout")
TARGET_HORIZON = 60                 # business days until the outcome of a live round is known


def behind_stretches(part, days_apart=21, at_least=3):
    """Groups of nearby weeks in which Q79 scored below the baseline."""
    stretches, current = [], []
    for date in part.loc[part["gain"] < 0, "date"]:
        if current and (date - current[-1]).days > days_apart:
            stretches.append(current)
            current = []
        current.append(date)
    if current:
        stretches.append(current)
    return [stretch for stretch in stretches if len(stretch) >= at_least]


def main(stage):
    ensure_stage_outputs(4, [RESULTS / "scores_by_date.csv", RESULTS / "modelling.json"], stage)

    with stage.step(T("Read the date-by-date scores of both models from stage 4",
                      "读取阶段 4 中两个模型的逐日成绩")) as step:
        scores = pd.read_csv(RESULTS / "scores_by_date.csv", parse_dates=["date"])
        modelling = read_json(RESULTS / "modelling.json")
        exploration = read_json(RESULTS / "exploration.json") or {}
        step.detail = T(f"{len(scores)} weekly dates  ·  {scores['rows'].sum():,} stock rows",
                        f"{len(scores)} 个周度日期  ·  {scores['rows'].sum():,} 行股票数据")

    with stage.step(T("Compare the models on the same dates: gain of Q79 over the baseline",
                      "在相同日期上比较两个模型：Q79 相对基线的提升")) as step:
        scores["gain"] = scores["q79"] - scores["baseline"]
        scores["year"] = scores["date"].dt.year
        periods = {}
        for split in SPLITS:
            part = scores[scores["split"] == split]
            periods[split] = dict(weeks=len(part), ahead=int((part["gain"] > 0).sum()), gain_mean=float(part["gain"].mean()),
                                  gain_std=float(part["gain"].std()), baseline=float(part["baseline"].mean()),
                                  q79=float(part["q79"].mean()), first=str(part["date"].iloc[0].date()),
                                  last=str(part["date"].iloc[-1].date()))
        hold = periods["holdout"]
        step.detail = T(f"holdout: ahead on {hold['ahead']} of {hold['weeks']} weeks  ·  mean gain {theme.signed(hold['gain_mean'])}",
                        f"留出集：{hold['weeks']} 周中有 {hold['ahead']} 周领先  ·  平均提升 {theme.signed(hold['gain_mean'])}")

    with stage.step(T("Check every year, and find the stretches where Q79 fell behind",
                      "逐年检查，并找出 Q79 落后的时间段")) as step:
        by_year = scores.groupby("year").agg(weeks=("gain", "size"), ahead=("gain", lambda g: int((g > 0).sum())),
                                             baseline=("baseline", "mean"), q79=("q79", "mean"),
                                             middle=("date", lambda d: d.iloc[0] + (d.iloc[-1] - d.iloc[0]) / 2)).reset_index()
        every_year = bool((by_year["q79"] > by_year["baseline"]).all())
        stretches = sorted(behind_stretches(scores[scores["split"] == "holdout"]), key=len, reverse=True)[:2]
        step.detail = T(f"Q79's mean is higher in {int((by_year['q79'] > by_year['baseline']).sum())} of {len(by_year)} years  ·  "
                        f"{len(stretches)} stretches behind",
                        f"{len(by_year)} 年中有 {int((by_year['q79'] > by_year['baseline']).sum())} 年 Q79 均值更高  ·  "
                        f"{len(stretches)} 段落后期")

    live = modelling.get("live_round", {})
    resolves = (pd.Timestamp(live["date"]) + pd.offsets.BDay(TARGET_HORIZON)) if live.get("date") else None
    insights = dict(
        question="Does the change of model improve out-of-sample CORR consistently, and is it visible in live scoring yet?",
        periods=periods, higher_in_every_year=every_year,
        by_year=[dict(year=int(row.year), weeks=int(row.weeks), ahead=int(row.ahead), baseline=float(row.baseline),
                      q79=float(row.q79)) for row in by_year.itertuples()],
        stretches_behind=[dict(weeks=len(s), first=str(s[0].date()), last=str(s[-1].date())) for s in stretches],
        live_round=dict(round=live.get("round"), date=live.get("date"), rows=live.get("rows"),
                        outcome_known_about=str(resolves.date()) if resolves is not None else None,
                        top_decile=live.get("top_decile"), top_decile_shared=live.get("top_decile_shared"),
                        rank_agreement=live.get("rank_agreement")),
        live_gain_demonstrated=False,
        caveat="Q79's design was chosen on this same history; later dates are a prequential review, not an untouched holdout.")
    write_json(RESULTS / "insights.json", insights)

    with stage.step(T("Draw the figure", "绘制图片")):
        figure = draw(stage, scores, periods, by_year, every_year, stretches, live, resolves, exploration)
    stage.finish(figure)


def draw(stage, scores, periods, by_year, every_year, stretches, live, resolves, exploration):
    hold, tune = periods["holdout"], periods["tuning"]
    period = dict(tuning=T("Tuning", "调参集"), holdout=T("Holdout", "留出集"))
    fig, page = theme.canvas(
        stage,
        T(f"The gain holds up: Q79 is ahead of the baseline on {hold['ahead']} of {hold['weeks']} holdout weeks"
          + (", and in every year" if every_year else ""),
          f"提升是稳定的：留出集 {hold['weeks']} 周中有 {hold['ahead']} 周 Q79 领先于基线" + ("，并且每一年都领先" if every_year else "")),
        T("Our question: does the change of model improve out-of-sample CORR consistently? "
          "Both models are compared on the same dates and the same stocks.",
          "我们的问题：更换模型能否稳定地提高样本外 CORR？两个模型在相同的日期、相同的股票上比较。"))

    # -- left: the three numbers that answer the question -----------------------------------------------
    x, width = theme.LEFT, 3.85

    def tile(y, label, value, sub):
        page.plot([x, x + width], [y, y], color=theme.AXIS, linewidth=0.9, solid_capstyle="butt")
        theme.fit(fig, page.text(x, y - 0.28, label, fontsize=12.2, color=theme.INK2, va="center", ha="left"), width)
        theme.fit(fig, page.text(x, y - 0.83, value, fontsize=31, fontweight="semibold", va="center", ha="left"), width)
        theme.fit(fig, page.text(x, y - 1.3, sub, fontsize=11.6, color=theme.INK2, va="center", ha="left"), width)

    tile(6.72, T("Holdout mean CORR, Baseline → Q79", "留出集平均 CORR：基线 → Q79"),
         f"{hold['baseline']:.4f} → {hold['q79']:.4f}",
         T(f"{hold['q79'] / hold['baseline']:.1f} times the baseline, on the same {hold['weeks']} weeks",
           f"是基线的 {hold['q79'] / hold['baseline']:.1f} 倍（相同的 {hold['weeks']} 周）"))
    tile(5.2, T("Holdout weeks in which Q79 is ahead", "留出集中 Q79 领先的周数"),
         T(f"{hold['ahead']} of {hold['weeks']}", f"{hold['ahead']} / {hold['weeks']}"),
         T(f"{hold['ahead'] / hold['weeks']:.0%} of the weeks  (tuning: {tune['ahead']} of {tune['weeks']})",
           f"占 {hold['ahead'] / hold['weeks']:.0%}（调参集：{tune['ahead']} / {tune['weeks']}）"))
    tile(3.68, T("Average gain per week, Q79 − Baseline", "平均每周提升：Q79 − 基线"),
         theme.signed(hold["gain_mean"]),
         T(f"std {hold['gain_std']:.4f} across the {hold['weeks']} holdout weeks",
           f"{hold['weeks']} 个留出周的标准差为 {hold['gain_std']:.4f}"))

    # -- right: the gain on every date --------------------------------------------------------------------
    left, x0 = 5.05, 6.55
    plot_w = theme.RIGHT - x0
    theme.heading(page, left, 6.6, T("Q79 minus Baseline, week by week", "逐周的 Q79 减基线"),
                  T("A bar above zero is a week in which Q79 scored higher.", "零线以上的柱表示该周 Q79 得分更高。"))
    ahead_color, behind_color = theme.ORANGE, theme.BLUE
    theme.swatch_legend(page, left + 6.3, 6.27, [(ahead_color, T("Q79 ahead", "Q79 领先")),
                                                  (behind_color, T("Baseline ahead", "基线领先"))], size=11.6, gap=0.35)
    low, high = scores["gain"].min(), scores["gain"].max()
    y_low, y_high = min(low, 0) - 0.3 * (high - low), high + 0.24 * (high - low)
    start, end = scores["date"].min() - pd.Timedelta(days=60), scores["date"].max() + pd.Timedelta(days=60)
    bottom, height = 3.72, 2.18
    ax = theme.panel(fig, x0, bottom, plot_w, height)
    ax.set_xlim(start, end)
    ax.set_ylim(y_low, y_high)
    for split in SPLITS:
        part = scores[scores["split"] == split]
        first, last = part["date"].iloc[0] - pd.Timedelta(days=4), part["date"].iloc[-1] + pd.Timedelta(days=4)
        ax.axvspan(first, last, color=theme.SOFT, linewidth=0, zorder=0)
        ax.bar(part["date"], part["gain"], width=5.0, linewidth=0, zorder=3,
               color=np.where(part["gain"] > 0, ahead_color, behind_color))
        mean = periods[split]["gain_mean"]
        ax.plot([first, last], [mean, mean], color=theme.INK, linewidth=1.5, zorder=5, solid_capstyle="butt")
        ax.text(first + (last - first) / 2, y_high - 0.09 * (y_high - y_low),
                T(f"{period[split]}:  ahead on {periods[split]['ahead']} of {periods[split]['weeks']} weeks  ·  mean {theme.signed(mean)}",
                  f"{period[split]}：{periods[split]['weeks']} 周中 {periods[split]['ahead']} 周领先  ·  均值 {theme.signed(mean)}"),
                ha="center", va="center", fontsize=11.2, fontweight="semibold", zorder=6)
    holdout_dates = scores.loc[scores["split"] == "holdout", "date"]
    for stretch in stretches:                               # the weeks in which the improved model was the worse one
        inside = scores[(scores["date"] >= stretch[0]) & (scores["date"] <= stretch[-1])]
        label = ax.annotate(T(f"behind in {len(stretch)} of {len(inside)} weeks\n{stretch[0]:%b}–{stretch[-1]:%b %Y}",
                              f"{len(inside)} 周中有 {len(stretch)} 周落后\n{stretch[0]:%Y-%m} 至 {stretch[-1]:%Y-%m}"),
                            (stretch[0] + (stretch[-1] - stretch[0]) / 2, inside["gain"].min()), xytext=(0, -6),
                            textcoords="offset points", ha="center", va="top", fontsize=10.8, linespacing=1.3, zorder=6)
        theme.keep_between(fig, ax, label, holdout_dates.iloc[0], holdout_dates.iloc[-1])   # stay inside the holdout band
    ax.axhline(0, color=theme.AXIS, linewidth=0.9, zorder=2)
    ax.set_yticks(np.arange(np.ceil(low / 0.02), np.floor(high / 0.02) + 1) * 0.02)
    ax.yaxis.set_major_formatter(lambda value, _: theme.signed(value, 2))
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])

    # -- the same comparison year by year, aligned under the chart ---------------------------------------------
    def x_of(date):
        return x0 + (date - start) / (end - start) * plot_w

    rows_y = dict(year=bottom - 0.24, baseline=bottom - 0.6, q79=bottom - 0.92, ahead=bottom - 1.24)
    page.text(left, rows_y["year"], T("By year", "按年"), fontsize=11.6, fontweight="semibold", va="center", ha="left")
    for key, color, label in (("baseline", theme.BLUE, T("Baseline mean", "基线均值")), ("q79", theme.ORANGE, T("Q79 mean", "Q79 均值"))):
        theme.box(page, left, rows_y[key] - 0.07, 0.17, 0.14, fill=color, radius=0.035)
        page.text(left + 0.27, rows_y[key], label, fontsize=11.4, va="center", ha="left")
    page.text(left, rows_y["ahead"], T("Weeks Q79 ahead", "Q79 领先周数"), fontsize=11.4, va="center", ha="left")
    for row in by_year.itertuples():
        cx = x_of(row.middle)
        page.text(cx, rows_y["year"], str(row.year), fontsize=11.6, color=theme.INK2, va="center", ha="center")
        page.text(cx, rows_y["baseline"], f"{row.baseline:.4f}", fontsize=11.4, va="center", ha="center")
        page.text(cx, rows_y["q79"], f"{row.q79:.4f}", fontsize=11.4, va="center", ha="center", fontweight="semibold")
        page.text(cx, rows_y["ahead"], f"{row.ahead}/{row.weeks}", fontsize=11.4, va="center", ha="center")
    page.plot([left, theme.RIGHT], [rows_y["year"] - 0.19] * 2, color=theme.GRID, linewidth=0.9, solid_capstyle="butt")

    # -- bottom: what we decide, what we cannot claim, what comes next ---------------------------------------
    gap = 0.22
    box_w = (theme.RIGHT - theme.LEFT - 2 * gap) / 3
    today = live.get("source") == "downloaded now"          # otherwise a saved round was ranked: name it
    shared = (T(f"{'Today' if today else 'On round ' + str(live.get('round'))} they share only "
                f"{live['top_decile_shared']} of their top {live['top_decile']} picks.",
                f"{'今天' if today else '在轮次 ' + str(live.get('round')) + ' 上'}两者的前 {live['top_decile']} 名选股中"
                f"只有 {live['top_decile_shared']} 只相同。")
              if live.get("top_decile_shared") is not None else
              T("Both are scored on the same rounds.", "两者在相同的轮次上评分。"))
    when = (T(f"around {resolves:%b %Y}", f"约 {resolves.year} 年 {resolves.month} 月") if resolves is not None else
            T("in about three months", "约三个月后"))
    empty = (exploration.get("empty_features") or {}).get("count")
    boxes = [
        (T("Decision", "决策"), [
            T("Submit Q79 in the live rounds; keep the Baseline as the control.", "在实盘轮次提交 Q79；保留基线作为对照。"),
            shared]),
        (T("What we do not claim", "我们不作的结论"), [
            T("Q79 was designed on this same history, so the gain is optimistic.", "Q79 是在同一段历史上设计的，因此提升幅度偏乐观。"),
            T(f"No resolved live round yet: outcomes arrive {TARGET_HORIZON} business days later.",
              f"尚无已揭晓的实盘轮次：结果要在 {TARGET_HORIZON} 个交易日后才出来。")]),
        (T("Next loop", "下一轮循环"), [
            T(f"Round {live.get('round', '')} resolves {when}: collect it, score both (stage 1).",
              f"轮次 {live.get('round', '')} {when}揭晓：采集并评分（阶段 1）。"),
            T(f"{empty} features start out empty: test trimming the first years (stage 2).",
              f"{empty} 个特征起初为空：测试去掉最初几年的数据（阶段 2）。") if empty else
            T("Each new round adds data for every earlier stage.", "每个新轮次都会为前面的各阶段增加数据。")]),
    ]
    sentences = []
    for i, (title, lines) in enumerate(boxes):
        bx = theme.LEFT + i * (box_w + gap)
        theme.box(page, bx, 0.7, box_w, 1.22, fill=theme.PALE if i == 0 else theme.SOFT)
        page.text(bx + 0.22, 1.63, title, fontsize=13, fontweight="semibold", va="center", ha="left",
                  color=theme.CARDINAL if i == 0 else theme.INK)
        for j, line in enumerate(lines):
            sentences.append(page.text(bx + 0.22, 1.27 - j * 0.31, line, fontsize=11.6, va="center", ha="left"))
    theme.fit_together(fig, sentences, box_w - 0.44)        # one size for all six sentences

    theme.footer(page, stage, source=T("Scores from stage 4", "成绩来自阶段 4"),
                 loop_note=T("The cycle continues: every resolved live round sends us back to stage 1",
                             "循环继续：每个揭晓的实盘轮次都会把我们带回阶段 1"))
    return fig


if __name__ == "__main__":
    run(5, main)
