"""Stage 3 of 5 - Exploration / visualization.

Look at the data before modelling: what is being predicted, and how much does each
feature say about it?

  1. Load the train and tuning partitions written by stage 2 (the holdout stays closed).
  2. Count every combination of date, feature level and target bucket.
  3. Describe the rows: target buckets, features that are empty at first, countries.
  4. Correlate each feature with the target inside every weekly date, then compare
     the train period with the tuning period.

Output: outputs/figures/3_exploration_visualization.png and outputs/results/exploration.json
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "support"))  # noqa: E401,E702

from demokit import PROCESSED, RESULTS, T, ensure_stage_outputs, read_json, run, write_json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from demokit import theme

LEVELS = np.arange(5.0)            # a feature takes the levels 0..4; the target takes 0, .25, .5, .75, 1
KEPT = "#b3b3b3"                   # features whose sign stays the same (context)
NEUTRAL = "#8a8a8a"                # descriptive charts that belong to no partition
TINT = "#f8eeee"                   # background of the two 'sign changed' quadrants


def contingency(table, features, target):
    """counts[feature, date, feature level, target bucket], and the dates in order."""
    codes, dates = pd.factorize(table["date"].to_numpy(), sort=True)
    bucket = np.rint(table[target].to_numpy() * 4).astype(np.int64)
    cell = codes.astype(np.int64) * 25 + bucket
    counts = np.empty((len(features), len(dates), 5, 5), dtype=np.int64)
    for i, name in enumerate(features):
        combined = cell + 5 * table[name].to_numpy()
        counts[i] = np.bincount(combined, minlength=len(dates) * 25).reshape(len(dates), 5, 5)
    return counts, pd.DatetimeIndex(dates)


def weekly_correlation(counts):
    """Pearson correlation between feature level and target bucket inside each date: [feature, date].

    A feature that has the same value for every stock on a date has no correlation there (NaN).
    """
    n = counts.sum(axis=(2, 3)).astype(float)
    by_level, by_bucket = counts.sum(axis=3), counts.sum(axis=2)
    sx, sxx = by_level @ LEVELS, by_level @ LEVELS ** 2
    sy, syy = by_bucket @ LEVELS, by_bucket @ LEVELS ** 2
    sxy = np.einsum("fdxy,x,y->fd", counts, LEVELS, LEVELS)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (sxy - sx * sy / n) / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))


def main(stage):
    ensure_stage_outputs(2, [PROCESSED / "train.feather", PROCESSED / "tuning.feather",
                             PROCESSED / "split_manifest.json"], stage)
    manifest = read_json(PROCESSED / "split_manifest.json")
    features, target = manifest["features"], manifest["target"]
    periods = ("train", "tuning")

    with stage.step(T("Load the train and tuning partitions from stage 2 (the holdout stays closed)",
                      "读取阶段 2 生成的训练集和调参集（留出集保持封存）")) as step:
        tables = {name: feather.read_table(PROCESSED / f"{name}.feather",
                                           columns=["date", "feature_country", target, *features]) for name in periods}
        rows = sum(table.num_rows for table in tables.values())
        step.detail = T(f"{rows:,} rows  ×  {len(features)} features", f"{rows:,} 行  ×  {len(features)} 个特征")

    with stage.step(T("Count every combination of date, feature level and target bucket",
                      "统计每个“日期 × 特征取值 × 目标分桶”组合的行数")) as step:
        counts, dates = {}, {}
        for name in periods:
            counts[name], dates[name] = contingency(tables[name], features, target)
        n_dates = sum(len(d) for d in dates.values())
        step.detail = T(f"{len(features)} features  ×  {n_dates:,} weekly dates", f"{len(features)} 个特征  ×  {n_dates:,} 个周度日期")

    with stage.step(T("Describe the rows: target buckets, empty features, countries",
                      "描述数据：目标分桶、空特征、国家分布")) as step:
        buckets = sum(counts[name][0].sum(axis=(0, 1)) for name in periods)        # rows per target bucket
        per_level = counts["train"].sum(axis=3)                                    # [feature, date, level]
        stocks = per_level[0].sum(axis=1)                                          # stocks on each train date
        empty = per_level.max(axis=2) == stocks                                    # one value for every stock
        if not (per_level[..., 2][empty] == np.broadcast_to(stocks, empty.shape)[empty]).all():
            raise ValueError("A constant feature holds a value other than 2")
        late_starters = int(empty.any(axis=1).sum())
        informative = len(features) - empty.sum(axis=0)                            # features that vary, per date
        complete_from = dates["train"][int(np.argmax(informative == len(features)))]
        country = pc.value_counts(pa.chunked_array([chunk for name in periods
                                                    for chunk in tables[name]["feature_country"].chunks])).to_pylist()
        country = sorted(((item["values"], item["counts"] / rows) for item in country), key=lambda pair: -pair[1])
        step.detail = T(f"{len(buckets)} buckets  ·  {late_starters} features empty at first  ·  {len(country)} countries",
                        f"{len(buckets)} 个分桶  ·  {late_starters} 个特征起初为空  ·  {len(country)} 个国家")

    with stage.step(T("Correlate each feature with the target inside every date; compare train with tuning",
                      "在每个日期内计算各特征与目标的相关系数，并比较训练期与调参期")) as step:
        weekly = {name: weekly_correlation(counts[name]) for name in periods}
        early, late = np.nanmean(weekly["train"], axis=1), np.nanmean(weekly["tuning"], axis=1)
        flips = int((np.sign(early) != np.sign(late)).sum())
        best = int(np.argmax(np.abs(early)))
        by_year = pd.concat([pd.DataFrame(dict(year=dates[name].year, value=weekly[name][best], part=name))
                             .groupby(["part", "year"], as_index=False)["value"].mean() for name in periods],
                            ignore_index=True)
        step.detail = T(f"typical |correlation| {np.abs(early).mean():.4f}  ·  {flips} of {len(features)} change sign",
                        f"典型相关系数绝对值 {np.abs(early).mean():.4f}  ·  {len(features)} 个中有 {flips} 个变号")

    facts = dict(
        explored=list(periods), rows=rows, features=len(features),
        target_shares={f"{value:g}": float(share) for value, share in zip(LEVELS / 4, buckets / buckets.sum())},
        countries=dict(count=len(country), top=[[code, float(share)] for code, share in country[:5]]),
        empty_features=dict(count=late_starters, feature_dates=int(empty.sum()),
                            share_of_train_cells=float((empty * stocks).sum() / (stocks.sum() * len(features))),
                            informative_on_first_date=int(informative[0]), complete_from=str(complete_from.date())),
        typical_abs_correlation=dict(train=float(np.abs(early).mean()), tuning=float(np.abs(late).mean())),
        sign_changes=flips, agreement_between_periods=float(np.corrcoef(early, late)[0, 1]),
        strongest_feature=dict(name=features[best], train=float(early[best]), tuning=float(late[best])),
        spans={name: [str(dates[name][0].date()), str(dates[name][-1].date())] for name in periods})
    write_json(RESULTS / "exploration.json", facts)

    with stage.step(T("Draw the figure", "绘制图片")):
        figure = draw(stage, facts, buckets, dates["train"], informative, by_year, early, late)
    stage.finish(figure)


def draw(stage, facts, buckets, train_dates, informative, by_year, early, late):
    n, flips = facts["features"], facts["sign_changes"]
    strongest = facts["strongest_feature"]
    years = {name: f"{first[:4]}–{last[:4]}" for name, (first, last) in facts["spans"].items()}
    fig, page = theme.canvas(
        stage,
        T(f"One feature alone is a weak signal, and {flips} of {n} change sign between train and tuning",
          f"单个特征的信号很弱，而且 {n} 个特征中有 {flips} 个在训练期与调参期之间变号"),
        T("Explored on the train and tuning partitions only; the holdout stays closed until stage 4. "
          "Correlations are computed inside each weekly date, then averaged.",
          "只在训练集和调参集上探索，留出集到阶段 4 才打开。相关系数先在每个周度日期内计算，再取平均。"))

    # -- column 1, top: what is being predicted ------------------------------------------------------
    x1, w1 = theme.LEFT, 3.95
    theme.heading(page, x1, 6.6, T("The target is a rank in five buckets", "目标是分成五档的排名"),
                  T("Share of rows per target value (0 = lowest return, 1 = highest)",
                    "各目标取值的行数占比（0 = 收益最低，1 = 收益最高）"), width=w1)
    shares = buckets / buckets.sum()
    ax = theme.panel(fig, x1 + 0.1, 4.42, w1 - 0.3, 1.3, grid=None)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(0, shares.max() * 1.25)
    theme.bars(ax, range(5), shares, thickness=0.44, color=NEUTRAL)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"], fontsize=11.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    for i, share in enumerate(shares):
        ax.annotate(f"{share:.0%}", (i, share), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=11.8)

    # -- column 1, bottom: features that carry no information at first ---------------------------------
    empty = facts["empty_features"]
    if empty["count"]:
        theme.heading(page, x1, 3.42, T(f"{empty['count']} of {n} features start out empty",
                                        f"{n} 个特征中有 {empty['count']} 个起初是空的"),
                      T("Features with real values, by date (empty = 2 for every stock)",
                        "各日期有真实取值的特征数（空 = 所有股票都等于 2）"), width=w1)
    else:
        theme.heading(page, x1, 3.42, T(f"All {n} features vary on every date", f"{n} 个特征在每个日期都有差异"),
                      T("Features with real values, by date", "各日期有真实取值的特征数"), width=w1)
    ax = theme.panel(fig, x1 + 0.55, 1.42, w1 - 0.8, 1.22)
    shown_until = pd.Timestamp(empty["complete_from"]) + pd.DateOffset(years=2)
    shown = train_dates <= shown_until
    ax.fill_between(train_dates[shown], informative[shown], step="post", color=NEUTRAL, alpha=0.16, linewidth=0)
    ax.step(train_dates[shown], informative[shown], where="post", color=NEUTRAL, linewidth=1.9)
    ax.set_ylim(0, n * 1.3)
    ax.set_yticks([0, n // 2, n])
    first_year, last_year = train_dates[0].year, shown_until.year
    ax.set_xlim(pd.Timestamp(f"{first_year}-01-01") - pd.Timedelta(days=45), shown_until)
    ax.set_xticks([pd.Timestamp(f"{year}-01-01") for year in range(first_year, last_year + 1)])
    ax.set_xticklabels([str(year) for year in range(first_year, last_year + 1)], fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    if empty["count"]:
        ax.annotate(T(f"{empty['informative_on_first_date']} at the start", f"起初 {empty['informative_on_first_date']} 个"),
                    (train_dates[0], informative[0]), xytext=(4, 7), textcoords="offset points", ha="left", va="bottom",
                    fontsize=11.2)
        ax.annotate(T(f"all {n} from {empty['complete_from'][:7]}", f"{empty['complete_from'][:7]} 起全部 {n} 个"),
                    (shown_until, n), xytext=(-2, 7), textcoords="offset points", ha="right", va="bottom", fontsize=11.2)
    top = facts["countries"]["top"]
    theme.fit(fig, page.text(x1, 0.9, T(f"{facts['countries']['count']} countries:  ", f"{facts['countries']['count']} 个国家：")
                             + "  ·  ".join(f"{code} {share:.0%}" for code, share in top[:4]),
                             fontsize=11.6, color=theme.INK2, va="center", ha="left"), w1)

    # -- column 2: the strongest single feature, year by year ------------------------------------------
    x2, w2 = 5.15, 4.85
    faded = abs(strongest["tuning"]) < 0.5 * abs(strongest["train"])
    theme.heading(page, x2, 6.6,
                  T("Even the strongest feature is weak, and it did not last", "即使最强的特征也很弱，而且没能持续") if faded else
                  T("Even the strongest feature is weak", "即使最强的特征也很弱"),
                  T(f"{strongest['name']}: correlation with the target, yearly average",
                    f"{strongest['name']}：与目标的相关系数，按年平均"), width=w2)
    colors = dict(train=theme.RAMP[0], tuning=theme.RAMP[1])
    theme.swatch_legend(page, x2, 5.86, [
        (colors["train"], T(f"train years, average {theme.signed(strongest['train'])}", f"训练期，平均 {theme.signed(strongest['train'])}")),
        (colors["tuning"], T(f"tuning years, average {theme.signed(strongest['tuning'])}", f"调参期，平均 {theme.signed(strongest['tuning'])}")),
    ], size=11.4, gap=0.3)
    ax = theme.panel(fig, x2 + 0.72, 1.95, w2 - 0.8, 3.55)
    low, high = min(by_year["value"].min(), 0), max(by_year["value"].max(), 0)
    ax.set_xlim(by_year["year"].min() - 0.8, by_year["year"].max() + 0.8)
    ax.set_ylim(low - 0.13 * (high - low), high + 0.08 * (high - low))
    theme.bars(ax, by_year["year"], by_year["value"], thickness=0.125, radius=0.04,
               color=[colors[part] for part in by_year["part"]])
    ax.axhline(0, color=theme.AXIS, linewidth=0.9, zorder=2)
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks(np.arange(np.ceil(low / 0.01), np.floor(high / 0.01) + 1) * 0.01)
    ax.yaxis.set_major_formatter(lambda value, _: theme.signed(value, 2))
    ticks = [year for year in by_year["year"] if year % 4 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(year) for year in ticks])
    ax.tick_params(axis="x", length=0)
    turn = by_year[by_year["part"] == "tuning"].iloc[0]                       # the first year after training
    ax.annotate(f"{int(turn['year'])}: {theme.signed(turn['value'])}", (turn["year"], turn["value"]),
                xytext=(0, -7 if turn["value"] < 0 else 7), textcoords="offset points", ha="center",
                va="top" if turn["value"] < 0 else "bottom", fontsize=11.6, fontweight="semibold")
    page.text(x2 + 0.72 + (w2 - 0.8) / 2, 1.42, T("a perfect predictor would score 1.0", "完美的预测对应 1.0"),
              fontsize=11.4, color=theme.INK2, ha="center", va="center")

    # -- column 3: all features, train against tuning -------------------------------------------------
    x3, w3 = 10.75, 4.7
    theme.heading(page, x3, 6.6, T(f"{flips} of {n} features point the other way in tuning",
                                   f"{n} 个特征中有 {flips} 个在调参期方向相反"),
                  T("One dot per feature: its average weekly correlation with the target",
                    "每个点是一个特征：它与目标的周度相关系数均值"), width=w3)
    changed = np.sign(early) != np.sign(late)
    theme.swatch_legend(page, x3, 5.86, [(theme.CARDINAL, T(f"changed sign ({flips})", f"变号（{flips}）")),
                                         (KEPT, T(f"kept its sign ({n - flips})", f"未变号（{n - flips}）"))],
                        size=11.4, gap=0.3)
    side = 3.55
    ax = theme.panel(fig, x3 + 0.95, 1.95, side, side, grid="both")
    lim = 1.2 * max(np.abs(early).max(), np.abs(late).max())
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    for x0, y0 in ((-lim, 0), (0, -lim)):
        ax.add_patch(theme.Rectangle((x0, y0), lim, lim, facecolor=TINT, edgecolor="none", zorder=0))
    ax.axhline(0, color=theme.AXIS, linewidth=0.9, zorder=1)
    ax.axvline(0, color=theme.AXIS, linewidth=0.9, zorder=1)
    ax.scatter(early[~changed], late[~changed], s=46, color=KEPT, edgecolor="white", linewidth=0.9, zorder=3)
    ax.scatter(early[changed], late[changed], s=46, color=theme.CARDINAL, edgecolor="white", linewidth=0.9, zorder=4)
    step = 0.01 if lim > 0.012 else 0.005
    ticks = np.arange(-np.floor(lim / step), np.floor(lim / step) + 1) * step
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(ticks)
        axis.set_major_formatter(lambda value, _: theme.signed(value, 2 if step == 0.01 else 3))
    for spine in ("left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel(T(f"correlation in train, {years['train']}", f"训练期（{years['train']}）的相关系数"), labelpad=7)
    ax.set_ylabel(T(f"correlation in tuning, {years['tuning']}", f"调参期（{years['tuning']}）的相关系数"), labelpad=6)
    corners = [(-1, 1, T("turned positive", "由负转正"), int(((early < 0) & (late > 0)).sum()), True),
               (1, -1, T("turned negative", "由正转负"), int(((early > 0) & (late < 0)).sum()), True),
               (1, 1, T("stayed positive", "保持为正"), int(((early > 0) & (late > 0)).sum()), False),
               (-1, -1, T("stayed negative", "保持为负"), int(((early < 0) & (late < 0)).sum()), False)]
    for sx, sy, label, count, emphasised in corners:
        ax.text(sx * lim * 0.95, sy * lim * 0.93, f"{label}  {count}", ha="right" if sx > 0 else "left", va="center",
                fontsize=11.2, color=theme.INK if emphasised else theme.INK2,
                fontweight="semibold" if emphasised else "normal", zorder=5)

    # -- what follows from it ---------------------------------------------------------------------------
    theme.box(page, x2, 0.7, theme.RIGHT - x2, 0.5)
    theme.lead_line(page, x2 + 0.2, 0.95, T("What this means for modelling:", "对建模的启示："),
                    T("no single feature can be trusted on its own. Combine all of them in a model, and judge it on many dates.",
                      "任何单个特征都不可单独依赖。要把全部特征组合进模型，并在许多日期上评判它。"),
                    size=12.4, width=theme.RIGHT - x2 - 0.4)

    note = ""
    if empty["count"]:
        note = T(f"Loop back to processing: {empty['count']} features are empty on early dates, and a null check cannot see that",
                 f"回到数据处理：有 {empty['count']} 个特征在早期日期是空的，而空值检查发现不了")
    theme.footer(page, stage, source=T("Train + tuning partitions from stage 2", "阶段 2 的训练集 + 调参集"), loop_note=note)
    return fig


if __name__ == "__main__":
    run(3, main)
