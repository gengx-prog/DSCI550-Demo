"""Stage 2 of 5 - Data processing.

Turn the raw download into data a model may safely learn from.

  1. Read the columns the baseline needs from both raw files (all rows).
  2. Quality checks on every row: unique stock-date keys, complete features with
     legal values, labels inside their range.
  3. Remove rows whose 60-business-day outcome is not known yet.
  4. Split by time: train -> tuning -> holdout, skipping 65 weekdays before each
     later period so that no training label overlaps a test date.
  5. Save the three partitions for the next stages.

Output: outputs/figures/2_data_processing.png, outputs/processed/{train,tuning,holdout}.feather
        and outputs/processed/split_manifest.json
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "support"))  # noqa: E401,E702

from demokit import DATA, MODELS, PROCESSED, T, read_json, run, write_json

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.parquet as pq

from demokit import theme

TARGET = "target_jupiter_60"       # rank of the return over the next 60 business days
TARGET_HORIZON = 60                # business days the label looks ahead
EMBARGO = 65                       # weekdays skipped between partitions (the official example uses 60)
HOLDOUT_FROM = "2023-01-01"        # dates from here on are never used to choose a model


def read_raw(name, features):
    """All rows of one raw file, only the columns this project's baseline needs."""
    columns = ["numerai_ticker", "date", "data_type", "feature_country", TARGET, *features]
    return pq.read_table(DATA / name, columns=columns)


def date_codes(table):
    """Row -> position of its date in the sorted list of distinct dates (dates are stored as text)."""
    encoded = table["date"].dictionary_encode().unify_dictionaries().combine_chunks()
    distinct = pd.to_datetime(encoded.dictionary.to_pylist())
    order = np.argsort(distinct.values)
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order), dtype=np.int32)
    return rank[encoded.indices.to_numpy()], distinct.values[order]


def quality_checks(table, codes, features):
    """Count every kind of problem; a clean file returns zeros."""
    tickers = table["numerai_ticker"].dictionary_encode().unify_dictionaries().combine_chunks()
    keys = codes.astype(np.int64) * len(tickers.dictionary) + tickers.indices.to_numpy()
    out_of_range = missing = 0
    for name in features:
        column = table[name]
        missing += column.null_count
        low_high = pc.min_max(column).as_py()
        out_of_range += int(low_high["min"] < 0 or low_high["max"] > 4)
    labels = [value for value in pc.unique(table[TARGET]).to_pylist() if value is not None]
    return dict(rows=table.num_rows,
                missing_keys=table["numerai_ticker"].null_count + table["date"].null_count,
                duplicate_keys=int(len(keys) - len(pd.unique(keys))),
                missing_feature_values=int(missing),
                features_outside_0_4=int(out_of_range),
                labels_outside_0_1=int(sum(not 0 <= value <= 1 for value in labels)),
                label_values=sorted(labels))


def tidy(table, row_dates, keep=None):
    """Modelling table: keys, country, features, label; dates as real timestamps."""
    table = table.drop_columns(["data_type", "date"]).add_column(
        1, "date", pa.array(row_dates.astype("datetime64[ms]")))
    return table if keep is None else table.filter(pa.array(keep))


def main(stage):
    dictionary = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    features = [name for name in dictionary["feature_sets"]["small"] if name != "feature_country"]

    # 1 -- read ---------------------------------------------------------------------
    with stage.step(T("Read train.parquet: every row, the columns the baseline needs",
                      "读取 train.parquet：全部行，基线模型需要的列")) as step:
        train = read_raw("train.parquet", features)
        step.detail = T(f"{train.num_rows:,} rows  ×  {train.num_columns} of 1,068 columns",
                        f"{train.num_rows:,} 行  ×  {train.num_columns} 列（原始 1,068 列）")
    with stage.step(T("Read validation.parquet", "读取 validation.parquet")) as step:
        valid = read_raw("validation.parquet", features)
        step.detail = T(f"{valid.num_rows:,} rows", f"{valid.num_rows:,} 行")
    raw_rows = train.num_rows + valid.num_rows

    # 2 -- check every row ------------------------------------------------------------
    with stage.step(T(f"Quality checks on all {raw_rows:,} rows", f"对全部 {raw_rows:,} 行做质量检查")) as step:
        train_codes, train_dates = date_codes(train)
        valid_codes, valid_dates = date_codes(valid)
        checks = dict(train=quality_checks(train, train_codes, features),
                      validation=quality_checks(valid, valid_codes, features))
        problems = {key: checks["train"][key] + checks["validation"][key]
                    for key in ("missing_keys", "duplicate_keys", "missing_feature_values",
                                "features_outside_0_4", "labels_outside_0_1")}
        overlap = int(train_dates.max() >= valid_dates.min())      # the two files must not share dates
        if any(problems.values()) or overlap:
            raise ValueError(f"Quality check failed: {problems}, files overlap in time: {bool(overlap)}")
        step.detail = T("0 duplicate keys  ·  0 missing or illegal feature values  ·  labels in [0, 1]",
                        "重复主键 0  ·  特征缺失或越界 0  ·  标签均在 [0, 1]")

    # 3 -- which rows can be used, and for what? --------------------------------------
    with stage.step(T(f"Drop rows without an outcome, split by time with a {EMBARGO}-weekday gap",
                      f"剔除尚无结果的行，按时间切分并留出 {EMBARGO} 个工作日间隔")) as step:
        train_ok = np.asarray(pc.fill_null(pc.and_(pc.equal(train["data_type"], "train"),
                                                   pc.is_valid(train[TARGET])), False))
        has_label = np.asarray(pc.is_valid(valid[TARGET]))
        scored = np.asarray(pc.fill_null(pc.equal(valid["data_type"], "validation"), False)) & has_label
        row_dates = valid_dates[valid_codes]
        train_last = train_dates.max()                              # measured on all rows, before any sampling
        holdout_first = valid_dates[valid_dates >= np.datetime64(HOLDOUT_FROM)].min()
        tuning_after = (pd.Timestamp(train_last) + pd.offsets.BDay(EMBARGO)).to_datetime64()
        tuning_before = (pd.Timestamp(holdout_first) - pd.offsets.BDay(EMBARGO)).to_datetime64()
        in_tuning = scored & (row_dates > tuning_after) & (row_dates < tuning_before)
        in_holdout = scored & (row_dates >= holdout_first)
        in_gap = scored & ~in_tuning & ~in_holdout
        no_outcome = ~scored
        parts = dict(train=tidy(train, train_dates[train_codes], None if train_ok.all() else train_ok),
                     tuning=tidy(valid, row_dates, in_tuning), holdout=tidy(valid, row_dates, in_holdout))
        step.detail = T(f"train {parts['train'].num_rows:,}  ·  tuning {parts['tuning'].num_rows:,}  ·  "
                        f"holdout {parts['holdout'].num_rows:,}",
                        f"训练 {parts['train'].num_rows:,}  ·  调参 {parts['tuning'].num_rows:,}  ·  "
                        f"留出 {parts['holdout'].num_rows:,}")

    # per-date bookkeeping for the figure and the manifest
    n_valid_dates = len(valid_dates)
    per_date = pd.DataFrame(dict(
        date=valid_dates,
        tuning=np.bincount(valid_codes[in_tuning], minlength=n_valid_dates),
        holdout=np.bincount(valid_codes[in_holdout], minlength=n_valid_dates),
        gap=np.bincount(valid_codes[in_gap], minlength=n_valid_dates),
        no_outcome=np.bincount(valid_codes[no_outcome], minlength=n_valid_dates)))
    spans = {}
    spans["train"] = dict(rows=parts["train"].num_rows, dates=len(train_dates),
                          first=str(pd.Timestamp(train_dates.min()).date()), last=str(pd.Timestamp(train_last).date()))
    for name in ("tuning", "holdout", "gap", "no_outcome"):
        used = per_date.loc[per_date[name] > 0, "date"]
        spans[name] = dict(rows=int(per_date[name].sum()), dates=len(used),
                           first=str(used.min().date()), last=str(used.max().date()))
    gap_dates = per_date.loc[per_date["gap"] > 0, "date"]
    first_gap = gap_dates[gap_dates < pd.Timestamp(spans["tuning"]["first"])]
    second_gap = gap_dates[gap_dates > pd.Timestamp(spans["tuning"]["last"])]
    weekdays = dict(train_to_tuning=int(np.busday_count(spans["train"]["last"], spans["tuning"]["first"])),
                    tuning_to_holdout=int(np.busday_count(spans["tuning"]["last"], spans["holdout"]["first"])))
    if min(weekdays.values()) <= TARGET_HORIZON:
        raise ValueError("A partition starts before the previous labels are complete")

    # 4 -- save -------------------------------------------------------------------------
    with stage.step(T("Save the three partitions for the next stages", "保存三个分区，供后续阶段使用")) as step:
        megabytes = 0.0
        for name, table in parts.items():
            staged = PROCESSED / f"{name}.feather.part"
            feather.write_feather(table, staged, compression="zstd")
            staged.replace(PROCESSED / f"{name}.feather")
            megabytes += (PROCESSED / f"{name}.feather").stat().st_size / 1e6
        usable = sum(table.num_rows for table in parts.values())
        manifest = dict(
            created=datetime.now().isoformat(timespec="seconds"), target=TARGET, features=features,
            embargo_weekdays=EMBARGO, target_horizon_business_days=TARGET_HORIZON, raw_rows=raw_rows,
            usable_rows=usable, partitions=spans, weekdays_between=weekdays, checks=checks, problems=problems,
            tuning_strictly_after=str(pd.Timestamp(tuning_after).date()),
            tuning_strictly_before=str(pd.Timestamp(tuning_before).date()),
            gap_weeks=dict(first=len(first_gap), second=len(second_gap)))
        write_json(PROCESSED / "split_manifest.json", manifest)
        step.detail = T(f"{usable:,} rows  ·  {len(features)} features  ·  {megabytes:.0f} MB",
                        f"{usable:,} 行  ·  {len(features)} 个特征  ·  {megabytes:.0f} MB")

    with stage.step(T("Draw the figure", "绘制图片")):
        figure = draw(stage, manifest, per_date, pd.DatetimeIndex(train_dates), first_gap)
    stage.finish(figure)


def draw(stage, m, per_date, train_dates, first_gap):
    spans = m["partitions"]
    names = dict(train=T("Train", "训练集"), tuning=T("Tuning", "调参集"), holdout=T("Holdout", "留出集"))
    colors = dict(zip(("train", "tuning", "holdout"), theme.RAMP))
    fig, page = theme.canvas(
        stage,
        T(f"{m['usable_rows'] / 1e6:.2f} million clean rows, split by time: the model never trains on its test period",
          f"{m['usable_rows'] / 1e4:,.0f} 万行干净数据，按时间切分：模型不会用到测试期的信息"),
        T(f"All {m['raw_rows']:,} rows checked. Rows without a known outcome are removed, and {m['embargo_weekdays']} weekdays "
          f"are skipped before each later period.",
          f"全部 {m['raw_rows']:,} 行均已检查。剔除结果尚未揭晓的行，并在每个后续时期之前跳过 {m['embargo_weekdays']} 个工作日。"))

    # -- A: the three partitions on one time line --------------------------------------------
    theme.heading(page, theme.LEFT, 6.6, T("Three partitions in time order", "按时间先后排列的三个分区"),
                  T("Learn on the past (train), choose settings on later years (tuning), judge on the latest years (holdout).",
                    "用过去学习（训练集），在之后的年份选择参数（调参集），最后在最近的年份上评判（留出集）。"))
    start, end = pd.Timestamp("2003-01-01"), pd.Timestamp("2027-01-01")

    def x_of(date):
        return theme.LEFT + (pd.Timestamp(date) - start) / (end - start) * (theme.RIGHT - theme.LEFT)

    band_y, band_h = 4.66, 0.44
    week = pd.Timedelta(days=7)
    sliver = 0.012                    # a little background between neighbouring segments
    for name in ("train", "tuning", "holdout"):
        x0, x1 = x_of(spans[name]["first"]), x_of(pd.Timestamp(spans[name]["last"]) + week)
        theme.box(page, x0 + sliver, band_y, x1 - x0 - 2 * sliver, band_h, fill=colors[name], radius=0.05)
        centre = (x0 + x1) / 2
        page.text(centre, band_y + band_h + 0.86, names[name], fontsize=13.6, fontweight="semibold", ha="center", va="center")
        page.text(centre, band_y + band_h + 0.54, f"{spans[name]['first']}  →  {spans[name]['last']}", fontsize=11.3,
                  color=theme.INK2, ha="center", va="center")
        page.text(centre, band_y + band_h + 0.24, T(f"{spans[name]['dates']} weeks  ·  {spans[name]['rows']:,} rows",
                                                    f"{spans[name]['dates']} 周  ·  {spans[name]['rows']:,} 行"),
                  fontsize=11.3, color=theme.INK2, ha="center", va="center")
    grey_spans = [(spans["train"]["last"], spans["tuning"]["first"], T(f"{m['embargo_weekdays']}-weekday gap", f"{m['embargo_weekdays']} 个工作日间隔"), "center"),
                  (spans["tuning"]["last"], spans["holdout"]["first"], T(f"{m['embargo_weekdays']}-weekday gap", f"{m['embargo_weekdays']} 个工作日间隔"), "center"),
                  (spans["holdout"]["last"], spans["no_outcome"]["last"], T("no outcome yet", "结果尚未揭晓"), "right")]
    for i, (after, until, label, align) in enumerate(grey_spans):
        x0 = x_of(pd.Timestamp(after) + week)
        x1 = x_of(pd.Timestamp(until) + (week if i == 2 else pd.Timedelta(0)))
        theme.box(page, x0 + sliver, band_y, x1 - x0 - 2 * sliver, band_h, fill=theme.MUTED, radius=0.03)
        centre = (x0 + x1) / 2
        page.plot([centre, centre], [band_y - 0.05, band_y - 0.58], color=theme.AXIS, linewidth=0.9)   # leader to its label
        page.text(theme.RIGHT if align == "right" else centre, band_y - 0.75, label, fontsize=11.2, color=theme.INK,
                  ha=align, va="center")
    for year in range(2004, 2027, 2):
        page.text(x_of(f"{year}-01-01"), band_y - 0.31, str(year), fontsize=10.8, color=theme.INK2, ha="center", va="center")
        page.plot([x_of(f"{year}-01-01")] * 2, [band_y - 0.05, band_y - 0.14], color=theme.AXIS, linewidth=0.9)

    # -- B: where every raw row went --------------------------------------------------------
    top = 3.42
    theme.heading(page, theme.LEFT, top, T("Where every raw row went", "每一行原始数据的去向"),
                  T(f"{m['raw_rows']:,} rows in, {m['usable_rows']:,} kept", f"输入 {m['raw_rows']:,} 行，保留 {m['usable_rows']:,} 行"))
    rows = [(names["train"], spans["train"]["rows"], colors["train"]),
            (names["tuning"], spans["tuning"]["rows"], colors["tuning"]),
            (names["holdout"], spans["holdout"]["rows"], colors["holdout"]),
            (T("Skipped (gap)", "跳过（间隔）"), spans["gap"]["rows"], theme.MUTED),
            (T("No outcome yet", "结果未揭晓"), spans["no_outcome"]["rows"], theme.MUTED)]
    ax = theme.panel(fig, 2.25, 0.82, 2.25, 1.95, grid=None)
    ax.set_xlim(0, spans["train"]["rows"] * 1.02)
    ax.set_ylim(len(rows) - 0.45, -0.55)
    theme.bars(ax, range(len(rows)), [value for _, value, _ in rows], thickness=0.2, horizontal=True,
               color=[color for _, _, color in rows])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for label, _, _ in rows], fontsize=11.8, color=theme.INK)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    for i, (_, value, _) in enumerate(rows):
        ax.annotate(f"{value:,}", (value, i), xytext=(7, 0), textcoords="offset points", va="center", ha="left",
                    fontsize=11.8, annotation_clip=False)

    # -- C: the checks ------------------------------------------------------------------------
    x = 6.35
    theme.heading(page, x, top, T("Checked on every row", "逐行检查的项目"),
                  T("Problems found (0 = clean)", "发现的问题数（0 = 干净）"))
    p = m["problems"]
    theme.checklist(page, x, 2.62, [
        (T("Duplicate stock-date keys", "重复的“股票-日期”主键"), f"{p['duplicate_keys']:,}"),
        (T("Missing feature values", "缺失的特征值"), f"{p['missing_feature_values']:,}"),
        (T("Feature values outside 0 to 4", "超出 0–4 的特征值"), f"{p['features_outside_0_4']:,}"),
        (T("Labels outside 0 to 1", "超出 0–1 的标签"), f"{p['labels_outside_0_1']:,}"),
        (T("Dates shared by train and validation", "训练与验证文件共有的日期"), "0"),
    ], row=0.43, size=11.9, width=3.75)

    # -- D: why the gap? one square per weekly date around the first boundary -------------------
    x0 = 10.95
    theme.heading(page, x0, top, T("Why skip 13 weeks?", "为什么要跳过 13 周？") if len(first_gap) == 13 else
                  T(f"Why skip {len(first_gap)} weeks?", f"为什么要跳过 {len(first_gap)} 周？"),
                  T("One square = one weekly date around the first boundary", "一个方块 = 第一个分界处的一个周度日期"),
                  width=4.5)
    last_train = pd.Timestamp(spans["train"]["last"])
    first_tune = pd.Timestamp(spans["tuning"]["first"])
    label_ends = last_train + pd.offsets.BDay(m["target_horizon_business_days"])
    strip = ([(d, "train") for d in train_dates[-5:]] + [(d, "gap") for d in first_gap]
             + [(d, "tuning") for d in per_date.loc[per_date["tuning"] > 0, "date"].iloc[:5]])
    pitch = 4.5 / len(strip)
    side, y_sq = pitch * 0.78, 1.86
    centres = {}
    for i, (date, kind) in enumerate(strip):
        cx = x0 + pitch * (i + 0.5)
        centres[pd.Timestamp(date)] = cx
        theme.box(page, cx - side / 2, y_sq, side, side, fill=colors.get(kind, theme.MUTED), radius=0.03)
    a, b = centres[last_train], x0 + pitch * (sum(pd.Timestamp(d) <= label_ends for d, _ in strip) - 0.5)
    y_arrow = y_sq + side + 0.26
    page.annotate("", xy=(b + pitch * 0.3, y_arrow), xytext=(a, y_arrow),
                  arrowprops=dict(arrowstyle="-|>", color=theme.INK, linewidth=1.3, shrinkA=0, shrinkB=0, mutation_scale=13))
    page.plot([a, a], [y_sq + side + 0.05, y_arrow], color=theme.INK, linewidth=1.3)
    theme.fit(fig, page.text(a - pitch * 0.4, y_arrow + 0.27,
                             T(f"label of the last training week needs the next {m['target_horizon_business_days']} business days",
                               f"最后一个训练周的标签要用到之后 {m['target_horizon_business_days']} 个交易日"),
                             fontsize=11.2, va="center", ha="left"), 4.5 - (a - pitch * 0.4 - x0))
    page.text(a, y_sq - 0.2, T("last train week", "最后的训练周"), fontsize=10.6, color=theme.INK2, ha="center", va="center")
    page.text(a, y_sq - 0.44, str(last_train.date()), fontsize=10.6, color=theme.INK2, ha="center", va="center")
    c = centres[first_tune]
    page.text(c, y_sq - 0.2, T("first tuning week", "最早的调参周"), fontsize=10.6, color=theme.INK2, ha="center", va="center")
    page.text(c, y_sq - 0.44, str(first_tune.date()), fontsize=10.6, color=theme.INK2, ha="center", va="center")
    page.text((a + c) / 2, y_sq - 0.2, T(f"{len(first_gap)} weeks skipped", f"跳过 {len(first_gap)} 周"), fontsize=10.6,
              color=theme.INK2, ha="center", va="center")
    page.text((a + c) / 2, y_sq - 0.44, T(f"{m['weekdays_between']['train_to_tuning']} weekdays apart",
                                           f"相隔 {m['weekdays_between']['train_to_tuning']} 个工作日"),
              fontsize=10.6, color=theme.INK2, ha="center", va="center")
    theme.check(page, x0 + 0.11, 0.9)
    theme.fit(fig, page.text(x0 + 0.36, 0.9, T("Tuning starts only after every training label is complete",
                                               "调参集开始时，所有训练标签都已完整揭晓"),
                             fontsize=11.9, va="center", ha="left"), 4.14)

    # loop-back note: an earlier snapshot gave one holdout week less
    earlier = read_json(MODELS / "Baseline/results/xinchen_baseline_20261030/data_provenance/split_manifest.json")
    note = ""
    if earlier and earlier["partitions"]["holdout"]["dates"] < spans["holdout"]["dates"]:
        before, now = earlier["partitions"]["holdout"]["dates"], spans["holdout"]["dates"]
        note = T(f"Loop back to collection: a newer download added scored weeks ({before} → {now} holdout weeks), so we re-split",
                 f"回到采集：重新下载后多了已揭晓的周（留出集 {before} → {now} 周），于是重新切分")
    theme.footer(page, stage, source="Numerai Classic v6.0", loop_note=note)
    return fig


if __name__ == "__main__":
    run(2, main)
