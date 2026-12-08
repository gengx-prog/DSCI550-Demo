"""Stage 1 of 5 - Data collection.

Where does the data come from, and what exactly did we get?

  1. Ask Numerai's public API (the ``numerapi`` package, no account needed) which
     v6.0 files exist and which round is live right now.
  2. Download the current live round.
  3. Take stock of the historical snapshot downloaded for the project
     (train.parquet + validation.parquet) and check it against the download manifest.
  4. Count the rows on every date and draw the coverage of everything collected.

Output: outputs/figures/1_data_collection.png and outputs/results/collection.json
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "support"))  # noqa: E401,E702

from demokit import DATA, LIVE, MODELS, RESULTS, T, run, write_json

import json
import os
import threading
import time
from datetime import datetime

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from demokit import theme

VERSION = "v6.0"
ARCHIVED_ROUND = dict(round=1399, path=MODELS / "examples" / "round1399.parquet")
API_SECONDS, DOWNLOAD_SECONDS = 12, 30     # give up on the network after this long and continue offline


def within(seconds, work):
    """Run ``work()`` in the background and stop waiting after ``seconds``."""
    result = {}

    def target():
        try:
            result["value"] = work()
        except Exception as exc:  # reported to the caller below
            result["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"no answer after {seconds} s")
    if "error" in result:
        raise result["error"]
    return result["value"]


def ask_numerai():
    """Which v6.0 files does Numerai publish, and which round is live?"""
    from numerapi import NumerAPI

    api = NumerAPI(verbosity="CRITICAL", show_progress_bars=False)     # this program reports connection problems itself
    files = sorted(name for name in api.list_datasets() if name.startswith(VERSION + "/"))
    return api, files, api.get_current_round()


def download_live_round(api, round_number):
    """Download the live features of one round into outputs/live/round_<n>.parquet."""
    target = LIVE / f"round_{round_number}.parquet"
    staged = LIVE / f"round_{round_number}.{os.getpid()}.download"
    for leftover in LIVE.glob("*.download*"):
        leftover.unlink(missing_ok=True)
    api.download_dataset(f"{VERSION}/live.parquet", str(staged), round_num=round_number)
    describe_live_file(staged)           # refuse a truncated or malformed file
    os.replace(staged, target)
    return target


def describe_live_file(path):
    """One live file = one complete cross-section: a single date, each stock once."""
    keys = pq.read_table(path, columns=["date", "numerai_ticker"]).to_pandas()
    if keys.empty or keys["date"].nunique() != 1 or keys["numerai_ticker"].duplicated().any():
        raise ValueError(f"{path.name} is not one complete live cross-section")
    return dict(rows=len(keys), date=str(pd.to_datetime(keys["date"].iloc[0]).date()),
                columns=pq.ParquetFile(path).metadata.num_columns, megabytes=path.stat().st_size / 1e6)


def rows_per_date(path):
    """Number of rows (stocks) on every date of one Parquet file; reads only the date column."""
    counts = pc.value_counts(pq.read_table(path, columns=["date"]).column("date")).to_pylist()
    series = pd.Series({pd.Timestamp(item["values"]): item["counts"] for item in counts}).sort_index()
    return series


def main(stage):
    # 1 -- what does Numerai offer right now? -------------------------------------
    api = files = live_round = None
    with stage.step(T("Ask Numerai's public API what is available", "向 Numerai 公开接口查询可用数据")) as step:
        try:
            api, files, live_round = within(API_SECONDS, ask_numerai)
            step.detail = T(f"{len(files)} files in {VERSION}  ·  live round {live_round}",
                            f"{VERSION} 共 {len(files)} 个文件  ·  当前轮次 {live_round}")
        except Exception:
            step.fallback = True
            step.detail = T("not reachable right now - continuing with local files", "暂时无法连接，改用本地文件继续")

    # 2 -- collect the live round ---------------------------------------------------
    live = None
    if api is not None:
        with stage.step(T(f"Download live round {live_round}", f"下载实时轮次 {live_round}")) as step:
            try:
                tick = time.perf_counter()
                path = within(DOWNLOAD_SECONDS, lambda: download_live_round(api, live_round))
                live = dict(round=live_round, path=path, source="downloaded now",
                            seconds=time.perf_counter() - tick, **describe_live_file(path))
                step.detail = T(f"{live['rows']:,} stocks  ·  date {live['date']}  ·  {live['megabytes']:.1f} MB",
                                f"{live['rows']:,} 只股票  ·  日期 {live['date']}  ·  {live['megabytes']:.1f} MB")
            except Exception:
                step.fallback = True
                step.detail = T("download did not finish - using a saved round", "下载未完成，改用已保存的轮次")
    if live is None:  # offline: newest round downloaded earlier, otherwise the archived round
        earlier = sorted(LIVE.glob("round_*.parquet"), key=lambda p: p.stat().st_mtime)
        choice = dict(round=int(earlier[-1].stem.split("_")[1]), path=earlier[-1]) if earlier else ARCHIVED_ROUND
        when = datetime.fromtimestamp(choice["path"].stat().st_mtime).strftime("%Y-%m-%d %H:%M") if earlier else ""
        live = dict(round=choice["round"], path=choice["path"], seconds=0.0,
                    source=f"downloaded earlier ({when})" if earlier else "project archive",
                    **describe_live_file(choice["path"]))
        stage.note(T(f"Using live round {live['round']}" + (f", downloaded earlier ({when})" if earlier else " from the project archive"),
                     f"改用轮次 {live['round']}（{'此前已下载 ' + when if earlier else '来自项目归档'}）"),
                   T(f"{live['rows']:,} stocks  ·  date {live['date']}", f"{live['rows']:,} 只股票  ·  日期 {live['date']}"))

    # 3 -- the historical snapshot ---------------------------------------------------
    with stage.step(T("Check the historical snapshot against its download manifest",
                      "对照下载清单检查历史数据快照")) as step:
        manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        recorded = {entry["dataset"].split("/")[1]: entry for entry in manifest["files"]}
        downloaded_on = max(entry["verified_at_utc"] for entry in manifest["files"])[:10]
        history = {}
        for name in ("train.parquet", "validation.parquet"):
            path = DATA / name
            footer = pq.ParquetFile(path).metadata
            if path.stat().st_size != recorded[name]["bytes"]:
                raise ValueError(f"{name}: size differs from the download manifest")
            history[name] = dict(rows=footer.num_rows, columns=footer.num_columns, bytes=path.stat().st_size)
        step.detail = T(f"{sum(h['bytes'] for h in history.values()) / 1e9:.2f} GB  ·  sizes match the manifest of {downloaded_on}",
                        f"{sum(h['bytes'] for h in history.values()) / 1e9:.2f} GB  ·  大小与 {downloaded_on} 的清单一致")

    with stage.step(T("Read the feature dictionary (features.json)", "读取特征字典 features.json")) as step:
        dictionary = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
        numeric = {name: len([f for f in members if f != "feature_country"])
                   for name, members in dictionary["feature_sets"].items()}
        targets = len(dictionary["targets"])
        step.detail = T(f"{numeric['all']:,} numeric features + country  ·  {targets} targets",
                        f"{numeric['all']:,} 个数值特征 + 国家  ·  {targets} 个目标列")

    # 4 -- how many stocks on every date? -----------------------------------------------
    total_rows = sum(h["rows"] for h in history.values())
    with stage.step(T(f"Count the stocks on every date ({total_rows:,} rows)",
                      f"统计每个日期的股票数（共 {total_rows:,} 行）")) as step:
        per_date = {name: rows_per_date(DATA / name) for name in history}
        for name, counts in per_date.items():
            history[name].update(dates=len(counts), first=str(counts.index[0].date()), last=str(counts.index[-1].date()))
        weeks = sum(h["dates"] for h in history.values())
        step.detail = T(f"{weeks:,} weekly dates  ·  {history['train.parquet']['first']} to {history['validation.parquet']['last']}",
                        f"{weeks:,} 个周度日期  ·  {history['train.parquet']['first']} 至 {history['validation.parquet']['last']}")

    # -- record the facts for the later stages ------------------------------------------
    write_json(RESULTS / "collection.json", dict(
        collected_at=datetime.now().isoformat(timespec="seconds"), api_files=files, api_online=api is not None,
        snapshot_downloaded_on=downloaded_on, history=history, total_rows=total_rows,
        feature_sets=numeric, targets=targets,
        live=dict(round=live["round"], path=str(live["path"]), rows=live["rows"], date=live["date"],
                  source=live["source"])))

    # -- figure -----------------------------------------------------------------------------
    with stage.step(T("Draw the figure", "绘制图片")):
        figure = draw(stage, history, per_date, live, files, numeric, targets, downloaded_on, total_rows)
    stage.finish(figure)


def draw(stage, history, per_date, live, files, numeric, targets, downloaded_on, total_rows):
    train, valid = history["train.parquet"], history["validation.parquet"]
    years = pd.Timestamp(valid["last"]).year - pd.Timestamp(train["first"]).year + 1
    fig, page = theme.canvas(
        stage,
        T(f"{total_rows / 1e6:.2f} million stock-week rows collected: {years} years of history plus the live round",
          f"已采集 {total_rows / 1e4:,.0f} 万行“股票 × 日期”数据：{years} 年历史，加上实时轮次"),
        T("Source: Numerai Classic v6.0, downloaded with the public numerapi package (no account needed). "
          "One row = one stock on one date.",
          "来源：Numerai Classic v6.0，通过公开的 numerapi 包下载（无需账号）。一行 = 一只股票在一个日期的记录。"))

    # -- left: coverage of the collected files ------------------------------------------------
    theme.heading(page, theme.LEFT, 6.6,
                  T("How many stocks each file holds on every date", "每个文件在每个日期包含多少只股票"),
                  T("Weekly dates, 2003 to 2026. Each point is one date; its height is the number of rows (stocks).",
                    "周度日期，2003 至 2026 年。每个点是一个日期，高度为该日期的行数（股票数）。"))
    ax = theme.panel(fig, 1.3, 1.62, 8.75, 4.2)
    colors = dict(zip(per_date, theme.RAMP[:2]))
    for name, counts in per_date.items():
        ax.fill_between(counts.index, counts.values, color=colors[name], alpha=0.14, linewidth=0)
        ax.plot(counts.index, counts.values, color=colors[name], linewidth=1.9)
    live_date = pd.Timestamp(live["date"])
    ax.plot([live_date], [live["rows"]], marker="o", markersize=8.5, color=theme.RAMP[2], markeredgecolor="white",
            markeredgewidth=1.8, zorder=5, linestyle="none")
    top = max(max(c.max() for c in per_date.values()), live["rows"])
    grid_top = int(top // 1000 + 1) * 1000
    ax.set_ylim(0, grid_top * 1.27)
    ax.set_yticks(range(0, grid_top + 1, 1000))
    ax.set_xlim(pd.Timestamp("2002-06-01"), pd.Timestamp("2031-03-01"))
    ax.set_xticks([pd.Timestamp(f"{year}-01-01") for year in range(2004, 2028, 4)])
    ax.set_xticklabels([str(year) for year in range(2004, 2028, 4)])
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.set_ylabel(T("stocks per date", "每个日期的股票数"))
    for name, counts in per_date.items():           # direct labels above each file's stretch
        middle = counts.index[len(counts) // 2]
        ax.annotate(name, (middle, grid_top * 1.185), ha="center", va="center", fontsize=12.6, fontweight="semibold")
        ax.annotate(T(f"{history[name]['rows']:,} rows  ·  {history[name]['dates']} weeks",
                      f"{history[name]['rows']:,} 行  ·  {history[name]['dates']} 周"),
                    (middle, grid_top * 1.095), ha="center", va="center", fontsize=11.4, color=theme.INK2)
    ax.annotate(T(f"live round {live['round']}\n{live['rows']:,} stocks", f"实时轮次 {live['round']}\n{live['rows']:,} 只股票"),
                (live_date, live["rows"]), xytext=(13, 0), textcoords="offset points", ha="left", va="center",
                fontsize=11.4, fontweight="semibold", linespacing=1.35)
    boundary = pd.Timestamp(valid["first"])
    ax.plot([boundary, boundary], [0, grid_top], color=theme.AXIS, linewidth=0.9, zorder=1)
    if files is not None:
        theme.check(page, 1.41, 0.93)
        theme.fit(fig, page.text(1.63, 0.93, T(f"Numerai API reached just now: {len(files)} files listed in {VERSION}, live round {live['round']}",
                                                f"刚刚连通 Numerai 接口：{VERSION} 下共 {len(files)} 个文件，当前实时轮次 {live['round']}"),
                                 fontsize=11.8, va="center"), 8.4)
    else:
        theme.fit(fig, page.text(1.3, 0.93, T("Numerai API not reachable right now: this figure is built from local files",
                                              "当前无法连接 Numerai 接口：本图由本地文件生成"),
                                 fontsize=11.8, color=theme.INK2, va="center"), 8.7)

    # -- right: what was collected ------------------------------------------------------------
    x, width = 10.85, 4.6
    theme.heading(page, x, 6.6, T("What was collected", "采集到的内容"),
                  T(f"Historical snapshot downloaded on {downloaded_on}", f"历史数据快照下载于 {downloaded_on}"))
    y = 5.5
    cards = [
        (theme.RAMP[0], "train.parquet",
         T(f"{train['rows']:,} rows  ×  {train['columns']:,} columns", f"{train['rows']:,} 行  ×  {train['columns']:,} 列"),
         f"{train['first']}  →  {train['last']}   ·   {train['bytes'] / 1e9:.2f} GB"),
        (theme.RAMP[1], "validation.parquet",
         T(f"{valid['rows']:,} rows  ×  {valid['columns']:,} columns", f"{valid['rows']:,} 行  ×  {valid['columns']:,} 列"),
         f"{valid['first']}  →  {valid['last']}   ·   {valid['bytes'] / 1e9:.2f} GB"),
        (theme.RAMP[2], T(f"live.parquet  ·  round {live['round']}", f"live.parquet  ·  轮次 {live['round']}"),
         T(f"{live['rows']:,} rows  ×  {live['columns']:,} columns", f"{live['rows']:,} 行  ×  {live['columns']:,} 列"),
         T(f"date {live['date']}   ·   {live_source_text(live)}", f"日期 {live['date']}   ·   {live_source_text(live)}")),
    ]
    for color, name, size, span in cards:
        page.add_patch(theme.FancyBboxPatch((x, y - 0.08), 0.2, 0.16, boxstyle="round,pad=0,rounding_size=0.04",
                                            facecolor=color, edgecolor="none"))
        page.text(x + 0.34, y, name, fontsize=13.2, fontweight="semibold", va="center")
        page.text(x + 0.34, y - 0.32, size, fontsize=12, va="center")
        theme.fit(fig, page.text(x + 0.34, y - 0.62, span, fontsize=11.4, color=theme.INK2, va="center"), width - 0.34)
        y -= 1.06
    y += 0.12
    page.plot([x, x + width], [y, y], color=theme.GRID, linewidth=0.9)
    theme.fit(fig, page.text(x, y - 0.36, T(f"Each row: {numeric['all']:,} numeric features + country",
                                            f"每一行：{numeric['all']:,} 个数值特征 + 国家"),
                             fontsize=13, fontweight="semibold", va="center"), width)
    theme.fit(fig, page.text(x, y - 0.68, T(f"feature sets: small {numeric['small']}  ·  medium {numeric['medium']}  ·  all {numeric['all']:,}",
                                            f"特征集：small {numeric['small']}  ·  medium {numeric['medium']}  ·  all {numeric['all']:,}"),
                             fontsize=11.4, color=theme.INK2, va="center"), width)
    theme.fit(fig, page.text(x, y - 1.1, T(f"{targets} targets  ·  main: target_jupiter_60", f"{targets} 个目标列  ·  主目标 target_jupiter_60"),
                             fontsize=13, fontweight="semibold", va="center"), width)
    theme.fit(fig, page.text(x, y - 1.42, T("rank of the stock's return over the next 60 business days",
                                            "该股票未来 60 个交易日收益在当期的排名"),
                             fontsize=11.4, color=theme.INK2, va="center"), width)

    theme.footer(page, stage, source="Numerai Classic v6.0  ·  numerapi",
                 loop_note=T("This stage repeats every round: Numerai releases new live data Tuesday to Saturday",
                             "本阶段每轮都会重复：Numerai 在周二至周六发布新的实时数据"))
    return fig


def live_source_text(live):
    if live["source"] == "downloaded now":
        return T(f"downloaded just now in {live['seconds']:.1f} s", f"刚刚下载，用时 {live['seconds']:.1f} 秒")
    if live["source"].startswith("downloaded earlier"):
        return T(live["source"], "此前已下载" + live["source"][len("downloaded earlier"):])
    return T("from the project archive", "来自项目归档")


if __name__ == "__main__":
    run(1, main)
