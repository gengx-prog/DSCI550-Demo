"""Stage 4 of 5 - Analysis / machine learning.

Train a model, then measure it on dates it has never seen.

  1. Draw the baseline's training sample (200,000 train rows, seed 7) and train the
     baseline live: LightGBM, 300 trees on 100 features.
  2. Predict every tuning and holdout row and score each weekly date with Numerai's
     CORR (the official ``numerai_tools`` scoring function).
  3. Load the archived date-by-date scores of the improved model, Q79. Its 11 component
     models were trained offline, so they are not retrained here; instead one holdout
     date is re-scored live from the component checkpoints as a check.
  4. Rank the current live round with both models.

Output: outputs/figures/4_analysis_machine_learning.png, outputs/results/scores_by_date.csv,
        outputs/results/live_round_predictions.csv and outputs/results/modelling.json
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "support"))  # noqa: E401,E702

from demokit import DATA, LIVE, MODELS, PROCESSED, RESULTS, T, ensure_stage_outputs, read_json, run, write_json

import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather
import pyarrow.parquet as pq

from demokit import theme

# The team's baseline, exactly as archived (xinchen_baseline_20261030).
BASELINE = dict(n_estimators=300, learning_rate=0.05, max_depth=5, num_leaves=31, colsample_bytree=0.1,
                verbosity=-1, n_jobs=12, random_state=7, feature_fraction_seed=7, bagging_seed=7,
                data_random_seed=7, deterministic=True, force_col_wise=True)
SAMPLE_ROWS, SEED = 200_000, 7
ARCHIVED_MODEL = MODELS / "Baseline" / "results" / "xinchen_baseline_20261030" / "models" / "B0_small_main.txt"
ARCHIVED_BASELINE_SCORES = MODELS / "baseline_checkpoint" / "per_date_CORR.csv"
ARCHIVED_Q79_SCORES = MODELS / "Q79" / "evidence" / "Q79_per_date_CORR.csv"
ARCHIVED_ROUND = dict(round=1399, path=MODELS / "examples" / "round1399.parquet")
SPLITS = ("tuning", "holdout")


def matrix(table, features):
    """Feature columns of an Arrow table as one array (rows x features)."""
    return np.column_stack([table[name].to_numpy() for name in features])


def trees_only(model_text):
    """The trees of a LightGBM model file, without the parameter footer."""
    return model_text[: model_text.index("end of trees")]


def score_dates(table, predictions, target):
    """Numerai CORR of the predictions on every date, computed by Numerai's own scoring function."""
    from numerai_tools.scoring import numerai_corr

    frame = pd.DataFrame(dict(date=table["date"].to_numpy(), ticker=table["numerai_ticker"].to_pandas(),
                              prediction=predictions, target=table[target].to_numpy()))
    rows = []
    for date, group in frame.groupby("date", sort=True):
        group = group.sort_values("ticker")
        corr = numerai_corr(group[["prediction"]], group["target"], max_filtered_index_ratio=0)["prediction"]
        rows.append((date, len(group), float(corr)))
    return pd.DataFrame(rows, columns=["date", "rows", "baseline"])


def corr_one_date(predictions, target):
    """The same score written out: rank -> normal scores -> signed power 1.5 on both sides -> Pearson."""
    from scipy.stats import norm, rankdata

    scores = norm.ppf((rankdata(predictions) - 0.5) / len(predictions))
    centred = target - target.mean()
    return float(np.corrcoef(np.sign(scores) * np.abs(scores) ** 1.5, np.sign(centred) * np.abs(centred) ** 1.5)[0, 1])


def q79_predictor(quarter=None):
    """Q79 for the shipped quarter, or rebuilt for an archived historical quarter."""
    scripts = str(MODELS / "Q79" / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from predict import BestModel

    if quarter is None:
        return BestModel(MODELS / "Q79", device="cpu")
    plan = json.loads((MODELS / "Q79" / "model.json").read_text(encoding="utf-8"))
    routes = json.loads((MODELS / "historical" / "routes.json").read_text(encoding="utf-8"))
    artifacts = {name: dict(path="Q79/" + item["path"], sha256=item["sha256"]) for name, item in plan["artifacts"].items()}
    artifacts.update(routes[quarter])                  # the four components that are retrained every quarter
    return BestModel(MODELS, manifest={**plan, "quarter": quarter, "artifacts": artifacts}, device="cpu")


def one_date_all_features(date, columns):
    """Every stock of one date from the raw validation file (only the row groups that hold that date)."""
    file = pq.ParquetFile(DATA / "validation.parquet")
    position = file.schema_arrow.get_field_index("date")
    groups = []
    for index in range(file.num_row_groups):
        stats = file.metadata.row_group(index).column(position).statistics
        if stats is None or stats.min <= date <= stats.max:
            groups.append(index)
    table = file.read_row_groups(groups, columns=columns, use_threads=True)
    return table.filter(pc.equal(table["date"], date)).to_pandas()


def choose_live_round():
    """The round downloaded by stage 1, else the newest earlier download, else the archived round."""
    collected = (read_json(RESULTS / "collection.json") or {}).get("live") or {}
    if collected.get("path") and pathlib.Path(collected["path"]).is_file():
        return dict(round=collected["round"], path=pathlib.Path(collected["path"]), source=collected.get("source", ""))
    earlier = sorted(LIVE.glob("round_*.parquet"), key=lambda path: path.stat().st_mtime)
    if earlier:
        return dict(round=int(earlier[-1].stem.split("_")[1]), path=earlier[-1], source="downloaded earlier")
    return dict(ARCHIVED_ROUND, source="project archive")


def rank_round(candidate, booster, features, q79_inputs):
    """Percentile ranks of one live round from the baseline and, when it supports the round's quarter, from Q79."""
    frame = pd.read_parquet(candidate["path"], columns=q79_inputs)
    tick = time.perf_counter()
    baseline = pd.Series(booster.predict(frame[features].to_numpy(), num_threads=BASELINE["n_jobs"])).rank(pct=True)
    info = dict(round=candidate["round"], source=candidate["source"], rows=len(frame),
                date=str(pd.to_datetime(frame["date"].iloc[0]).date()), baseline_seconds=time.perf_counter() - tick)
    ranked = pd.DataFrame(dict(numerai_ticker=frame["numerai_ticker"].to_numpy(), baseline=baseline.to_numpy()))
    try:
        tick = time.perf_counter()
        q79 = q79_predictor().predict(frame)[["numerai_ticker", "prediction"]].rename(columns={"prediction": "q79"})
        info["q79_seconds"] = time.perf_counter() - tick
        ranked = ranked.merge(q79, on="numerai_ticker", validate="one_to_one")
    except Exception as exc:                          # for example: a round outside the quarter Q79 was built for
        info["q79_error"] = f"{type(exc).__name__}: {exc}"
    return info, ranked


def main(stage):
    ensure_stage_outputs(2, [PROCESSED / "train.feather", PROCESSED / "tuning.feather", PROCESSED / "holdout.feather",
                             PROCESSED / "split_manifest.json"], stage)
    manifest = read_json(PROCESSED / "split_manifest.json")
    features, target = manifest["features"], manifest["target"]
    facts = dict(created=datetime.now().isoformat(timespec="seconds"), target=target)

    with stage.step(T("Start the modelling libraries (LightGBM, Numerai scoring, PyTorch)",
                      "启动建模库（LightGBM、Numerai 评分、PyTorch）")) as step:
        import lightgbm as lgb
        import numerai_tools.scoring  # noqa: F401
        import scipy.stats  # noqa: F401
        try:
            import torch
            step.detail = f"LightGBM {lgb.__version__}  ·  PyTorch {torch.__version__.split('+')[0]}"
        except Exception as exc:  # Q79 cannot be re-run without it; the baseline still can
            step.detail = T(f"LightGBM {lgb.__version__}  ·  PyTorch unavailable ({type(exc).__name__})",
                            f"LightGBM {lgb.__version__}  ·  PyTorch 不可用（{type(exc).__name__}）")

    # 1 -- the baseline, trained now ---------------------------------------------------------------
    with stage.step(T(f"Draw the baseline's training sample: {SAMPLE_ROWS:,} train rows, seed {SEED}",
                      f"抽取基线模型的训练样本：{SAMPLE_ROWS:,} 行训练数据，随机种子 {SEED}")) as step:
        train = feather.read_table(PROCESSED / "train.feather", columns=[target, *features])
        chosen = np.random.RandomState(SEED).choice(train.num_rows, SAMPLE_ROWS, replace=False)   # = DataFrame.sample(n, random_state=7)
        sample = train.take(pa.array(chosen))
        X, y = pd.DataFrame(matrix(sample, features), columns=features), sample[target].to_numpy()
        step.detail = T(f"{SAMPLE_ROWS:,} of {train.num_rows:,} rows  ×  {len(features)} features",
                        f"{train.num_rows:,} 行中抽取 {SAMPLE_ROWS:,} 行  ×  {len(features)} 个特征")
        del train, sample

    with stage.step(T(f"Train the baseline: LightGBM, {BASELINE['n_estimators']} trees on {len(features)} features",
                      f"训练基线模型：LightGBM，{BASELINE['n_estimators']} 棵树，{len(features)} 个特征")) as step:
        tick = time.perf_counter()
        model = lgb.LGBMRegressor(**BASELINE).fit(X, y)
        fit_seconds = time.perf_counter() - tick
        booster = model.booster_
        same_trees = None
        if ARCHIVED_MODEL.is_file():
            same_trees = trees_only(booster.model_to_string()) == trees_only(lgb.Booster(model_file=str(ARCHIVED_MODEL)).model_to_string())
        step.detail = T(f"trained in {fit_seconds:.1f} s", f"训练用时 {fit_seconds:.1f} 秒") + (
            T("  ·  identical to the archived October model", "  ·  与 10 月存档模型完全一致") if same_trees else
            T("  ·  differs from the archived October model", "  ·  与 10 月存档模型不同") if same_trees is False else "")
    facts["baseline"] = dict(parameters=BASELINE, sample_rows=SAMPLE_ROWS, seed=SEED, features=len(features),
                             fit_seconds=fit_seconds, trees_identical_to_archive=same_trees)

    # 2 -- measure it on later dates -------------------------------------------------------------------
    with stage.step(T("Predict every tuning and holdout row with the new model",
                      "用新模型预测调参集和留出集的每一行")) as step:
        tick = time.perf_counter()
        parts, predictions = {}, {}
        for name in SPLITS:
            parts[name] = feather.read_table(PROCESSED / f"{name}.feather", columns=["numerai_ticker", "date", target, *features])
            predictions[name] = booster.predict(matrix(parts[name], features), num_threads=BASELINE["n_jobs"])
        n_predictions = sum(len(p) for p in predictions.values())
        facts["baseline"]["predict_seconds"] = time.perf_counter() - tick
        step.detail = T(f"{n_predictions:,} predictions", f"{n_predictions:,} 个预测值")

    with stage.step(T("Score every weekly date with Numerai's CORR (official scoring code)",
                      "用 Numerai 的 CORR（官方评分代码）给每个周度日期打分")) as step:
        scores = pd.concat([score_dates(parts[name], predictions[name], target).assign(split=name) for name in SPLITS],
                           ignore_index=True)
        scores["date"] = scores["date"].astype("datetime64[ns]")
        check_date = scores["date"].iloc[-1]                      # one date recomputed with the formula written out
        last = parts["holdout"]["date"].to_numpy() == np.datetime64(check_date)
        written_out = corr_one_date(predictions["holdout"][last], parts["holdout"][target].to_numpy()[last].astype(float))
        facts["baseline"]["formula_check"] = dict(date=str(check_date.date()), official=float(scores["baseline"].iloc[-1]),
                                                  written_out=written_out)
        archive_gap = None
        if ARCHIVED_BASELINE_SCORES.is_file():
            archive = pd.read_csv(ARCHIVED_BASELINE_SCORES, parse_dates=["date"]).rename(columns={"CORR": "archived"})
            merged = scores.merge(archive[["date", "archived"]], on="date", how="inner")
            if len(merged) == len(scores):
                archive_gap = float((merged["baseline"] - merged["archived"]).abs().max())
        facts["baseline"]["max_difference_from_archived_scores"] = archive_gap
        means = scores.groupby("split")["baseline"].mean()
        step.detail = T(f"{len(scores)} dates  ·  tuning mean {means['tuning']:.4f}  ·  holdout mean {means['holdout']:.4f}",
                        f"{len(scores)} 个日期  ·  调参集均值 {means['tuning']:.4f}  ·  留出集均值 {means['holdout']:.4f}")

    # 3 -- the improved model: archived scores, plus one date re-scored live ------------------------------
    with stage.step(T("Load Q79's archived date-by-date scores (11 component models, trained offline)",
                      "读取 Q79 的逐日存档成绩（11 个子模型，离线训练）")) as step:
        archived_q79 = pd.read_csv(ARCHIVED_Q79_SCORES, parse_dates=["date"]).rename(columns={"CORR": "q79", "rows": "q79_rows"})
        scores = scores.merge(archived_q79[["date", "q79", "q79_rows"]], on="date", how="left")
        if scores["q79"].isna().any() or (scores["q79_rows"] != scores["rows"]).any():
            raise ValueError("Q79's archived scores do not cover the same dates and stocks as this run")
        q_means = scores.groupby("split")["q79"].mean()
        step.detail = T(f"same {len(scores)} dates  ·  tuning mean {q_means['tuning']:.4f}  ·  holdout mean {q_means['holdout']:.4f}",
                        f"相同的 {len(scores)} 个日期  ·  调参集均值 {q_means['tuning']:.4f}  ·  留出集均值 {q_means['holdout']:.4f}")
    scores = scores[["split", "date", "rows", "baseline", "q79"]]
    scores.to_csv(RESULTS / "scores_by_date.csv", index=False, date_format="%Y-%m-%d", float_format="%.17g")

    plan = json.loads((MODELS / "Q79" / "model.json").read_text(encoding="utf-8"))
    q79_inputs = ["date", "numerai_ticker", "feature_country", *plan["features"]]
    first_holdout = scores.loc[scores["split"] == "holdout", "date"].iloc[0]
    recheck = dict(date=str(first_holdout.date()), done=False)
    with stage.step(T(f"Re-score Q79 live on {recheck['date']}: {len(plan['artifacts'])} models, {len(plan['features']):,} features",
                      f"现场重算 Q79 在 {recheck['date']} 的成绩：{len(plan['artifacts'])} 个模型，{len(plan['features']):,} 个特征")) as step:
        try:
            frame = one_date_all_features(recheck["date"], [*q79_inputs, target])
            tick = time.perf_counter()
            result = q79_predictor(str(first_holdout.to_period("Q"))).predict(frame[q79_inputs])
            both = result.merge(frame[["numerai_ticker", target]], on="numerai_ticker", validate="one_to_one")
            live_corr = corr_one_date(both["signal"].to_numpy(), both[target].to_numpy(dtype=float))
            archived_corr = float(scores.loc[scores["date"] == first_holdout, "q79"].iloc[0])
            recheck.update(done=True, rows=len(both), live=live_corr, archived=archived_corr,
                           seconds=time.perf_counter() - tick)
            step.detail = T(f"{len(both):,} stocks  ·  CORR {live_corr:.4f} live, {archived_corr:.4f} in the archive",
                            f"{len(both):,} 只股票  ·  现场 CORR {live_corr:.4f}，存档 {archived_corr:.4f}")
        except Exception as exc:                      # the archived scores stay valid; say that the live check did not run
            recheck["error"] = f"{type(exc).__name__}: {exc}"
            step.detail = T(f"not available in this run ({type(exc).__name__})", f"本次未能完成（{type(exc).__name__}）")
    facts["q79"] = dict(model=plan["model"], components=len(plan["artifacts"]), features=len(plan["features"]),
                        trees=sum(1 for item in plan["artifacts"].values() if item["path"].endswith(".txt")),
                        neural_nets=sum(1 for item in plan["artifacts"].values() if item["path"].endswith(".npz")),
                        shipped_quarter=plan["quarter"], recheck=recheck)

    # 4 -- the live round ---------------------------------------------------------------------------------
    live = choose_live_round()
    with stage.step(T(f"Rank live round {live['round']} with both models", f"用两个模型给实时轮次 {live['round']} 排名")) as step:
        candidates = [live] + ([dict(ARCHIVED_ROUND, source="project archive")] if live["path"] != ARCHIVED_ROUND["path"] else [])
        ranked_rounds = []
        for candidate in candidates:                   # the archived round is used when Q79 cannot rank the current one
            try:
                ranked_rounds.append(rank_round(candidate, booster, features, q79_inputs))
            except OSError as exc:
                stage.note(T(f"Round {candidate['round']} could not be read", f"无法读取轮次 {candidate['round']}"), str(exc))
                continue
            if "q79" in ranked_rounds[-1][1]:
                break
            if candidate is not candidates[-1]:
                stage.note(T(f"Q79 has no models for the quarter of round {candidate['round']}: using the archived round",
                             f"Q79 没有轮次 {candidate['round']} 所在季度的模型：改用归档轮次"))
        if not ranked_rounds:
            raise RuntimeError("No live round could be read")
        live_info, ranked = next((item for item in ranked_rounds if "q79" in item[1]), ranked_rounds[0])
        if "q79" in ranked:
            top = max(len(ranked) // 10, 1)
            live_info.update(rank_agreement=float(ranked["baseline"].corr(ranked["q79"], method="spearman")),
                             top_decile=top,
                             top_decile_shared=int(len(set(ranked.nlargest(top, "baseline")["numerai_ticker"])
                                                       & set(ranked.nlargest(top, "q79")["numerai_ticker"]))))
        ranked.to_csv(RESULTS / "live_round_predictions.csv", index=False, float_format="%.10f")
        step.detail = T(f"round {live_info['round']}  ·  {live_info['rows']:,} stocks of {live_info['date']}  ·  saved",
                        f"轮次 {live_info['round']}  ·  {live_info['date']} 的 {live_info['rows']:,} 只股票  ·  已保存")
    facts["live_round"] = live_info

    summary = {}
    for split in SPLITS:
        part = scores[scores["split"] == split]
        summary[split] = dict(dates=len(part), rows=int(part["rows"].sum()), first=str(part["date"].iloc[0].date()),
                              last=str(part["date"].iloc[-1].date()),
                              **{model: dict(mean=float(part[model].mean()), std=float(part[model].std()),
                                             positive=float((part[model] > 0).mean())) for model in ("baseline", "q79")})
    facts["scores"] = summary
    write_json(RESULTS / "modelling.json", facts)

    with stage.step(T("Draw the figure", "绘制图片")):
        figure = draw(stage, facts, scores)
    stage.finish(figure)


def draw(stage, facts, scores):
    base, q79, live, summary = facts["baseline"], facts["q79"], facts["live_round"], facts["scores"]
    recheck = q79["recheck"]
    names = dict(baseline=T("Baseline", "基线模型"), q79=T("Q79 ensemble", "Q79 集成模型"))
    colors = dict(baseline=theme.BLUE, q79=theme.ORANGE)
    period = dict(tuning=T("Tuning", "调参集"), holdout=T("Holdout", "留出集"))
    hold = summary["holdout"]
    n_dates = sum(summary[split]["dates"] for split in SPLITS)
    fig, page = theme.canvas(
        stage,
        T(f"Trained live in {base['fit_seconds']:.1f} s, the baseline scores {hold['baseline']['mean']:.4f} on the holdout; "
          f"the Q79 ensemble scores {hold['q79']['mean']:.4f}",
          f"基线模型现场训练用时 {base['fit_seconds']:.1f} 秒，留出集 CORR 为 {hold['baseline']['mean']:.4f}；"
          f"Q79 集成模型为 {hold['q79']['mean']:.4f}"),
        T("Each model is scored only on dates after its training data. CORR is computed inside each weekly date, then averaged over the dates.",
          "每个模型只在其训练数据之后的日期上评分。CORR 先在每个周度日期内计算，再对各日期取平均。"))

    # -- left: the two models -------------------------------------------------------------------------
    x, width = theme.LEFT, 4.3

    def card(y, key, tagline, lines, checks):
        """Model name, one line of context, facts, then checks: True = passed, False = not passed, None = plain remark."""
        theme.box(page, x, y - 0.085, 0.2, 0.17, fill=colors[key], radius=0.04)
        page.text(x + 0.34, y, names[key], fontsize=15.2, fontweight="semibold", va="center", ha="left")
        theme.fit(fig, page.text(x, y - 0.35, tagline, fontsize=11.8, color=theme.INK2, va="center", ha="left"), width)
        y -= 0.76
        for line in lines:
            theme.fit(fig, page.text(x, y, line, fontsize=12.2, va="center", ha="left"), width)
            y -= 0.32
        y -= 0.06
        for state, line in checks:
            if state:
                theme.check(page, x + 0.11, y)
            elif state is False:
                page.add_patch(theme.Circle((x + 0.11, y), 0.1, facecolor="white", edgecolor=theme.MUTED, linewidth=1.3))
            theme.fit(fig, page.text(x + 0.34, y, line, fontsize=11.8, va="center", ha="left",
                                     color=theme.INK2 if state is None else theme.INK), width - 0.34)
            y -= 0.32

    parameters = base["parameters"]
    gap = base["max_difference_from_archived_scores"]
    baseline_checks = []
    if base["trees_identical_to_archive"] is not None:
        baseline_checks.append((bool(base["trees_identical_to_archive"]),
                                T("Identical to the archived October model", "与 10 月存档的模型完全一致")
                                if base["trees_identical_to_archive"] else
                                T("Differs from the archived October model", "与 10 月存档的模型不一致")))
    if gap is not None:
        baseline_checks.append((gap < 1e-9, T(f"All {n_dates} date scores match the archive", f"全部 {n_dates} 个日期的成绩与存档一致")
                                if gap < 1e-9 else
                                T(f"Date scores differ from the archive by up to {gap:.1e}", f"逐日成绩与存档最大相差 {gap:.1e}")))
    card(6.6, "baseline", T(f"The reference model, retrained just now in {base['fit_seconds']:.1f} s",
                            f"参照模型，刚刚现场重新训练，用时 {base['fit_seconds']:.1f} 秒"), [
        T(f"LightGBM: {parameters['n_estimators']} trees, depth {parameters['max_depth']}",
          f"LightGBM：{parameters['n_estimators']} 棵树，深度 {parameters['max_depth']}"),
        T(f"{base['features']} features (Numerai's small set)", f"{base['features']} 个特征（Numerai 的 small 特征集）"),
        T(f"{base['sample_rows']:,} rows sampled from train (2003\u20132018)", f"从训练集（2003\u20132018）抽取 {base['sample_rows']:,} 行"),
    ], baseline_checks)
    if recheck["done"]:
        q79_checks = [(abs(recheck["live"] - recheck["archived"]) < 5e-4,
                       T(f"Re-scored live on {recheck['date']}: {recheck['live']:.4f} (archive {recheck['archived']:.4f})",
                         f"现场重算 {recheck['date']}：{recheck['live']:.4f}（存档 {recheck['archived']:.4f}）"))]
    else:
        q79_checks = [(False, T("Live re-score not available in this run", "本次未能完成现场重算"))]
    card(3.92, "q79", T("The improved model: trained offline, scores replayed", "改进模型：离线训练，成绩回放"), [
        T(f"{q79['trees']} tree models + {q79['neural_nets']} neural nets, blended by rank",
          f"{q79['trees']} 个树模型 + {q79['neural_nets']} 个神经网络，按排名融合"),
        T(f"{q79['features']:,} features + country", f"{q79['features']:,} 个特征 + 国家"),
        T("Four of its models are retrained every quarter", "其中 4 个模型每季度重新训练"),
        T("Design chosen on tuning dates, 100 experiment groups", "设计在调参集上选定，共 100 组实验"),
    ], q79_checks)

    # -- right: the score of each model on every date ---------------------------------------------------
    left, x0 = 5.4, 6.0
    plot_w = theme.RIGHT - x0
    theme.heading(page, left, 6.6, T("CORR on every weekly date after training", "训练期之后每个周度日期的 CORR"),
                  T("One bar = one weekly date. CORR is Numerai's rank correlation between predictions and outcomes (1.0 = perfect).",
                    "一根柱 = 一个周度日期。CORR 是 Numerai 对预测与实际结果的排名相关系数（1.0 = 完美）。"),
                  width=theme.RIGHT - left)
    low = min(scores["baseline"].min(), scores["q79"].min())
    high = max(scores["baseline"].max(), scores["q79"].max())
    y_low, y_high = np.floor(low / 0.02) * 0.02 - 0.004, high + 0.036
    start, end = scores["date"].min() - pd.Timedelta(days=75), scores["date"].max() + pd.Timedelta(days=215)
    panels = dict(baseline=(3.98, T("scored just now", "刚刚完成评分")), q79=(1.7, T("archived scores, replayed", "存档成绩回放")))
    height = 1.62
    for key, (bottom, how) in panels.items():
        ax = theme.panel(fig, x0, bottom, plot_w, height)
        ax.set_xlim(start, end)
        ax.set_ylim(y_low, y_high)
        for split in SPLITS:
            part = scores[scores["split"] == split]
            first, last = part["date"].iloc[0] - pd.Timedelta(days=4), part["date"].iloc[-1] + pd.Timedelta(days=4)
            ax.axvspan(first, last, color=theme.SOFT, linewidth=0, zorder=0)
            ax.bar(part["date"], part[key], width=5.0, color=colors[key], linewidth=0, zorder=3)
            mean = summary[split][key]["mean"]
            ax.plot([first, last], [mean, mean], color=theme.INK, linewidth=1.5, zorder=5, solid_capstyle="butt")
            ax.text(first + (last - first) / 2, y_high - 0.0125,
                    T(f"{period[split]}:  mean {mean:.4f}  \u00b7  std {summary[split][key]['std']:.4f}",
                      f"{period[split]}：均值 {mean:.4f}  \u00b7  标准差 {summary[split][key]['std']:.4f}"),
                    ha="center", va="center", fontsize=11.6, fontweight="semibold", zorder=6)
        ax.annotate(T("mean", "均值"), (scores["date"].max() + pd.Timedelta(days=4), summary["holdout"][key]["mean"]),
                    xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=10.8, color=theme.INK2)
        ax.axhline(0, color=theme.AXIS, linewidth=0.9, zorder=2)
        ax.set_yticks(np.arange(np.ceil(y_low / 0.04), np.floor((high + 0.004) / 0.04) + 1) * 0.04)
        ax.yaxis.set_major_formatter(lambda value, _: "0" if abs(value) < 1e-9 else f"{value:.2f}".replace("-", "\u2212"))
        ax.spines["bottom"].set_visible(False)
        years = range(scores["date"].min().year + 1, scores["date"].max().year + 1)
        ax.set_xticks([pd.Timestamp(f"{year}-01-01") for year in years])
        ax.set_xticklabels([str(year) for year in years] if key == "q79" else [])
        ax.tick_params(axis="x", length=0)
        label_y = bottom + height + 0.2                                   # the panel's name, above its top-left corner
        theme.box(page, left, label_y - 0.085, 0.2, 0.17, fill=colors[key], radius=0.04)
        theme.lead_line(page, left + 0.3, label_y, names[key], "\u00b7  " + how, size=12.4, rest_color=theme.INK2)

    # -- bottom: the live round ----------------------------------------------------------------------------
    theme.box(page, theme.LEFT, 0.7, theme.RIGHT - theme.LEFT, 0.5)
    if "q79_seconds" in live:
        rest = T(f"{live['rows']:,} stocks of {live['date']} ranked by both models just now "
                 f"(Baseline {live['baseline_seconds']:.2f} s, Q79 {live['q79_seconds']:.1f} s on CPU). Their outcome is not known yet.",
                 f"刚刚用两个模型给 {live['date']} 的 {live['rows']:,} 只股票排名"
                 f"（基线 {live['baseline_seconds']:.2f} 秒，Q79 在 CPU 上 {live['q79_seconds']:.1f} 秒）。结果尚未揭晓。")
    else:
        rest = T(f"{live['rows']:,} stocks of {live['date']} ranked by the baseline just now. Their outcome is not known yet.",
                 f"刚刚用基线模型给 {live['date']} 的 {live['rows']:,} 只股票排名。结果尚未揭晓。")
    source = live.get("source", "")                   # say so when the round was not downloaded in this run
    lead = (T(f"Live round {live['round']}:", f"实时轮次 {live['round']}：") if source == "downloaded now" else
            T(f"Archived live round {live['round']}:", f"归档的实时轮次 {live['round']}：") if source == "project archive" else
            T(f"Live round {live['round']} (downloaded earlier):", f"实时轮次 {live['round']}（此前下载）："))
    theme.check(page, theme.LEFT + 0.31, 0.95)
    theme.lead_line(page, theme.LEFT + 0.56, 0.95, lead, rest, size=12.4, width=theme.RIGHT - theme.LEFT - 0.8)

    theme.footer(page, stage, source=T("Scoring: numerai_tools (official)", "评分：numerai_tools（官方）"),
                 loop_note=T("This stage looped 100 times: each experiment group changed the model and was scored again",
                             "本阶段循环了 100 次：每组实验都修改模型，然后重新评分"))
    return fig


if __name__ == "__main__":
    run(4, main)
