"""Build the standalone results page for the offline Numerai demonstration."""

from html import escape
from urllib.parse import quote


_STYLE = """
:root {
  color-scheme: light;
  --ink: #142e31;
  --muted: #415c60;
  --line: #ccd8d6;
  --green: #126654;
  --blue: #375f88;
  --paper: #f6f8f5;
}
* { box-sizing: border-box; }
html { scroll-padding-top: 1rem; }
body {
  margin: 0; color: var(--ink); background: var(--paper);
  font: 1.12rem/1.65 "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
  font-variant-numeric: tabular-nums;
}
main, .masthead { width: min(100% - 3.5rem, 80rem); margin: auto; }
.masthead {
  display: flex; align-items: center; justify-content: space-between;
  gap: .75rem 2rem; padding: 1.2rem 0; border-bottom: 1px solid var(--line);
}
.masthead strong { font-size: 1.18rem; }
nav, .links { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem 1.35rem; }
a { color: var(--green); text-underline-offset: .24em; }
a:hover { color: #093f38; text-decoration-thickness: 2px; }
a:focus-visible { outline: 3px solid #bd5d13; outline-offset: 4px; }
nav a { font-size: 1rem; }
h1, h2, h3, p, dl, dd { margin: 0; }
h1, h2, h3 { line-height: 1.27; }
h1 { font-size: clamp(2.2rem, 4.6vw, 4.3rem); letter-spacing: -.035em; }
h2 { font-size: clamp(1.75rem, 3.05vw, 2.55rem); }
h3 { font-size: 1.38rem; overflow-wrap: anywhere; }
section { margin-top: 3.05rem; }
.run { margin-bottom: .55rem; color: var(--muted); overflow-wrap: anywhere; }
.section-note { color: var(--muted); margin-top: .55rem; max-width: 70ch; }
.headline {
  display: grid; grid-template-columns: 1.12fr 1fr;
  margin-top: 1.35rem; background: #123f40; color: #fff; border-radius: .7rem;
}
.headline > div { padding: clamp(1.2rem, 3vw, 2.3rem); }
.headline > div + div { border-left: 1px solid #4b706c; }
.headline dt { color: #e5efed; font-size: clamp(1.07rem, 1.65vw, 1.4rem); }
.big {
  display: block; font-weight: 670; letter-spacing: -.05em; line-height: 1.12;
  margin: .33rem 0 .55rem; font-size: clamp(2.35rem, 6.8vw, 5.65rem);
}
.denom { font-size: .49em; letter-spacing: -.02em; color: #deebe9; }
.headline .detail { color: #e5efed; }
.samples {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 18rem), 1fr));
  gap: 1rem; margin-top: 1.1rem;
}
.sample, .day {
  background: white; border: 1px solid var(--line); border-radius: .6rem;
  padding: clamp(1.1rem, 2vw, 1.65rem);
}
.sample h3 { font: 650 1.55rem/1.3 Consolas, "Segoe UI", monospace; }
.sample dl { margin-top: .85rem; }
.ranking + .ranking { margin-top: .72rem; }
.ranking {
  display: grid; grid-template-columns: 1fr auto; align-items: baseline; gap: .18rem .75rem;
}
.ranking dt { color: var(--muted); }
.ranking dd { font-size: 1.4rem; font-weight: 650; }
.track {
  display: block; height: .52rem; grid-column: 1/-1;
  background: #e3eae7; border-radius: 1rem; overflow: hidden;
}
.fill { display: block; height: 100%; background: var(--blue); border-radius: inherit; }
.q79 .fill { background: var(--green); }
.days { display: grid; grid-template-columns: 1fr 1fr; margin-top: 1.1rem; gap: 1rem; }
.day .context { color: var(--muted); margin: .35rem 0 .9rem; }
.day dl { display: grid; grid-template-columns: 1fr 1fr; gap: .75rem; }
.day dt { color: var(--muted); }
.day dd { font-size: clamp(1.55rem, 3.1vw, 2.5rem); font-weight: 650; line-height: 1.25; }
.files { padding: 1.55rem 0 3rem; border-top: 1px solid var(--line); margin-top: 2.7rem; }
.files h2 { font-size: 1.45rem; margin-bottom: .65rem; }
@media (max-width: 48rem) {
  main, .masthead { width: min(100% - 2rem, 80rem); }
  .masthead { align-items: flex-start; flex-direction: column; }
  section { margin-top: 2rem; }
  .headline, .days { grid-template-columns: 1fr; }
  .headline > div + div { border-left: 0; border-top: 1px solid #4b706c; }
}
@media print {
  body { background: white; font-size: 10pt; }
  main, .masthead { width: 100%; }
  nav { display: none; }
  section { margin-top: 1.2rem; }
  .headline, .sample, .day { break-inside: avoid; }
  .headline { background: white; color: #142e31; border: 1px solid #82958f; }
  .headline dt, .headline .detail, .headline .denom { color: #142e31; }
}
"""


def _sample_card(sample):
    rows = []
    for key, label in (("baseline", "Baseline"), ("q79", "Q79")):
        percentage = f"{sample[key]:.2%}"
        rows.append(f"""
        <div class="ranking {key}"><dt>{label}</dt><dd>{percentage}</dd>
          <dd class="track" aria-hidden="true"><span class="fill" style="width:{percentage}"></span></dd>
        </div>""")
    return f'<article class="sample"><h3>{escape(str(sample["ticker"]))}</h3><dl>{"".join(rows)}</dl></article>'


def _day_card(title, context, baseline, q79):
    return f"""
    <article class="day"><h3>{title}</h3><p class="context">{context}</p>
      <dl><div><dt>Baseline</dt><dd>{baseline:+.5f}</dd></div>
          <div><dt>Q79</dt><dd>{q79:+.5f}</dd></div></dl>
    </article>"""


def render_result(data, links):
    """Render validated run results and links relative to the saved HTML file."""
    dates = data["holdout_dates"]
    higher = data["higher"]
    difference = data["holdout_q79"] - data["holdout_baseline"]
    cards = "".join(_sample_card(sample) for sample in data["samples"])
    history = _day_card(
        "现场复算",
        f'{escape(str(data["history_date"]))} · {data["history_rows"]:,} 只股票 · 使用当季权重和历史标签',
        data["history_baseline"],
        data["history_q79"],
    )
    counter = _day_card(
        "归档反例",
        f'{escape(str(data["counter_date"]))} · 取自同一组后期日期的逐日成绩表',
        data["counter_baseline"],
        data["counter_q79"],
    )
    file_links = []
    for key, label in (
        ("baseline_csv", "Baseline 预测 CSV"),
        ("q79_csv", "Q79 预测 CSV"),
        ("history_csv", "单日复算 CSV"),
        ("scores_txt", "历史汇总 TXT"),
    ):
        relative_path = str(links[key]).replace("\\", "/")
        href = quote(relative_path, safe="/%")
        file_links.append(f'<a href="{escape(href, quote=True)}">{label}</a>')

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>现场测试结果 · Numerai Signals</title><style>{_STYLE}</style></head>
<body>
  <header class="masthead"><strong>Numerai Signals · 股票排名现场测试</strong>
    <nav aria-label="结果导航"><a href="#history">历史汇总</a><a href="#rank">预测排名</a>
      <a href="#days">单日对照</a><a href="#files">原始文件</a></nav>
  </header>
  <main>
    <section id="history" aria-labelledby="history-title">
      <p class="run">{escape(str(data["run_label"]))}</p>
      <h1 id="history-title">{dates:,} 个后期日期的排名表现</h1>
      <p class="section-note">从归档成绩表取出两套模型各日的 CORR，每个日期等权，得到以下历史均值。</p>
      <dl class="headline">
        <div><dt>平均 CORR 差值 · Q79 减 Baseline</dt>
          <dd><span class="big">{difference:+.5f}</span>
          <span class="detail">Baseline {data["holdout_baseline"]:.5f}　/　Q79 {data["holdout_q79"]:.5f}</span></dd></div>
        <div><dt>Q79 的 CORR 高于 Baseline 的天数</dt>
          <dd><span class="big">{higher:,} <span class="denom">/ {dates:,} 天</span></span>
          <span class="detail">占后期日期的 {higher / dates:.1%}</span></dd></div>
      </dl>
    </section>
    <section id="rank" aria-labelledby="rank-title"><h2 id="rank-title">同一只股票，两套模型怎么排？</h2>
      <p class="section-note">现场预测 · {escape(str(data["live_date"]))} 的归档输入，共 {data["live_rows"]:,} 只股票。
      每条横线代表当天的完整排名范围，百分位越大，模型把这只股票排得越靠前。</p>
      <div class="samples">{cards}</div>
    </section>
    <section id="days" aria-labelledby="days-title"><h2 id="days-title">看两个日期的 CORR</h2>
      <p class="section-note">CORR 衡量同日预测与目标标签的相关性。正值表示两者整体同向，负值表示整体反向。
      评价新一轮的预测，需要等该轮股票的目标标签成熟。</p>
      <div class="days">{history}{counter}</div>
    </section>
    <section id="files" class="files" aria-labelledby="files-title"><h2 id="files-title">打开原始结果</h2>
      <div class="links">{"".join(file_links)}</div>
    </section>
  </main>
</body></html>"""
