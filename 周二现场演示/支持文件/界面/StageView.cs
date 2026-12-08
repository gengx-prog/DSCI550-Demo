using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;

public static class StageView
{
    private static readonly Brush Ink = ColorBrush("#102E2B");
    private static readonly Brush Muted = ColorBrush("#435C56");
    private static readonly Brush Copper = ColorBrush("#A94E30");
    private static readonly Brush Stroke = ColorBrush("#D3DBD1");
    private static readonly Brush Track = ColorBrush("#E4E8DE");
    private static readonly Brush Paper = ColorBrush("#FEFEF9");
    private static readonly Brush OnDark = ColorBrush("#DAE8DA");
    private static readonly FontFamily Face = new FontFamily("Segoe UI, Microsoft YaHei UI");
    private static readonly CultureInfo Numbers = CultureInfo.InvariantCulture;

    private static SolidColorBrush ColorBrush(string hex)
    {
        var brush = new SolidColorBrush((Color)ColorConverter.ConvertFromString(hex));
        brush.Freeze();
        return brush;
    }

    private static TextBlock Text(string value, double size, Brush foreground, bool bold = false)
    {
        return new TextBlock {
            Text = value, FontFamily = Face, FontSize = size, Foreground = foreground,
            FontWeight = bold ? FontWeights.SemiBold : FontWeights.Normal,
            TextWrapping = TextWrapping.Wrap, VerticalAlignment = VerticalAlignment.Center
        };
    }

    private static Border Card(UIElement body, bool dark = false)
    {
        return new Border {
            Child = body, Padding = new Thickness(18, 14, 18, 15), CornerRadius = new CornerRadius(8),
            Background = dark ? Ink : Paper, BorderBrush = dark ? Ink : Stroke, BorderThickness = new Thickness(1)
        };
    }

    private static string Field(IDictionary<string, object> data, string key)
    {
        return Convert.ToString(data[key], Numbers);
    }

    private static double Number(IDictionary<string, object> data, string key)
    {
        return Convert.ToDouble(data[key], Numbers);
    }

    private static string Count(IDictionary<string, object> data, string key)
    {
        return Convert.ToInt32(data[key], Numbers).ToString("N0", Numbers);
    }

    private static string Corr(double value, int digits)
    {
        var format = "0." + new string('0', digits);
        return value.ToString("+" + format + ";-" + format + ";" + format, Numbers);
    }

    // Star columns keep every data card aligned as the projection window changes size.
    private static Grid Columns(params double[] widths)
    {
        var grid = new Grid();
        foreach (double width in widths)
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(width, GridUnitType.Star) });
        return grid;
    }

    private static void InColumn(Grid grid, FrameworkElement child, int column)
    {
        Grid.SetColumn(child, column);
        grid.Children.Add(child);
    }

    public static FrameworkElement Loading(int step)
    {
        string action;
        string detail;
        switch (step)
        {
            case 1:
                action = "正在为同一批股票计算两套排名";
                detail = "载入模型，按股票标识对齐两份预测，然后核对预测百分位。";
                break;
            case 2:
                action = "正在重新计算单日 CORR";
                detail = "载入当季权重，给当天的股票打分，再与同日的目标标签计算相关性。";
                break;
            case 3:
                action = "正在按日期汇总历史成绩";
                detail = "对齐两份逐日记录，比较各自的平均 CORR 并统计 Q79 领先的日期。";
                break;
            default: throw new ArgumentOutOfRangeException("step");
        }
        var stack = new StackPanel { Margin = new Thickness(8, 11, 8, 12) };
        stack.Children.Add(Text(action, 26, Ink, true));
        var note = Text(detail, 17, Muted);
        note.Margin = new Thickness(0, 8, 0, 21);
        stack.Children.Add(note);
        var progress = new ProgressBar {
            Height = 6, IsIndeterminate = true, Foreground = Copper,
            Background = Track, BorderThickness = new Thickness(0)
        };
        AutomationProperties.SetName(progress, action);
        stack.Children.Add(progress);
        return Card(stack);
    }

    public static FrameworkElement Results(int step, Dictionary<string, object> data)
    {
        if (data == null) throw new ArgumentNullException("data");
        switch (step)
        {
            case 1: return StockRankings(data);
            case 2: return Recalculation(data);
            case 3: return Summary(data);
            default: throw new ArgumentOutOfRangeException("step");
        }
    }

    private static ControlTemplate TickerTemplate()
    {
        var frame = new FrameworkElementFactory(typeof(Border));
        frame.SetValue(Border.CornerRadiusProperty, new CornerRadius(5));
        frame.SetValue(Border.PaddingProperty, new Thickness(13, 5, 13, 6));
        frame.SetValue(Border.BackgroundProperty, new TemplateBindingExtension(Control.BackgroundProperty));
        frame.SetValue(Border.BorderBrushProperty, new TemplateBindingExtension(Control.BorderBrushProperty));
        frame.SetValue(Border.BorderThicknessProperty, new Thickness(1));
        var label = new FrameworkElementFactory(typeof(ContentPresenter));
        label.SetValue(FrameworkElement.HorizontalAlignmentProperty, HorizontalAlignment.Center);
        label.SetValue(FrameworkElement.VerticalAlignmentProperty, VerticalAlignment.Center);
        frame.AppendChild(label);
        var template = new ControlTemplate(typeof(RadioButton)) { VisualTree = frame };
        var hover = new Trigger { Property = UIElement.IsMouseOverProperty, Value = true };
        hover.Setters.Add(new Setter(Control.BorderBrushProperty, Copper));
        template.Triggers.Add(hover);
        var selected = new Trigger { Property = ToggleButton.IsCheckedProperty, Value = true };
        selected.Setters.Add(new Setter(Control.BackgroundProperty, Ink));
        selected.Setters.Add(new Setter(Control.ForegroundProperty, Paper));
        selected.Setters.Add(new Setter(Control.BorderBrushProperty, Ink));
        template.Triggers.Add(selected);
        return template;
    }

    private static FrameworkElement StockRankings(Dictionary<string, object> data)
    {
        var layout = new StackPanel();
        var chooser = new WrapPanel { Margin = new Thickness(0, 0, 0, 5) };
        var prompt = Text("选择股票", 16, Muted, true);
        prompt.Margin = new Thickness(0, 0, 13, 6);
        chooser.Children.Add(prompt);
        layout.Children.Add(chooser);

        var plot = new ContentControl { HorizontalContentAlignment = HorizontalAlignment.Stretch };
        layout.Children.Add(plot);
        var template = TickerTemplate();
        var style = new Style(typeof(RadioButton));
        style.Setters.Add(new Setter(Control.BackgroundProperty, Paper));
        style.Setters.Add(new Setter(Control.ForegroundProperty, Ink));
        style.Setters.Add(new Setter(Control.BorderBrushProperty, Stroke));
        var group = "stocks" + Guid.NewGuid().ToString("N");
        RadioButton first = null;
        foreach (var item in (IEnumerable)data["samples"])
        {
            var stock = (IDictionary<string, object>)item;
            var option = new RadioButton {
                GroupName = group, Content = Field(stock, "ticker"), FontFamily = Face,
                FontSize = 16, FontWeight = FontWeights.SemiBold, Style = style, Template = template,
                Margin = new Thickness(0, 0, 7, 6), MinHeight = 34,
                Cursor = System.Windows.Input.Cursors.Hand
            };
            option.Checked += delegate { plot.Content = StockChart(stock, data); };
            chooser.Children.Add(option);
            if (first == null) first = option;
        }
        if (first == null)
            plot.Content = Card(Text("本次结果没有可展示的股票样例。", 18, Muted));
        else
            first.IsChecked = true;
        return layout;
    }

    private static FrameworkElement StockChart(IDictionary<string, object> stock, Dictionary<string, object> data)
    {
        var stack = new StackPanel();
        var top = Columns(0.9, 1.5);
        InColumn(top, Text(Field(stock, "ticker"), 29, Ink, true), 0);
        var universe = Text(Field(data, "live_date") + "  ·  " + Count(data, "live_rows") + " 只股票", 16, Muted);
        universe.TextAlignment = TextAlignment.Right;
        InColumn(top, universe, 1);
        stack.Children.Add(top);
        double baseline = Number(stock, "baseline");
        double q79 = Number(stock, "q79");
        stack.Children.Add(RankBar("Baseline", baseline, Ink));
        stack.Children.Add(RankBar("Q79", q79, Copper));
        var note = Text("百分位越大，该股票在当日榜单中越靠前。两套排名相差 " +
            (Math.Abs(q79 - baseline) * 100).ToString("F2", Numbers) + " 个百分点。", 16, Muted);
        note.Margin = new Thickness(0, 14, 0, 0);
        stack.Children.Add(note);
        return Card(stack);
    }

    private static Grid RankBar(string model, double percentile, Brush fill)
    {
        var row = new Grid { Margin = new Thickness(0, 13, 0, 0) };
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(99) });
        row.ColumnDefinitions.Add(new ColumnDefinition());
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(114) });
        InColumn(row, Text(model, 19, fill, true), 0);
        var bar = Columns(percentile, 1 - percentile);
        bar.Height = 15;
        bar.VerticalAlignment = VerticalAlignment.Center;
        bar.Children.Add(new Border { Background = fill, CornerRadius = new CornerRadius(3) });
        var track = new Grid { VerticalAlignment = VerticalAlignment.Center };
        track.Children.Add(new Border { Height = 15, Background = Track, CornerRadius = new CornerRadius(3) });
        track.Children.Add(bar);
        InColumn(row, track, 1);
        var value = Text((percentile * 100).ToString("F2", Numbers) + "%", 26, fill, true);
        value.TextAlignment = TextAlignment.Right;
        InColumn(row, value, 2);
        return row;
    }

    private static Border Metric(string label, string value, Brush color)
    {
        var stack = new StackPanel();
        stack.Children.Add(Text(label, 16, Muted, true));
        var number = Text(value, 31, color, true);
        number.Margin = new Thickness(0, 5, 0, 0);
        stack.Children.Add(number);
        return Card(stack);
    }

    private static FrameworkElement Recalculation(Dictionary<string, object> data)
    {
        double baseline = Number(data, "history_baseline");
        double q79 = Number(data, "history_q79");
        var layout = new StackPanel();
        layout.Children.Add(Text(Field(data, "history_date") + "  ·  " + Count(data, "history_rows") +
            " 只股票  ·  当季权重与同日目标标签", 18, Muted));
        var row = Columns(1, 1, 1);
        row.Margin = new Thickness(0, 12, 0, 12);
        var b = Metric("Baseline 的 CORR", Corr(baseline, 6), Ink);
        b.Margin = new Thickness(0, 0, 7, 0);
        InColumn(row, b, 0);
        var q = Metric("Q79 的 CORR", Corr(q79, 6), Copper);
        q.Margin = new Thickness(0, 0, 7, 0);
        InColumn(row, q, 1);
        InColumn(row, Metric("差值  ·  Q79 减 Baseline", Corr(q79 - baseline, 6), Ink), 2);
        layout.Children.Add(row);
        var explanation = new StackPanel();
        string finding = q79 > baseline ? "Q79 的当日 CORR 更高。" :
            q79 < baseline ? "Baseline 的当日 CORR 更高。" : "两套模型的当日 CORR 相同。";
        explanation.Children.Add(Text(finding, 23, Paper, true));
        var note = Text("CORR 衡量当天预测与目标标签的相关性。正值表示整体同向，负值表示整体反向。", 17, OnDark);
        note.Margin = new Thickness(0, 5, 0, 0);
        explanation.Children.Add(note);
        layout.Children.Add(Card(explanation, true));
        return layout;
    }

    private static StackPanel SummaryMetric(string name, string value, string detail)
    {
        var stack = new StackPanel();
        stack.Children.Add(Text(name, 16, OnDark));
        stack.Children.Add(Text(value, 40, Paper, true));
        stack.Children.Add(Text(detail, 15, OnDark));
        return stack;
    }

    private static Border SummaryDetail(string heading, string context, string lines)
    {
        var stack = new StackPanel();
        stack.Children.Add(Text(heading, 19, Ink, true));
        var note = Text(context, 15, Muted);
        note.Margin = new Thickness(0, 3, 0, 5);
        stack.Children.Add(note);
        stack.Children.Add(Text(lines, 17, Ink));
        return Card(stack);
    }

    private static FrameworkElement Summary(Dictionary<string, object> data)
    {
        var layout = new StackPanel();
        double baseline = Number(data, "holdout_baseline");
        double q79 = Number(data, "holdout_q79");
        string dates = Count(data, "holdout_dates");
        var metrics = Columns(1.04, 1);
        var avg = SummaryMetric("后期平均 CORR 差值  ·  Q79 减 Baseline", Corr(q79 - baseline, 5),
            "Baseline " + Corr(baseline, 5) + "    /    Q79 " + Corr(q79, 5));
        avg.Margin = new Thickness(0, 0, 16, 0);
        InColumn(metrics, avg, 0);
        var wins = SummaryMetric("Q79 的 CORR 高于 Baseline", Count(data, "higher") + " / " + dates + " 天",
            "逐日归档成绩，每个日期等权");
        InColumn(metrics, wins, 1);
        layout.Children.Add(Card(metrics, true));

        var details = Columns(1, 1, 1);
        details.Margin = new Thickness(0, 12, 0, 0);
        var live = SummaryDetail("现场预测", Field(data, "live_date"),
            Count(data, "live_rows") + " 只股票\n两份排名已按股票对齐");
        live.Margin = new Thickness(0, 0, 7, 0);
        InColumn(details, live, 0);
        var replay = SummaryDetail("单日现场复算", Field(data, "history_date") + " · CORR",
            "Baseline  " + Corr(Number(data, "history_baseline"), 5) + "\nQ79  " + Corr(Number(data, "history_q79"), 5));
        replay.Margin = new Thickness(0, 0, 7, 0);
        InColumn(details, replay, 1);
        InColumn(details, SummaryDetail("后期归档反例", Field(data, "counter_date") + " · CORR",
            "Baseline  " + Corr(Number(data, "counter_baseline"), 5) + "\nQ79  " + Corr(Number(data, "counter_q79"), 5)), 2);
        layout.Children.Add(details);
        return layout;
    }
}
