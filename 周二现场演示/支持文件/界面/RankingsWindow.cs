using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Media;
using Microsoft.VisualBasic.FileIO;

internal sealed class RankingsWindow : Window
{
    private sealed class Ranking
    {
        public string Ticker { get; set; }
        public double Baseline { get; set; }
        public double Q79 { get; set; }
        public double Shift { get { return (Q79 - Baseline) * 100; } }
    }

    private static Dictionary<string, double> ReadPredictions(string file)
    {
        var results = new Dictionary<string, double>(StringComparer.Ordinal);
        using (var parser = new TextFieldParser(file))
        {
            parser.SetDelimiters(",");
            parser.HasFieldsEnclosedInQuotes = true;
            string[] header = parser.ReadFields();
            if (header == null || header.Length != 2 || header[0] != "numerai_ticker" || header[1] != "prediction")
                throw new InvalidDataException("股票预测文件的列名不符。");
            while (!parser.EndOfData)
            {
                string[] fields = parser.ReadFields();
                results.Add(fields[0], double.Parse(fields[1], CultureInfo.InvariantCulture));
            }
        }
        return results;
    }

    private static DataGridTextColumn Column(string title, string member, string format)
    {
        var binding = new Binding(member) { ConverterCulture = CultureInfo.InvariantCulture };
        if (format != null) binding.StringFormat = format;
        return new DataGridTextColumn { Header = title, Binding = binding,
            Width = new DataGridLength(1, DataGridLengthUnitType.Star) };
    }

    public RankingsWindow(string folder)
    {
        Title = "本场预测 · 全部股票";
        FontFamily = new FontFamily("Segoe UI, Microsoft YaHei UI"); FontSize = 16;
        Width = Math.Min(850, SystemParameters.WorkArea.Width);
        Height = Math.Min(600, SystemParameters.WorkArea.Height);
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        var baseScores = ReadPredictions(Path.Combine(folder, "01_股票排名", "baseline.csv"));
        var qScores = ReadPredictions(Path.Combine(folder, "01_股票排名", "q79.csv"));
        var stocks = new List<Ranking>(baseScores.Count);
        foreach (var pair in baseScores)
            stocks.Add(new Ranking { Ticker = pair.Key, Baseline = pair.Value, Q79 = qScores[pair.Key] });
        stocks.Sort((l, r) => String.CompareOrdinal(l.Ticker, r.Ticker));
        var root = new DockPanel { Margin = new Thickness(22) };
        var heading = new StackPanel { Margin = new Thickness(0,0,0,12) };
        heading.Children.Add(new TextBlock { Text = "搜索股票代码", FontSize = 24, FontWeight = FontWeights.Bold });
        var filter = new TextBox { Margin = new Thickness(0,8,0,6), Padding = new Thickness(8,5,8,5) };
        System.Windows.Automation.AutomationProperties.SetName(filter, "搜索股票代码");
        var count = new TextBlock { FontSize = 14 };
        heading.Children.Add(filter); heading.Children.Add(count);
        DockPanel.SetDock(heading, Dock.Top); root.Children.Add(heading);
        var view = new ListCollectionView(stocks);
        var grid = new DataGrid { AutoGenerateColumns = false, IsReadOnly = true, CanUserAddRows = false,
            CanUserReorderColumns = false, HeadersVisibility = DataGridHeadersVisibility.Column,
            GridLinesVisibility = DataGridGridLinesVisibility.Horizontal, RowHeaderWidth = 0,
            RowHeight = 33, ColumnHeaderHeight = 36, ItemsSource = view, EnableRowVirtualization = true };
        grid.Columns.Add(Column("股票代码", "Ticker", null));
        grid.Columns.Add(Column("Baseline 百分位", "Baseline", "{0:P2}"));
        grid.Columns.Add(Column("Q79 百分位", "Q79", "{0:P2}"));
        grid.Columns.Add(Column("差值（百分点）", "Shift", "{0:+0.00;-0.00;0.00}"));
        var note = new TextBlock { Text = "差值按 Q79 减 Baseline 计算。点击列名可按该列排序。",
                                   FontSize = 13, Margin = new Thickness(0,8,0,0) };
        DockPanel.SetDock(note, Dock.Bottom); root.Children.Add(note);
        root.Children.Add(grid); Content = root;
        Action update = delegate {
            string search = filter.Text.Trim();
            view.Filter = String.IsNullOrEmpty(search) ? (Predicate<object>)null :
                item => ((Ranking)item).Ticker.IndexOf(search, StringComparison.OrdinalIgnoreCase) >= 0;
            count.Text = String.Format("显示 {0:N0} / {1:N0} 只股票", view.Count, stocks.Count);
        };
        filter.TextChanged += delegate { update(); };
        Loaded += delegate { filter.Focus(); };
        update();
    }
}
