using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using Microsoft.VisualBasic.FileIO;

internal sealed class HistoryWindow : Window
{
    private static readonly CultureInfo Numbers = CultureInfo.InvariantCulture;

    private static Dictionary<string, string> ReadDay(string file)
    {
        using (var csv = new TextFieldParser(file))
        {
            csv.SetDelimiters(",");
            csv.HasFieldsEnclosedInQuotes = true;
            string[] names = csv.ReadFields();
            string[] fields = csv.ReadFields();
            if (names == null || fields == null || fields.Length != names.Length || !csv.EndOfData)
                throw new InvalidDataException("单日复算文件应包含一行表头和一个日期的完整成绩。");
            var values = new Dictionary<string, string>(StringComparer.Ordinal);
            for (int i = 0; i < names.Length; i++) values.Add(names[i], fields[i]);
            foreach (string name in new[] { "date", "rows", "Baseline", "Q79", "archive_baseline",
                                             "archive_q79", "difference_baseline", "difference_q79" })
                if (!values.ContainsKey(name)) throw new InvalidDataException("复算文件缺少列 " + name);
            return values;
        }
    }

    private static TextBlock Label(string text, double size, bool bold = false)
    {
        return new TextBlock { Text = text, FontSize = size, TextWrapping = TextWrapping.Wrap,
            FontWeight = bold ? FontWeights.SemiBold : FontWeights.Normal,
            VerticalAlignment = VerticalAlignment.Center };
    }

    private static void TableRow(Grid table, string[] values, Brush ink)
    {
        int row = table.RowDefinitions.Count;
        table.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        for (int i = 0; i < values.Length; i++)
        {
            var label = Label(values[i], row == 0 ? 16 : 21, row == 0 || i == 0);
            label.Foreground = row == 0 ? Brushes.White : ink;
            label.TextAlignment = i == 0 ? TextAlignment.Left : TextAlignment.Right;
            var cell = new Border { Child = label, Background = row == 0 ? ink : Brushes.White,
                Padding = new Thickness(10, 9, 10, 9), BorderThickness = new Thickness(0, 0, 0, 1),
                BorderBrush = Brushes.LightGray };
            Grid.SetRow(cell, row);
            Grid.SetColumn(cell, i);
            table.Children.Add(cell);
        }
    }

    public HistoryWindow(string runFolder)
    {
        var day = ReadDay(Path.Combine(runFolder, "02_单日复算", "scores.csv"));
        var ink = new SolidColorBrush(Color.FromRgb(16, 46, 43));
        Title = "本场复算 · 现场与归档对照";
        WindowStartupLocation = WindowStartupLocation.CenterOwner;
        Width = Math.Min(820, SystemParameters.WorkArea.Width);
        Height = Math.Min(390, SystemParameters.WorkArea.Height);
        MinWidth = Math.Min(610, Width);
        FontFamily = new FontFamily("Segoe UI, Microsoft YaHei UI");
        Background = new SolidColorBrush(Color.FromRgb(245, 245, 238));
        Foreground = ink;

        var panel = new StackPanel { Margin = new Thickness(24, 20, 24, 18) };
        panel.Children.Add(Label("现场与归档 CORR 对照", 27, true));
        var context = Label(day["date"] + "  ·  " + int.Parse(day["rows"], Numbers).ToString("N0", Numbers)
            + " 只股票", 18);
        context.Margin = new Thickness(0, 4, 0, 16);
        panel.Children.Add(context);

        var table = new Grid();
        for (int i = 0; i < 4; i++) table.ColumnDefinitions.Add(new ColumnDefinition {
            Width = new GridLength(i == 0 ? 0.82 : 1, GridUnitType.Star) });
        TableRow(table, new[] { "模型", "现场 CORR", "归档 CORR", "差值" }, ink);
        foreach (string model in new[] { "Baseline", "Q79" })
        {
            string key = model.ToLowerInvariant();
            TableRow(table, new[] { model,
                double.Parse(day[model], Numbers).ToString("F8", Numbers),
                double.Parse(day["archive_" + key], Numbers).ToString("F8", Numbers),
                double.Parse(day["difference_" + key], Numbers).ToString("+0.00000000;-0.00000000;0.00000000", Numbers)
            }, ink);
        }
        panel.Children.Add(table);
        var note = Label("差值 = 现场 CORR 减去归档 CORR。负值表示本次重算值稍低。两套模型各自与自己的归档值对照，现场核验采用的绝对容差为 0.00001。", 16);
        note.Margin = new Thickness(0, 14, 0, 0);
        panel.Children.Add(note);
        Content = new ScrollViewer { Content = panel, VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled };
    }
}
