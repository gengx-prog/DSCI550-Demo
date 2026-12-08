using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using System.Windows.Controls.Primitives;
using System.Windows.Media;
using System.Windows.Threading;

internal sealed class DemoWindow : Window
{
    private static readonly string[] Names = { "", "股票排名预测", "历史单日复算", "历史比较与最终结果" };
    private static readonly string[] Headings = { "", "同一天，两套股票排名", "用历史标签检验排名", "三项演示的最终结果" };
    private static readonly string[] Descriptions = {
        "", "用 Baseline 和 Q79 分别对 Round 1399 的股票打分，比较它们的预测百分位。",
        "回到 2023 年 1 月 6 日，用当季权重重新预测，再计算预测与目标标签的相关性。",
        "把现场预测、单日检验与 187 个后期日期的归档成绩放在一起比较。"
    };
    private static readonly string[] Cues = {
        "", "讲解至 03:45，点击进入单日复算。", "讲解至 06:30，点击进入历史比较。",
        "讲解至 10:00，点击结束演示。"
    };
    private static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    private static readonly string Support = Path.Combine(Root, "支持文件");
    private readonly int stage;
    private readonly string requestedRun;
    private readonly ContentControl body = new ContentControl();
    private readonly TextBlock status = new TextBlock();
    private readonly TextBlock cue = new TextBlock();
    private readonly Button primary = new Button();
    private readonly Button inspect = new Button();
    private readonly DispatcherTimer clock = new DispatcherTimer();
    private readonly Stopwatch elapsed = new Stopwatch();
    private Process backend;
    private string runId, folder, errorMessage;
    private int nextStage;
    private bool busy;

    internal DemoWindow(int step, string initialRun)
    {
        stage = step;
        requestedRun = initialRun;
        Title = "演示程序" + stage + " · " + Names[stage] + " | DSCI 550";
        FontFamily = new FontFamily("Segoe UI, Microsoft YaHei UI");
        Foreground = ColorBrush("#102E2B");
        Background = ColorBrush("#F5F5EE");
        UseLayoutRounding = true;
        TextOptions.SetTextFormattingMode(this, TextFormattingMode.Display);
        Rect work = SystemParameters.WorkArea;
        Width = Math.Min(1160, work.Width);
        Height = Math.Min(828, work.Height);
        MinWidth = Math.Min(650, work.Width);
        MinHeight = Math.Min(460, work.Height);
        WindowStartupLocation = WindowStartupLocation.CenterScreen;
        if (work.Width < 1180 || work.Height < 790) WindowState = WindowState.Maximized;
        Content = BuildShell();
        clock.Interval = TimeSpan.FromSeconds(1);
        clock.Tick += delegate { status.Text = "正在计算  ·  " + (int)elapsed.Elapsed.TotalSeconds + " 秒"; };
        ContentRendered += FirstShow;
        Closing += CancelActiveCalculation;
    }

    private static SolidColorBrush ColorBrush(string value)
    {
        var brush = (SolidColorBrush)new BrushConverter().ConvertFromString(value);
        brush.Freeze();
        return brush;
    }

    private static TextBlock Label(string value, double size, string color)
    {
        return new TextBlock { Text = value, FontSize = size, Foreground = ColorBrush(color),
                               VerticalAlignment = VerticalAlignment.Center, TextWrapping = TextWrapping.Wrap };
    }

    private static void StyleButton(Button button, bool filled)
    {
        button.Background = ColorBrush(filled ? "#194C43" : "#FFFFFF");
        button.Foreground = ColorBrush(filled ? "#FFFFFF" : "#194C43");
        button.BorderBrush = ColorBrush(filled ? "#194C43" : "#BBCBC3");
        button.BorderThickness = new Thickness(1);
        button.Padding = new Thickness(16, 9, 16, 9);
        button.FontSize = 16;
        button.FontWeight = FontWeights.SemiBold;
        button.MinHeight = 44;
        button.Cursor = System.Windows.Input.Cursors.Hand;
        var panel = new FrameworkElementFactory(typeof(Border));
        panel.Name = "panel";
        panel.SetValue(Border.CornerRadiusProperty, new CornerRadius(6));
        panel.SetValue(Border.BackgroundProperty, new TemplateBindingExtension(Control.BackgroundProperty));
        panel.SetValue(Border.BorderBrushProperty, new TemplateBindingExtension(Control.BorderBrushProperty));
        panel.SetValue(Border.BorderThicknessProperty, new TemplateBindingExtension(Control.BorderThicknessProperty));
        panel.SetValue(Border.PaddingProperty, new TemplateBindingExtension(Control.PaddingProperty));
        var presenter = new FrameworkElementFactory(typeof(ContentPresenter));
        presenter.SetValue(FrameworkElement.HorizontalAlignmentProperty, HorizontalAlignment.Center);
        presenter.SetValue(FrameworkElement.VerticalAlignmentProperty, VerticalAlignment.Center);
        panel.AppendChild(presenter);
        var template = new ControlTemplate(typeof(Button)) { VisualTree = panel };
        var disabled = new Trigger { Property = UIElement.IsEnabledProperty, Value = false };
        disabled.Setters.Add(new Setter(UIElement.OpacityProperty, .45, "panel"));
        template.Triggers.Add(disabled);
        var hover = new Trigger { Property = UIElement.IsMouseOverProperty, Value = true };
        hover.Setters.Add(new Setter(Border.BackgroundProperty, ColorBrush(filled ? "#116454" : "#EAF2EC"), "panel"));
        template.Triggers.Add(hover);
        button.Template = template;
    }

    private FrameworkElement BuildShell()
    {
        var shell = new DockPanel();
        var top = new DockPanel { Background = ColorBrush("#143C35"), LastChildFill = false };
        top.Children.Add(new TextBlock { Text = "DSCI 550   /   NUMERAI SIGNALS", FontSize = 16,
            FontWeight = FontWeights.SemiBold, Foreground = Brushes.White, Margin = new Thickness(32, 16, 8, 16) });
        var stepCount = Label("现场演示     " + stage + " / 3", 15, "#DEEAE2");
        stepCount.Margin = new Thickness(8, 8, 32, 8);
        DockPanel.SetDock(stepCount, Dock.Right); top.Children.Add(stepCount);
        DockPanel.SetDock(top, Dock.Top); shell.Children.Add(top);

        var footer = new Border { BorderBrush = ColorBrush("#C9D4CB"), BorderThickness = new Thickness(0,1,0,0),
                                  Background = ColorBrush("#FFFFFF"), Padding = new Thickness(24,10,24,10) };
        var actions = new DockPanel();
        var buttons = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
        StyleButton(inspect, false); inspect.Visibility = Visibility.Collapsed;
        inspect.Margin = new Thickness(0,0,9,0);
        inspect.Click += InspectClick;
        StyleButton(primary, true);
        primary.IsEnabled = false;
        primary.Content = stage == 3 ? "结束演示" : "运行演示程序 " + (stage + 1) + "  →";
        primary.Click += PrimaryClick;
        AutomationProperties.SetAutomationId(primary, "PrimaryAction");
        AutomationProperties.SetAutomationId(inspect, "InspectResult");
        buttons.Children.Add(inspect); buttons.Children.Add(primary);
        DockPanel.SetDock(buttons, Dock.Right); actions.Children.Add(buttons);
        var info = new StackPanel { VerticalAlignment = VerticalAlignment.Center, Margin = new Thickness(0,0,12,0) };
        status.FontSize = 15; status.FontWeight = FontWeights.SemiBold; status.TextWrapping = TextWrapping.Wrap;
        status.Text = "正在准备计算";
        AutomationProperties.SetAutomationId(status, "StatusText");
        cue.FontSize = 13; cue.Foreground = ColorBrush("#50675D"); cue.TextWrapping = TextWrapping.Wrap;
        cue.Text = Cues[stage]; cue.Margin = new Thickness(0,2,0,0);
        info.Children.Add(status); info.Children.Add(cue); actions.Children.Add(info); footer.Child = actions;
        DockPanel.SetDock(footer, Dock.Bottom); shell.Children.Add(footer);

        var content = new StackPanel { Margin = new Thickness(32,21,32,24) };
        var indicator = new UniformGrid { Rows=1, Columns=3, Margin=new Thickness(0,0,0,19) };
        for (int i = 1; i <= 3; i++)
        {
            bool selected = i == stage;
            var tab = new Border { BorderThickness = new Thickness(0,0,0,selected ? 3 : 1),
                BorderBrush = ColorBrush(selected ? "#206450" : "#C2CBC3"), Padding = new Thickness(0,3,0,9),
                Margin = new Thickness(0,0,i == 3 ? 0 : 7,0) };
            var text = Label("0" + i + "   " + Names[i], 15, selected ? "#174F40" : "#5D6D62");
            text.FontWeight = selected ? FontWeights.Bold : FontWeights.Normal;
            tab.Child = text; indicator.Children.Add(tab);
        }
        content.Children.Add(indicator);
        var heading = Label(Headings[stage], 34, "#102E2B"); heading.FontWeight = FontWeights.Bold;
        content.Children.Add(heading);
        var description = Label(Descriptions[stage], 17, "#435C50"); description.Margin = new Thickness(0,5,0,20);
        content.Children.Add(description);
        body.HorizontalContentAlignment = HorizontalAlignment.Stretch;
        body.Content = StageView.Loading(stage);
        content.Children.Add(body);
        shell.Children.Add(new ScrollViewer { Content = content, VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
                                              HorizontalScrollBarVisibility = ScrollBarVisibility.Disabled });
        return shell;
    }

    private void FirstShow(object sender, EventArgs e)
    {
        ContentRendered -= FirstShow;
        Compute();
    }

    private static string Quote(string path) { return "\"" + path + "\""; }

    private async Task<Dictionary<string, object>> RunBackend()
    {
        string executable = Path.Combine(Support, "runtime", "python.exe");
        string script = Path.Combine(Support, "present.py");
        string arguments = "-X utf8 -B -u " + Quote(script) + " " + stage + " --gui";
        if (!String.IsNullOrEmpty(requestedRun))
            arguments += " --run-id " + Quote(requestedRun);
        var start = new ProcessStartInfo(executable, arguments) {
            WorkingDirectory = Support, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8 };
        using (var process = Process.Start(start))
        {
            backend = process;
            Task<string> standard = process.StandardOutput.ReadToEndAsync();
            Task<string> errors = process.StandardError.ReadToEndAsync();
            await Task.WhenAll(standard, errors);
            process.WaitForExit();
            backend = null;
            string prefix = process.ExitCode == 0 ? "GUI_RESULT " : "GUI_ERROR ";
            foreach (string line in (standard.Result + "\n" + errors.Result).Split('\n'))
            {
                if (!line.StartsWith(prefix, StringComparison.Ordinal)) continue;
                var json = new JavaScriptSerializer();
                var payload = json.Deserialize<Dictionary<string, object>>(line.Substring(prefix.Length));
                if (process.ExitCode != 0)
                {
                    nextStage = Convert.ToInt32(payload["next_stage"]);
                    throw new InvalidOperationException(Convert.ToString(payload["message"]));
                }
                return payload;
            }
            throw new InvalidOperationException("未收到完整的本次计算结果。请检查“支持文件”目录，然后重试。"
                + (String.IsNullOrWhiteSpace(errors.Result) ? "" : "\n" + errors.Result.Trim()));
        }
    }

    private async void Compute()
    {
        if (busy) return;
        busy = true; nextStage = 0; errorMessage = null;
        primary.IsEnabled = false; inspect.Visibility = Visibility.Collapsed; cue.Text = Cues[stage];
        body.Content = StageView.Loading(stage);
        status.Text = "正在计算"; elapsed.Restart(); clock.Start();
        try
        {
            Dictionary<string, object> result = await RunBackend();
            if (Convert.ToInt32(result["stage"]) != stage) throw new InvalidOperationException("返回的程序编号与当前窗口不符。");
            runId = (string)result["run_id"]; folder = (string)result["folder"];
            var data = (Dictionary<string, object>)result["data"];
            body.Content = StageView.Results(stage, data);
            status.Text = (stage == 3 ? "三项全部完成" : "本步计算完成") + "  ·  " +
                elapsed.Elapsed.TotalSeconds.ToString("0.0", CultureInfo.InvariantCulture) + " 秒";
            inspect.Content = stage == 1 ? "查看全部股票" : stage == 2 ? "查看复算明细" : "打开完整报告";
            inspect.Visibility = Visibility.Visible;
            nextStage = stage == 3 ? 0 : stage + 1;
            primary.Content = stage == 3 ? "结束演示" : "运行演示程序 " + nextStage + "  →";
        }
        catch (Exception ex)
        {
            errorMessage = ex.Message;
            var panel = new StackPanel { Margin = new Thickness(12,18,12,18) };
            panel.Children.Add(Label("这一步尚未完成", 24, "#8D462E"));
            var reason = Label(errorMessage, 17, "#354E42"); reason.Margin = new Thickness(0,8,0,0);
            panel.Children.Add(reason); body.Content = panel;
            status.Text = "等待操作";
            cue.Text = nextStage > 0 ? "请先完成前面的程序。" : "可在检查文件后重试。";
            primary.Content = nextStage > 0 ? "打开演示程序 " + nextStage : "重试本步";
        }
        finally { clock.Stop(); elapsed.Stop(); busy = false; primary.IsEnabled = true; }
    }

    private void PrimaryClick(object sender, RoutedEventArgs args)
    {
        if (busy) return;
        if (nextStage == 0)
        {
            if (errorMessage != null) Compute(); else Close();
            return;
        }
        string next = Path.Combine(Root, "演示程序" + nextStage + " - " + Names[nextStage] + ".exe");
        string id = errorMessage == null ? runId : requestedRun;
        string arguments = nextStage == 1 || String.IsNullOrEmpty(id) ? "" : "--run-id " + Quote(id);
        try
        {
            Process.Start(new ProcessStartInfo(next, arguments) { UseShellExecute = false, WorkingDirectory = Root });
            Close();
        }
        catch (Exception ex) { MessageBox.Show(this, ex.Message, "无法打开下一步"); }
    }

    private void InspectClick(object sender, RoutedEventArgs args)
    {
        try
        {
            if (stage == 1) new RankingsWindow(folder) { Owner = this }.ShowDialog();
            else if (stage == 2) new HistoryWindow(folder) { Owner = this }.ShowDialog();
            else Process.Start(new ProcessStartInfo(Path.Combine(folder, "最终结果.html")) { UseShellExecute = true });
        }
        catch (Exception ex) { MessageBox.Show(this, ex.Message, "无法打开结果"); }
    }

    private void CancelActiveCalculation(object sender, CancelEventArgs args)
    {
        if (backend == null) return;
        try
        {
            if (backend.HasExited) return;
            // The worker owns its model subprocess. End both when the operator closes a running stage.
            var stop = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "taskkill.exe"),
                "/PID " + backend.Id + " /T /F") { UseShellExecute = false, CreateNoWindow = true };
            using (var termination = Process.Start(stop)) termination.WaitForExit(2500);
        }
        catch (InvalidOperationException) { } // The worker may have finished since the last UI refresh.
        catch (Win32Exception) { } // Windows can already be shutting down the session.
    }

    [STAThread]
    public static void Main(string[] args)
    {
#if STAGE2
        const int step = 2;
#elif STAGE3
        const int step = 3;
#else
        const int step = 1;
#endif
        string id = null;
        if (args.Length != 0)
        {
            if (args.Length != 2 || args[0] != "--run-id" ||
                !System.Text.RegularExpressions.Regex.IsMatch(args[1], @"\A[0-9_\-]{1,64}\z"))
            { MessageBox.Show("场次号无效。请从演示程序1开始。"); return; }
            id = args[1];
        }
        var app = new Application();
        app.Run(new DemoWindow(step, id));
    }
}
