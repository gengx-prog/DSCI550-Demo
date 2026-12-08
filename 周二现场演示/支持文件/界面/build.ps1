$ErrorActionPreference = 'Stop'
$fx = [Runtime.InteropServices.RuntimeEnvironment]::GetRuntimeDirectory()
$compiler = Join-Path $fx 'csc.exe'
$root = (Get-Item -LiteralPath $PSScriptRoot).Parent.Parent.FullName
$references = @('System.dll', 'System.Core.dll', 'System.Web.Extensions.dll', 'System.Xaml.dll',
                'WPF/WindowsBase.dll', 'WPF/PresentationCore.dll', 'WPF/PresentationFramework.dll') |
    ForEach-Object { '/reference:' + (Join-Path $fx $_) }
$vb = Join-Path ${env:ProgramFiles(x86)} 'Reference Assemblies/Microsoft/Framework/.NETFramework/v4.8/Microsoft.VisualBasic.dll'
if (-not (Test-Path -LiteralPath $vb)) {
    $vb = Join-Path $fx 'Microsoft.VisualBasic.dll'
}
$references += '/reference:' + $vb
$sources = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter '*.cs' | ForEach-Object FullName)
$names = @('股票排名预测', '历史单日复算', '历史比较与最终结果')
for ($i = 1; $i -le $names.Count; $i++) {
    $output = Join-Path $root ("演示程序$i - " + $names[$i-1] + '.exe')
    $icon = Join-Path $PSScriptRoot ("stage$i.ico")
    & $compiler /nologo /langversion:5 /target:winexe /optimize+ /platform:anycpu /codepage:65001 "/define:STAGE$i" "/win32icon:$icon" "/out:$output" @references @sources
    if ($LASTEXITCODE -ne 0) { throw "编译程序 $i 失败" }
}
