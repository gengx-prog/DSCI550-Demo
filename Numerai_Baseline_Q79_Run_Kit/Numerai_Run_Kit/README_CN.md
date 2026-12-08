# Baseline 与 Q79 运行指南

目标是在同一批股票上运行两套模型，各得到一份 CSV，再用相同日期和目标重新计算历史 CORR。第一次使用建议依次完成第 1–3 页。第 4–5 页供需要重新训练或替换输入时使用。

### 1　解压到一个短路径

在 Windows x64 电脑上把整个 ZIP 解压，例如放到 C:\Numerai。打开包含 run.py、setup_env.py、Baseline 和 Q79 的文件夹，在资源管理器地址栏输入 powershell 并回车。后续命令都在这个文件夹执行。建议为 ZIP、解压副本、两个环境和训练临时文件合计预留约 30 GB。

### 2　检查 Python 和文件

先检查 python --version 是否显示 3.13.x。尚未安装时，运行随包的 installers\python-3.13.7-amd64.exe，勾选 Add python.exe to PATH，再重新打开 PowerShell。电脑已装多个版本时，也可用已注册的 py -3.13 代替下方的 python。安装程序已核验 Python Software Foundation 的数字签名。

```powershell
python --version
python run.py verify
python run.py scores
```

verify 会逐项校验文件大小和 SHA-256，成功后显示 OK。scores 直接读取两份归档逐日表，无需安装第三方库。holdout 行应显示 187 个日期、Baseline 0.0094964441、Q79 0.0353758964，Q79 较高的日期有 174 个。

### 3　安装运行两个模型所需的环境

```powershell
python setup_env.py run
.\.venv\Scripts\python.exe -m pip check
```

这一步从 offline_wheels 安装 Windows 依赖，生成 .venv；默认 CPU 即可运行两套模型。最后一行应显示 No broken requirements found。后续直接使用该环境里的 python.exe，无需激活环境。

文件夹导航　Baseline 内有队友的训练项目和原始权重，baseline_checkpoint 内是后来对齐的逐日成绩；Q79 是发布版本；examples 内有历史 live 样本及归档预测。需要了解模型原理时，打开 docs 内的中文学习指南。

## 用两套模型预测同一轮

### 4　先运行随包提供的 Round 1399

Round 1399 是一次已归档的完整输入，观测日期为 2026-11-13，共 7,106 只股票。使用这份输入可以先验证代码、权重和环境能否配合工作。

```powershell
.\.venv\Scripts\python.exe run.py predict --out outputs\round1399
```

输出目录包含 baseline.csv、q79.csv、run.json。两份 CSV 都只有 numerai_ticker 与 prediction 两列。第一列对应股票，第二列是同一天全部股票中的预测百分位。按股票标识对齐两张表即可比较它们把谁排得更高。

### 5　检查行数、范围和来源

```powershell
Get-Content outputs\round1399\run.json
Import-Csv outputs\round1399\q79.csv | Select-Object -First 4
(Import-Csv outputs\round1399\baseline.csv).Count
```

run.json 中的 date 应为 2026-11-13，rows 应为 7106。脚本检查每个预测都是 0 到 1 之间的有限值，并把 Q79 输出与归档 GPU 版按股票标识比对。本机 CPU 路径最大相差约 8 个名次，原 GPU 环境复现的 Q79 CSV 与归档逐字节相同。

多次演练时更换 --out 的名字，例如 outputs\round1399_again。程序要求输出位置是新目录，以保留之前生成的文件。生成 CSV 后不会自动向比赛网站提交。

### 两套模型各自读了什么

Baseline 从已训练的 LightGBM 读取 100 个特征并评分，随后转成同日排名。Q79 读取 model.json 指定的 1,039 个数值特征、国家、日期和股票标识，调用 7 个树模型与 4 个神经网络。两者接收同一个完整股票截面；单独截取前几行会改变排名及 Q79 的暴露调整。

## 从原始数据重新计算历史 CORR

### 6　先重算一个已知日期

第 1 页的 scores 是对归档成绩求均值。本页的 history 会重新读取原始验证特征，调用对应季度的实际权重给股票评分，再和 Jupiter60 标签计算 CORR。

```powershell
.\.venv\Scripts\python.exe run.py history --date 2023-01-06 --out outputs\one_date
Import-Csv outputs\one_date\scores.csv | Format-List
```

这一日期有 6,670 只股票。本机用随包 CPU 环境得到 Baseline 0.00987646、Q79 0.07329189，归档 Q79 为 0.07329539。CSV 的 Baseline、Q79 是刚算的分数；archive_baseline、archive_q79 是原始记录；最后两列是重算值减去记录值。

### 7　需要时重算全部日期

```powershell
.\.venv\Scripts\python.exe run.py history --all --out outputs\all_dates
```

共 370 个日期，包含 183 个调参日期和 187 个后期日期。终端定期显示已完成数量，运行时间取决于机器。historical 目录保存 29 个历史季度的路由和更新权重；固定组件与 Q79 发布包共用。2026Q4 权重专用于该季度的预测。

正式报告时按时期分别求均值。调参期对齐的 Baseline / Q79 约为 0.01213 / 0.04141；后期历史为 0.00950 / 0.03538，后期均值差约 +0.02588。每个日期等权。比赛网站上的实时分数需要另行等待对应轮次的标签成熟。

### 为什么队友最早的 Baseline 表里只有 186 个后期日期

队友原报告截至 2026-07-24。本包历史对照采用 11 月归档的 V6 数据，延长到 2026-07-31，共 187 个后期日期。旧报告、对齐后的逐日期表以及归档权重分别保留，复算时应选择同一批日期。

## 用队友的原始代码重新训练 Baseline

### 8　建立 Baseline 专用环境

原始 Baseline 训练使用 LightGBM 4.7.0，Q79 运行环境使用 4.6.0。两个环境的离线安装文件都在包内。下面先建 .venv-baseline，再把 Python 路径保存在当前 PowerShell 的 $b 变量中。

```powershell
python setup_env.py baseline
$b = '.\.venv-baseline\Scripts\python.exe'
& $b -m unittest discover -s Baseline\tests -v
& $b Baseline\scripts\prepare_data.py
```

准备脚本从 Baseline\data\raw\v6.0 读取随包的 train.parquet、validation.parquet 和 features.json，按时间划分训练、调参与后期数据，并在 data\processed\v6.0 写入三份分区。原始快照已经随包提供，重训前可以直接跳过数据下载。

### 9　训练、独立验证并生成图表

```powershell
$o = 'outputs\baseline_retrained'
& $b Baseline\scripts\run_xinchen_baseline.py --output $o
& $b Baseline\scripts\validate_xinchen_baseline.py --output $o
& $b Baseline\scripts\plot_xinchen_baseline.py --output $o
```

三条命令使用同一个输出目录。训练会写入模型、逐股票预测、per_date_metrics.csv 和 metrics.csv。验证结果见 validation.json，图表位于 figures。本次重训使用 20 万行、100 个数值特征、种子 7 和 300 棵树，生成的模型文件与队友原始记录中的 SHA-256 完全一致。

包内选用历史对比所需的主目标 CORR。NCORR 额外依赖同版本、股票与日期均匹配的 validation_neutralizer.parquet；原始程序在该文件缺失时记录 unavailable。队友当年的 NCORR 数值及原始输入哈希保留在原报告目录中。

## 复建 Q79 的季度组件与更换输入

### 10　从原始起点重做 2026Q4 更新

直接预测已包含全部 11 个最终权重。若研究目的是复建季度更新，quarter_training 另附 4 个原始暖启动模型、208 个合格日期的记录和训练代码。7 个固定组件沿用发布权重。以下两条命令各自创建新目录。

```powershell
$p = '.\.venv\Scripts\python.exe'
$q = 'quarter_training\rebuild_q4.py'
& $p $q --part neural --device cpu --out outputs\q4_neural
& $p $q --part trees --out outputs\q4_trees
```

树更新依次在两个原始模型上各追加 50 棵。训练窗口包含 1,400,586 行，稠密矩阵约 5.42 GiB，训练时另需内存与临时磁盘。运行时可用内存不足，应先采用第 2 页的预测路径。神经更新从两个随机种子的暖启动网络出发，各进行 208 次日期更新。comparison.json 报告树文件哈希是否一致，或神经参数与归档权重的最大绝对差。

原神经训练使用 PyTorch 2.12.1 和 CUDA 13.0。有兼容的 NVIDIA 显卡及驱动时，可用以下命令离线安装可选 GPU 环境。用同一个解释器和 --device cuda 也可以运行 run.py predict 或 history。

```powershell
python setup_env.py gpu
& .\.venv-gpu\Scripts\python.exe $q --part neural --device cuda --out outputs\q4_gpu
```

### 11　换成其他 live 文件

要处理新一轮，先联网运行下载工具。它从公开接口取得轮次，用轮次命名文件并打印实际路径。在下一条命令的提示处粘贴打印的 Parquet 路径。

```powershell
& $p tools\download_live.py
$live = Read-Host 'Path to complete live parquet'
& $p run.py predict --input $live --out outputs\new_round
```

发布版 Q79 只接受观测日期属于 2026Q4 的完整股票表。收到 unsupported quarter 或 No audited snapshot 时，先查看真实观测日期；后续季度需要对应的已训练权重。找不到 torch / lightgbm 时，检查使用的解释器是否位于 .venv；提示目录已存在时，换一个新的 --out。
