# DSCI 550 · Numerai 股票排名演示

给同一天的股票打分时，一个使用 100 个特征的 LightGBM 基线，与一个使用 1,039 个数值特征、组合 11 个模型的 Q79，会把同一只股票排在什么位置？这个项目用两套 Windows 课堂演示回答这个问题，并用历史上已经揭晓的目标检验排名。

## 现场效果

下面是三步演示生成的中文结果页。Round 1399 的两套模型都为 7,106 只股票生成了排名。网页还展示了 2023 年 1 月 6 日的历史复算，可以核对现场值与归档值。[查看原始结果页文件](周二现场演示/最终结果.html)

![中文结果页，包含股票排名样例、历史单日复算及两套模型的平均 CORR](docs/preview/final-results.png)

五步演示记录了每周两套模型的 CORR 差值。从 2023 年 1 月 6 日到 2026 年 7 月 31 日，Q79 在 187 周中有 174 周领先，平均 CORR 为 **0.03538**，基线为 **0.00950**。这段历史也用于选择 Q79 的设计，独立评估仍需等待新轮次的目标揭晓。[查看逐周成绩](周二现场演示_五步流程/outputs/results/scores_by_date.csv)

![187 周逐周 CORR 差值、按年汇总及 Q79 落后时段](周二现场演示_五步流程/outputs/figures/5_insight_decisions.png)

[浏览全部五张演示图](周二现场演示_五步流程/outputs/figures)

## 查看与运行

| 想做什么 | 从哪里开始 |
| --- | --- |
| 查看采集、处理、探索、建模和决策的五步课堂演示 | [五步现场顺序](周二现场演示_五步流程/现场顺序.txt) |
| 在中文界面中比较股票排名、复算历史单日并查看最终结果 | [三步现场顺序](周二现场演示/现场顺序.txt) |
| 使用命令行、核验权重或重新训练 | [Baseline 与 Q79 运行指南](Numerai_Baseline_Q79_Run_Kit/Numerai_Run_Kit/README_CN.md) |
| 阅读选题和十分钟讲解稿 | [项目提案](docs/DSCI550_Numerai_Project2_Proposal.pdf) · [现场测试讲解稿](周二十分钟现场测试.pdf) |

只看归档成绩时，在仓库根目录执行下面的命令即可，使用 Python 标准库。

```powershell
python Numerai_Baseline_Q79_Run_Kit/Numerai_Run_Kit/run.py scores
```

要在 Windows x64 上重新运行现场演示，请先恢复运行环境和比赛数据。运行环境、依赖安装包和校验说明见 [GitHub Release](https://github.com/gengx-prog/DSCI550-Demo/releases/tag/v1.0.0)。训练集、验证集和比赛轮次输入遵循 [Numerai 数据条款第 4.2 节](https://numer.ai/terms#section-4-2)，通过官方接口在本机获取。

在仓库根目录使用 Python 3.10 或更高版本执行以下命令。第一条下载两套课堂程序和命令行运行包所用的 Windows 环境，第二条从 Numerai 获取特征清单和两次演示使用的轮次输入。两个脚本都会核对 SHA-256。

```powershell
python restore_windows_runtime.py
python restore_numerai_data.py --only features round1399 round1414
```

历史复算使用 2026 年 11 月冻结的训练集和验证集。官方验证文件会随时间更新。若要重放全部五步，请准备自己有权使用且与项目哈希一致的快照，把下面的路径换成快照所在目录。用刚恢复的演示解释器运行，它自带 PyArrow 25.0.1，可以重建三步演示使用的 6,670 行单日验证切片。五步演示的第 2 步会从原始快照重新生成三个 Feather 分区。

```powershell
& ".\周二现场演示_五步流程\support\runtime\python.exe" restore_numerai_data.py --source-dir "D:\Numerai\snapshot-2026-11"
python restore_numerai_data.py --check
& ".\周二现场演示_五步流程\运行0_演示前检查.cmd"
```

若需要离线重建命令行环境，运行 `python restore_windows_runtime.py installers` 获取 Windows x64 的 CPython 3.13 安装程序、CPU 依赖及可选 CUDA 依赖，然后按[运行指南](Numerai_Baseline_Q79_Run_Kit/Numerai_Run_Kit/README_CN.md)执行 `python setup_env.py run`。
