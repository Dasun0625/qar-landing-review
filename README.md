# QAR 重着陆离线复核排序

这个教学示例研究一个问题。每月只能复核 5% 的着陆航段时，先按较高位置的信号选择一部分航段，再按较低位置的信号补齐名单，能覆盖多少个标记事件？

整个示例从伪随机数生成数据，无须下载任何航班记录。代码用于比较离线排序方法。测量窗口依赖事后对齐，分数不表示经校准的概率，记录时差也不能用作实时预警时间。

## 运行

建议在 Linux x86_64、Python 3.10 的独立环境中运行。从本目录执行以下命令。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
python demo.py --bootstrap --history
python demo.py --algo lr --variant kin --early 50
```

Windows PowerShell 可用 `.\.venv\Scripts\Activate.ps1` 激活环境。默认使用 CPU。若只想快速查看输出，可先运行最后一条命令。不同平台或依赖版本可能改变树的分裂与名额边界处的排序。历史示例的聚类稳定性检验耗时较长。

## 核查结果

- 默认构造三个各含 400 行的合成月份。输出的 `synthetic` 为 true。首月只训练，后两个月分别复核 20 行。每个高度独立选择 20 行。两阶段方案先选 10 行，再从其余行中选 10 行。
- `hits` 是名单内的正例数，`precision` 是命中数除以名额，`recall` 是命中数除以当月正例数。`gap_ge_3` 统计命中且记录时差至少 3 秒的数量。`first_hits` 统计第一阶段命中数。
- `--bootstrap` 按日期组配对重抽 2,000 次。每次重新分配名额，汇总两个月的命中数与正例数再计算召回率。`delta_vs_10` 给出两阶段相对单独 10 英尺的差值和百分位区间，单位为百分点。固定训练好的分数。每次抽样都须含正例，极少日期组不宜采用此选项。
- `--history` 另行生成独立的历史统计表例子，输出各模型的命中数。`--input` 仅切换多高度模块的数据，历史示例始终使用合成数据。

## 代码导读

| 文件 | 可核查的步骤 |
| --- | --- |
| [features.py](features.py) | 搜索五个高度的首次触发位置，按时间窗提取 27 项候选特征 |
| [review.py](review.py) | 仅用过去月份拟合截尾界限和模型，按月排序，分两阶段去重，配对重抽样 |
| [history.py](history.py) | 控制训练正例数，检验聚类稳定性，比较普通模型、分组模型与打乱标签的对照 |
| [supplement.py](supplement.py) | 历史样本量和重采样对照、逐例匹配与敏感性分析 |
| [demo.py](demo.py) | 合成数据生成与本地命令行入口 |
| [test_review.py](test_review.py) | 检查未来观测遮蔽、名额取整、去重和月份隔离 |
| [DATA.md](DATA.md) | 输入结构、字段顺序与数据使用方法 |

公开版本支持检查算法和运行流程。真实航段、逐例得分和训练结果均未发布，合成示例不能还原研究样本的数值。

## 补充分析

调用 `supplement.comparison(x, y, t, fold, method)` 可比较普通提升树、加权树和逻辑回归，对应 `plain`、`weight`、`lr`。可通过 `size` 指定正例数，通过 `seeds=CURVE_SEEDS[:5]` 限制为前五次训练。若要运行 `over`、`under` 或 `smote`，请额外运行 `python -m pip install imbalanced-learn==0.14.0`。仅在训练期重采样。

`supplement.matched` 接收同一高度的评估期特征、标签、月份、事后组号和日期组。子组 2 的每例与同月五个正常航段匹配，先减去五个对照的中位数，再对配对差取均值。同一高度不重复使用对照。以日期为单位，对固定匹配集重抽样。

`supplement.sensitivity(X, y, month, keep=None, cumulative=False)` 支持用布尔掩码同时筛选训练月和测试月。将 `cumulative` 设为 True 可比较将当前及此前各档特征拼接的方案。输入顺序沿用 DATA.md。
