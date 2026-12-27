# QAR 飞行数据分析

## 机场地面风报对进近末段风速估计的增量价值

[进入风速研究源码与运行说明](metar_wind/README.md)。在 `metar_wind` 目录中运行合成示例、配对评价及可重复性测试。实测飞行记录未随代码公开。

## QAR 重着陆离线复核排序

## 正常航段载荷与稀有事件排序

### 合成数据复现

使用 Python 3.10，在仓库根目录安装依赖并运行以下命令。请在空的工作副本中运行，避免覆盖同名结果文件。

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python load_trial.py
python upper_tail.py
python evaluate_load.py --tail tail.npz
```

两个训练脚本使用相同的合成数据生成器，分别生成 predictions.npz 和 tail.npz。默认示例共三个时段，每段 420 行，评估后两段。示例以随机生成的垂直速度与噪声构造连续结果，并据此生成事件标签。它采用少量训练重复以缩短运行时间，输出仅用于核对流程。

- load_trial.py 对训练正例做嵌套抽样，正常样本全部保留。true 使用真实配对的合成载荷，perm 打乱各训练月内正常载荷的配对，band 仅在各月以正常载荷第 90 百分位数划分的两组内打乱。三者均拟合条件第 90 百分位数。cls 学习原始事件标签。
- upper_tail.py 在训练正类中分别加入高载荷正常样本（high），或来自相同月份的等量随机样本（random）、底部样本（low）、居中样本（middle）。全部方法仍依据原始事件标签评价。
- evaluate_load.py 将前两步的分数按月排名。mix 和 sham 分别把 cls 名次与 true 或 perm 的名次等权平均。summary.json 的 fits 按高度与训练正例数分组，包含平均命中数、各月 AP（百分数）、各复核比例下的平均命中数和事件覆盖频次。event_freq 的三项分别表示从未命中、至少半数重复命中、全部重复命中的事件数，后两项有交集。bin_counts 按 0、1、5、10、20、50、100 的月内排名百分数界点分段，三列为相应区间的总数、事件数和高载荷正常样本数，按重复取均值。intensity 仅用于结果分界适合相应区间的自备数据。
- tests 是配对比较。wins 依次列出前一种方法命中更多、相同和更少的次数。gap_pp 和 ci_pp 以百分点为单位，按日期组重抽样，重复航段计入当次月度名额。区间固定已训练的模型。训练集不变时只拟合一次，配对时将固定结果与每次置换分别比较。

### 临界正常样本的敏感性分析

可选运行 `python margin.py`，再运行 `python evaluate_load.py --tail tail.npz --margin margin.npz`。使用自备数据时两条命令均追加 `--features features.npz --peak peak.npy`，第一条还须用 `--edge` 指定临界正常样本的峰值下界。仅在训练期移除达到指定下界的正常样本（omit），并与各训练月随机移除同样多正常样本（control）比较。两者各有一个仅在剩余训练正常样本之间分月打乱结果的对照（omitperm、controlperm）。事件与评估样本始终保持不变。

### 自备数据接口

仅在有权处理相应数据的环境中运行。按 DATA.md 准备 features.npz 和对应的 peak.npy。特征文件至少包含 X、month、y、block 四个数组。连续结果为长度等于行数的一维数值数组，必须逐行对齐，并限定为最后一次输入观测之后的结果。模型只读取前 21 个特征。三个时段用递增整数表示，前两个时段分别至少需要 24 和 12 个训练正例，并须有足够的正常样本，后两个评估时段均须包含事件。程序假设行顺序已经核实。

```bash
python load_trial.py --features features.npz --peak peak.npy --workers 4
python upper_tail.py --features features.npz --peak peak.npy --workers 4
python evaluate_load.py --features features.npz --peak peak.npy --tail tail.npz
```

自备数据模式采用五个模型种子、20 次抽样、2,000 次日期组重抽样。在 16 个训练事件条件下额外运行组内置换与等量组对照。月内名额向上取整，分数并列时使用固定随机次序。改变输入行序可能影响并列时的名次与抽样结果。模型分数仅用于回顾性排序研究。请勿上传任何真实数据、预测分数、结果文件或权重。


## 早期实验与扩展

### 补充实验 · 连续目标与双阶段排序

完成下方环境安装后，运行 `python objectives.py` 可对合成数据比较五种排序。示例输出只供检查接口和计算流程。训练与评估按时间划分，测试期的载荷值不能传入模型拟合过程。

- [objectives.py](objectives.py) 提供未来载荷目标提取、分月训练、训练月内的负例目标置换、名额分配和日期组配对重抽样。依次使用 `vs`、`binary`、`square`、`mean`、`q90` 比较垂直速度基线、加权分类、二元平方损失、连续均值回归、连续分位数回归。
- [explain.py](explain.py) 的 `contributions` 返回各特征在原始模型输出上的加和贡献及逐种子分数。分类器使用原始对数几率解释，名单按五次预测概率的均值排序。贡献描述模型行为，不能说明因果关系。
- 运行 `python -m unittest -v` 包含对结果窗口边界、测试标签隔离、负例置换和双阶段名额的检查。

以下片段可在仓库根目录用合成数据核对一张混合名单。

```python
import numpy as np
from demo import synthetic
from objectives import scores, capacity
data, _ = synthetic()
X, y, m = (data[k] for k in ("X", "y", "month"))
g = 1 + y + np.random.default_rng(42).normal(0, .12, len(y))
for mo in np.unique(m)[1:]:
    a = scores(X, y, m, g, mo, 20, "q90").mean(0)
    b = scores(X, y, m, g, mo, 10, "binary").mean(0)
    s = capacity(a, b, fraction=.5, pct=5)
    print(mo, int((s > 0).sum()), int(y[m == mo][s > 0].sum()))
```

将上面较早一档的高度换成 30、20 或 10，分别遍历两张名单的五种排序，即可得到 75 种配对。两档均为 10 时仅比较同高度的名单合并。每个评估时段独立取整，先按第一列分数选取名额，再按第二列分数去重补齐。按更短时段前向评估时，传入按时间递增的时段编号，并保留初始训练期。通过 `permutation` 指定随机种子可只打乱同一训练月份的正常样本结果值。固定分数后，使用 review.sim 和 review.samples 重新计算两阶段配对区间。

### 基础实验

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
