# CampusMealOptimizer | 校园食堂配餐优化

深圳大学《最优化方法》课程小组项目：在给定模拟菜品、价格、供餐限制与营养阈值的条件下，比较贪心算法、线性规划与整数规划，并通过偏好惩罚和多样性约束改进整数规划模型。

> 本项目的 30 道菜品及其价格、营养和偏好均为**教学模拟数据**，并非真实食堂调查；情景阈值用于验证数学模型，不作为个人营养或饮食建议。

## 1. 模型与算法

决策变量 `x[i,m]` 为菜品 i 在早餐、午餐或晚餐 m 的标准份数；价格目标为 `C = Σ price[i] * x[i,m]`。基础约束包括每日预算、全天营养上下界、三餐能量比例、单餐及全天份数上限、供餐可得性。改进模型引入每日选择变量 `y[i]`，使其与整数份数双向关联，并要求不同菜品数至少为 D。偏好惩罚 P 使用固定的最大总份数归一化；改进目标为 `J = C / cost_scale + λP`。

| 方法 | 作用 | 实现 |
|---|---|---|
| Greedy | 构造简单可行基线，可能未找到解，不证明不可行 | `src/baseline.py` |
| LP | 连续松弛，以相同基础目标提供成本下界 | SciPy / HiGHS |
| ILP | 最小成本整数份数方案 | PuLP / CBC |
| Improved ILP | 偏好、多样性与成本权衡；支持 2×2 消融 | PuLP / CBC |

LP 分数份不能直接作为可购买方案。改进模型的无量纲目标 J 不应与其他方法的货币成本直接比较；由独立评价器重新计算成本、偏好、多样性及约束可行性。

## 2. 快速运行

推荐 Python 3.12（最终独立复测使用 Python 3.12.16）。在仓库根目录执行：

```bash
git clone https://github.com/zhouxi811811-sudo/CampusMealOptimizer.git
cd CampusMealOptimizer
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c configs/versions.txt
python -m pytest -q
```

Windows PowerShell 使用 `.venv\\Scripts\\Activate.ps1` 激活环境。首次安装依赖需联网；安装后求解和实验可离线运行。PuLP 锁定 3.x；复测使用其 3.3.2 版内置 CBC。中文图需 Noto Sans CJK、微软雅黑、苹方等字体；Linux 若缺字可安装 Noto CJK 并刷新 Matplotlib 字体缓存。本项目已附生成好的 PNG 和 PDF，查看已有图不需安装字体。

### 单次求解

```python
from src.data_loader import build_problem
from src.baseline import solve_greedy
from src.solvers import solve_lp, solve_ilp
from src.improved_solver import solve_improved
from src.evaluate import evaluate

problem = build_problem("data/food_data.csv", "data/nutrition_limits.json")
for solve in (solve_greedy, solve_lp, solve_ilp, solve_improved):
    result = solve(problem, seed=0)
    print(result.method, result.status, evaluate(problem, result))
```

### 复核已有结果、重跑实验及绘图

```bash
python -m experiments.verify results/debug results/final results/diagnostic
python -m experiments.run_experiments --config configs/debug.json --out results/replay_debug
python -m experiments.run_experiments --config configs/test.json --out results/replay
python -m experiments.run_experiments --config configs/diagnostic.json --out results/replay_diagnostic
python -m experiments.plots --input results/replay/summary/metrics.csv --out results/replay/figures
python -m experiments.verify results/replay
```

以上输出目录首次应为空；非空时脚本会新建 run_id 子目录，请使用终端最后打印的实际路径替换后续命令中的路径。仅从原始记录重新生成汇总表：`python -m experiments.run_experiments --rebuild results/replay`。请勿直接覆盖随仓库提供的正式实验。

## 3. 实验设计与结果

以固定配置、10 个配对模拟价格实例比较四种算法；另设营养扰动、2×2 消融、预算/规模/需求/偏好/多样性扫描及失败情景。共同资源和 30 秒后端限额，确定性算法使用多实例而非重复同输入；Greedy 按其有限步数停止。冻结参数与种子见 [configs/test.json](configs/test.json)。测试、正式实验和诊断分开保存。

| 方法 | 成本均值 (元) | 菜品种数均值 | 完整且整数可行率 | 平均耗时 (ms) |
|---|---:|---:|---:|---:|
| Greedy | 22.064 | 7.0 | 100% | 35.5 |
| LP | 11.907 | 5.5 | 0% | 21.5 |
| ILP | 12.473 | 4.8 | 40% | 276.3 |
| 改进 ILP | 12.852 | 6.0 | 100% | 733.1 |

上表为 C 原始正式运行的 10 个配对价格实例，四种方法基础约束均通过，成本统计分母均为 10；耗时仅代表当次运行。改进 ILP 较标准 ILP 平均多花约 0.379 元（3.04%），菜品数提高 25%，完整且整数可行率从 40% 提高至 100%。贪心成本更高；LP 的连续最优不能解释为实际可执行菜单。改进 ILP 更慢，而且偏好与多样性存在权衡，不应宣称在所有指标或实例上均优于其他方法。

![四种算法成本比较](results/final/figures/01_cost.png)

![偏好与多样性消融](results/final/figures/07_ablation.png)

- [完整实验分析](docs/C_RESULTS.md)
- [成绩与可行性汇总](results/final/summary/comparison.csv)
- [消融实验](results/final/summary/ablation.csv)
- [全部汇总指标](results/final/summary/metrics.csv)
- [正式图表（13 组 PNG + PDF）](results/final/figures/)
- [原始记录与复现清单](results/final/manifest.json)

正式实验 388 条：307 optimal、65 feasible、10 infeasible、6 error（含 4 条输入校验拒绝）。失败情景是有意设置的边界验证，不删除、不计为零成本。另有 16 条调试记录与 36 条补充诊断。正式和诊断样本不要混合统计。

## 4. 仓库结构

```text
data/                 模拟菜品与冻结约束配置
src/                  公共合同、加载、基线、LP/ILP、独立评价
tests/                76 项单元及集成测试、手算 fixture
configs/              调试、正式、诊断及依赖版本
experiments/          调度、统计、绘图、原始数据回放与哈希核验
results/
  debug/              调试记录
  final/              正式原始 JSONL、汇总 CSV、图表、日志、manifest
  diagnostic/         补充边界诊断
  logs/               开发验收与最终复核记录
docs/                 数据、实验分析和最终独立审核
docs_B_SOLVER_NOTES.md B 号位模型及接口说明
AI_USAGE.md           AI 辅助与检查记录
CONTRIBUTIONS.md      成员贡献记录
```

原交接包中 pilot、timing_trial、debug_trial 是探索和计时排查历史，不纳入正式统计，本仓库保留正式结果与必要日志；原始交接包仍由小组保管。manifest 的 git_commit 是 A+B 基线，C 的文件由 manifest 中的内容 SHA256 核验。.gitattributes 禁止换行自动转换，避免哈希因跨系统检出而变化。

## 5. 验收与成员分工

最终独立复核（2026-12-16，Linux，Python 3.12.16，PuLP 3.3.2）：76 项测试通过，无跳过；16 条调试、388 条正式、36 条诊断原始记录的文件哈希、评价及指标一致。重新求解正式 388 条记录约 85.5 秒，主要非时间指标全部与 C 原始记录一致。耗时受机器负载影响。详见 [最终审核](docs/FINAL_REVIEW.md)。

| 成员 | 职责 |
|---|---|
| A | 共享接口、模拟数据、加载器、贪心算法及测试 |
| B | LP、标准 ILP、改进 ILP、模型约束、求解状态及测试 |
| C | 独立评价、实验调度、统计、可视化、复现测试 |

详见 [成员贡献记录](CONTRIBUTIONS.md)、[AI 使用记录](AI_USAGE.md)、[A 数据与基线说明](docs/docs_A_DATA_BASELINE_NOTES.md)、[B 求解器说明](docs_B_SOLVER_NOTES.md)。使用 SciPy/HiGHS、PuLP/CBC 等已有求解器；本组贡献为具体模型、约束、贪心基线、独立评价和实验验证，不声称求解器算法为原创。人工理解和答辩准备仍由三位成员负责。
