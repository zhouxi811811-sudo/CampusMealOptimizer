# 个人贡献记录

## A号位：数据合同、Greedy 基线与修复
- `data/food_data.csv`：30 种菜品（10 主食、10 蛋白、6 蔬菜、2 水果、2 奶类），14 个合同字段齐全，逐行 `source_meta`。
- `data/nutrition_limits.json`：`schema_version=1.0` 的每日营养、餐次能量份额、份数、预算、多样性、偏好权重与求解参数。
- `src/contracts.py`：`Problem`、`SolveResult`、`Evaluation`，以及 `canonical_plan`、`to_json_safe`；`SolveResult` 拒绝非法状态、重复组合和非三键 plan 行。
- `src/data_loader.py`：`load_foods`、`load_config`、`validate_data`、`build_problem`；异常带行号与字段，不静默删行，`build_problem` 按 `food_id` 稳定排序。
- `src/baseline.py`：`solve_greedy`、`score_candidate`、`repair_plan`；归一化缺口/成本评分、空餐优先、硬上限不被绕过、单份替换与跨餐次交换修复、失败不冒充不可行。
- `tests/test_data.py`、`tests/test_baseline.py`：缺失/负值/重复ID/未知餐次/无穷大/单位换算，贪心成功、预算不足、份数上限、停止条件、手算三菜例与确定性。
- `tests/test_integration_ab.py`：B 合并后四求解器共用 `Problem` 与 `SolveResult` 的联调冒烟测试。
- `docs/docs_A_DATA_BASELINE_NOTES.md`：数据来源声明、合同签名、Greedy 语义与 B 衔接结论。

验证：`compileall` 通过；A 单测 `31 passed, 1 skipped`；B 原测试在 PuLP 3.3.2 下 `9 passed`；A+B 合并后联调通过。详细版本与命令见 `docs/docs_A_DATA_BASELINE_NOTES.md`。

边界：未修改 B 的 `src/solvers.py`、`src/improved_solver.py`、`tests/test_solvers.py`、`requirements.txt`，未实现 C 的 `src/evaluate.py` 与实验模块。`requirements.txt` 的 `pulp` 版本钉死建议（`pulp>=3.0,<4`）已记录在交接文档，由 B 确认后修改。

分支：`feature/a-data-baseline`。PR 待创建。

## B号位：LP、ILP 与模型改进
- `src/solvers.py`：Problem 输入校验、LP 矩阵、SciPy/HiGHS 连续求解、PuLP/CBC 标准 ILP、状态与元数据映射。
- `src/improved_solver.py`：每日二元选择变量、双向份数关联、多样性下界、偏好惩罚和四格消融开关。
- `tests/test_solvers.py`：LP 矩阵、整数穷举真值、LP 下界、y 关联、四格消融和多样性不可行测试。
- `requirements.txt`：声明项目依赖。
- `docs_B_SOLVER_NOTES.md`：公式、接口、状态和验证说明。

验证：本地编译通过；当前测试为 3 passed、10 skipped。PuLP/CBC 未能安装，ILP/CBC 尚无实际求解证据。A 的 contracts、真实数据和 C 的独立评价不属于本模块，待集成后复核。

分支：`feature/b-solvers`。PR 待创建。

## A+B 集成复核（追加记录）
- PuLP 3.3.2 下 B 原测试 `9 passed`；A+B 合并后全套 **`41 passed`（5.24 s）**；四求解器共用 A 的 `Problem`/`SolveResult`。
- 真实 30 菜数据快照：Greedy feasible 23 元/8 种；LP optimal 11.996 元（连续松弛）；ILP optimal 12.5 元；改进 ILP optimal J=0.393571、成本 13 元、6 种菜品（满足 `diversity_min=6`）。
- 集成修正一：`requirements.txt` 的 `pulp` 锁定为 `pulp>=3.0,<4`（PuLP 4.x 重写 API，B 代码不兼容）。
- 集成修正二：`src/solvers.py` 不再向 CBC 传 `threads=1`。PuLP 3.3.2 自带 CBC 2.10.3 在 Windows 上带该参数会于 feasibility pump 后死锁且不限时；去掉后 0.58 s 求得最优。模型、目标、约束、状态映射未改，需 B 确认后同步。
- 分支：`integration/ab`（A `ced2e6c` + B `e2c6e02` 的合并提交 `606df93`）。未推送远端。

## B号位独立复测与远端集成（2026-12-16）
- A 的原始贡献来自其交接包（A 分支 `ced2e6c`、A+B 集成 `81f081c`）；由 B 统一导入，不改变 A 的合同、数据、基线或测试，也不将 A 的贡献归为 B。
- B 确认可兼容性修正（PuLP 3.x、CBC 不显式传 threads），本次 Linux 环境独立运行全套测试 41 passed、0 skipped；四算法及四格消融真实运行，结果见 `docs_B_SOLVER_NOTES.md`。
- 原 A 文档中的 Windows 测试记录属于 A 交接证据；本次独立复测记录另列。C 的独立评价模块仍待交付。本集成只针对 B 功能分支，不合并 main。

## C 号位交付范围（2026-12-16，AI 辅助开发）

- 新增独立菜单评价、实验调度、配对统计、原始结果回放校验、13 组图表和 35 项测试。维护 configs、README 和 docs/C_RESULTS.md。
- 在干净环境执行 A+B 回归与 A+B+C 联调，保存 388 条正式记录、16 条 debug、36 条诊断及早期排查存档。
- A 的数据与基线、B 的三种优化求解器及依赖归原作者。此处记录交付范围，不代表成员已人工复核、提交 PR 或完成互审。

## 最终集成审核（2026-12-16）
- 用户授权统一审核与合并，A/B/C 的代码与实验贡献按上文归属。ChatGPT 辅助独立验证全部 76 项测试和 388 条正式重跑，详见 docs/FINAL_REVIEW.md。
- 最终整理仅修改说明文档与 Git 换行配置，不改三人的算法、数据、评价或正式实验结果；成员仍需独立理解与准备答辩。
