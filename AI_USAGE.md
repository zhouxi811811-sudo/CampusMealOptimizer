# AI 使用记录

## A号位：数据合同、Greedy 基线与修复
- 日期：2026-12-16
- 工具：天禧AI（PC Agent），用于数据表/配置起草、`contracts`/`data_loader`/`baseline` 初稿、测试设计与文档整理。
- 文件：`data/food_data.csv`、`data/nutrition_limits.json`、`src/contracts.py`、`src/data_loader.py`、`src/baseline.py`、`tests/test_data.py`、`tests/test_baseline.py`、`tests/test_integration_ab.py`、`tests/fixtures/*`、`docs/docs_A_DATA_BASELINE_NOTES.md`。
- 使用依据：项目开发指南第 3–6、10、14 页；AI 逐项对照 CSV 字段、JSON 键、`Problem`/`SolveResult`/`Evaluation` 合同与贪心失败语义。
- AI 主动拒绝或修正的内容：
  - 没有为模拟营养值编造书名页码或访问日期；30 行全部标记 `kind=simulated`，并在 `basis` 说明估算方式。
  - 没有把 Greedy 未找到解写成“不可行”；统一为 `status=error` + `heuristic_failed=True`，并在 message 写明不是不可行证明。
  - 发现 PuLP 4.x 与 B 的代码不兼容，未把 4.x 下的失败伪装成通过，改为验证 `pulp>=3.0,<4`。
- 验证证据：`python -m compileall -q src tests` 通过；A 单测 `31 passed, 1 skipped`（跳过项为 B 未合并时的联调测试）；B 原有测试在 PuLP 3.3.2 下 `9 passed`；A+B 合并后联调测试通过。
- 待人工完成：成员A逐行复核 30 条营养/价格/份量是否符合课程要求；若教师要求真实数据，替换模拟值并补齐真实 `source_meta`；C 的 `evaluate` 合并后替换 A 的手写 Mock 并做端到端复核。
- 说明：本文件记录 AI 辅助范围，不代替成员A的人工核对与签字；不得把待复核项写成已完成事实。

## B号位：求解器与模型改进
- 日期：2026-12-08
- 工具：ChatGPT（GPT-6.2），用于代码设计、初稿编写、测试设计和文档整理。
- 文件：`src/solvers.py`、`src/improved_solver.py`、`tests/test_solvers.py`、`requirements.txt`、`docs_B_SOLVER_NOTES.md`。
- 使用依据：项目开发指南第 3–5、7、14 页；人工逐项核对 Problem/SolveResult 合同、营养下界符号、能量比例线性化、份数上限、偏好归一化与 y 双向关联。
- 验证证据：`python -m compileall -q src tests` 成功；`python -m pytest -q` 为 `3 passed, 10 skipped`。跳过原因是当前执行环境无 PuLP 且无法联网安装，CBC/ILP 未实际验证。
- 待完成：A 合并 contracts 后核对 dataclass 构造参数；安装 PuLP/CBC 后重跑全部测试；由 C 的独立 evaluate 对候选菜单复核。
- 不得将尚未运行的 CBC、完整实验或真实营养数据验证写成已完成事实。

## A+B 集成复核（追加记录）
- 日期：2026-12-16
- 环境：Python 3.14.6、pandas 3.1.2、scipy 1.18.1、PuLP 3.3.2（含 CBC）、pytest 9.2.0。
- 结果：B 原测试 `9 passed`；A+B 合并后全套 **`41 passed`（5.24 s）**；四求解器共用 A 的 `Problem` 并返回 A 的 `SolveResult`。
- 环境修正一：PuLP 4.3.1 与 B 的 `lowBound`/`PULP_CBC_CMD`/`LpStatus` API 不兼容，`requirements.txt` 锁定 `pulp>=3.0,<4`。
- 环境修正二：PuLP 3.3.2 自带的 CBC 2.10.3 在 Windows 上带 `-threads 1` 启动时，于 feasibility pump 找到整数解后死锁，`-sec 30` 不生效（进程 CPU 5 分钟内仅 0.08 s）；同一 MPS 去掉该参数后 0.58 s 求得最优。已移除 `threads=1`，模型与状态映射未改。
- 待人工完成：B 确认上述两处集成修正并同步回 `feature/b-solvers`；C 合并 `src/evaluate.py` 后做端到端复核；成员A人工复核模拟数据。

## B号位独立复测（2026-12-16）
- ChatGPT 辅助核对 A 交接包与原 GitHub B 分支的文件哈希，保留 A 的内容并确认两项兼容性修正。
- 本次 Linux 环境安装 PuLP 3.3.2 / pytest 9.2.0 后实际执行编译、41 项测试（全部通过、无跳过）及四求解器/四格消融，记录于 `docs_B_SOLVER_NOTES.md`。
- 不将 A 提供的模拟数据视为真实食堂观测，不声称 C 的评价已运行。
