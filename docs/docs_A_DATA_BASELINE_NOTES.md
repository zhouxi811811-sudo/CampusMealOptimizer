# A号位交付说明：数据合同、Greedy 基线与 B 号位衔接

依据《最优化方法_三人小组代码分工与开发指南》第 3–6、10、14 页。A 号位负责
`data/`、`src/contracts.py`、`src/data_loader.py`、`src/baseline.py` 与对应测试；
不修改 B 的求解器、C 的评价/实验模块，也不改 `requirements.txt`（由 B 维护）。

## 1. 交付文件

| 文件 | 内容 |
| --- | --- |
| `data/food_data.csv` | 30 种菜品，10 主食 + 10 蛋白 + 6 蔬菜 + 2 水果 + 2 奶类；14 个合同字段齐全 |
| `data/nutrition_limits.json` | `schema_version=1.0` 的冻结配置 |
| `src/contracts.py` | `Problem`、`SolveResult`、`Evaluation` 与 `canonical_plan`、`to_json_safe` |
| `src/data_loader.py` | `load_foods`、`load_config`、`validate_data`、`build_problem`，严格校验、不静默删行 |
| `src/baseline.py` | `solve_greedy`、`score_candidate`、`repair_plan` |
| `tests/test_data.py` | 数据/配置校验、单位与来源标记测试 |
| `tests/test_baseline.py` | 手算三菜例、确定性、上限/预算、失败语义、修复测试 |
| `tests/test_integration_ab.py` | A/B 联调冒烟测试；B 未合并时自动跳过 |
| `tests/fixtures/tiny_foods.csv`、`tiny_limits.json` | 三菜手算小实例 |
| `src/__init__.py` | 与 B 分支同内容的包初始化文件，合并时不会冲突 |

## 2. 数据来源与诚实声明

- 30 行的 `source_meta.kind` 全部为 `simulated`，不是真实测量，也没有伪造页码或访问日期。
- `ref` 记录使用的近似参考（《中国食物成分表》第 6 版典型值 / USDA FoodData Central），
  `basis` 明确写出“每份营养按每100g参考值×portion_g/100估算；价格为校园食堂情景模拟，非实测”。
- 营养值按**每标准份**记录，不是每 100g；`tests/test_data.py` 用
  `4P+9F+4C` 与 `energy_kcal` 的偏差（≤20%）防止漏乘 `portion_g/100`。
- 价格是校园食堂情景价（0.5–8 元/份），预算 35 元/天；份量、餐次可得性、
  偏好与价格均为模拟参数，正式提交前应由组员按实际食堂数据替换或明确标注。
- `data/meals.csv` 是上游 main 的空占位文件；A 的规范数据文件是
  `data/food_data.csv` 与 `data/nutrition_limits.json`，未删除该占位文件。

数据文件 SHA256（生成时）：

```
data/food_data.csv          42d44366faa65a2122d28085aba928169d6cd43460de2fc2d437a94dc6b3ff7e
data/nutrition_limits.json  fe2a53aa73a69be52b76c71e6ac1a62dd40b7ab9ae18372cebf2fa30588af987
```

## 3. 冻结的公共类型（B/C 不要改字段名）

```python
Problem(foods: pandas.DataFrame, config: dict)

SolveResult(
    method: str,
    status: str,                      # optimal / feasible / infeasible / time_limit / unbounded / error
    plan: list[dict] | None,          # 每行仅 food_id, meal, portions；稀疏；重复组合直接拒绝
    objective: float | None,
    runtime_s: float,
    seed: int,
    message: str,
    metadata: dict = {},              # 至少 has_incumbent/raw_status/solver/solver_version/best_bound/mip_gap
)

Evaluation(
    valid_input: bool,
    base_feasible: bool,
    full_feasible: bool,
    integer_feasible: bool,
    cost_yuan: float | None = None,
    nutrients: dict[str, float] | None = None,
    preference_penalty: float | None = None,
    distinct_foods: int | None = None,
    violations: list[dict] = [],
)
```

- `SolveResult.__post_init__` 会拒绝非法 status、重复 `(food_id, meal)`、非三键的 plan 行、
  负份数与非有限数值。B 的 `_make_result` 以关键字参数构造，字段完全匹配。
- `Evaluation` 的指标字段在无候选时为 `None`；`to_json_safe` 递归把 NaN/inf/NA 转为 `None`。
- 餐次固定顺序为 `breakfast, lunch, dinner`；`build_problem` 按 `food_id` 稳定排序。

## 4. 数据与配置校验规则

`data_loader` 对每个异常都给出“行号 + 字段”：

- 必填 14 列；空文件、缺列、完全空行、空单元格均报错；**不 dropna、不 drop_duplicates**。
- `food_id` 非空且唯一；`name` 非空；`category ∈ {staple, protein, vegetable, fruit, dairy}`。
- `meal_tags` 是 `breakfast|lunch|dinner` 的非空子集，自动规范为固定顺序；未知/重复标签报错。
- `portion_g > 0`、`price_yuan > 0`；四类营养 `>= 0` 且有限（拒绝 NaN/inf）。
- `preference ∈ [0,1]`；`max_per_meal`、`max_per_day` 为非负整数，且
  `max_per_meal <= max_per_day`。
- `source_meta` 必须是 JSON 对象，含非空 `kind/ref/basis`，`kind ∈ {reference, simulated}`。
- 配置必须含 `daily`、`meal_energy_share`、`meal_portions`、`budget_yuan`、
  `diversity_min`、`weights.preference`、`cost_scale`、`time_limit_s`、`tolerance`；
  上下界有限且 `lower <= upper`；份额在 `[0,1]` 且三段下界和 ≤1、上界和 ≥1；
  份数为非负整数；`schema_version` 在 JSON 文件中必须为 `"1.0"`。

## 5. Greedy 基线

`score_candidate(problem, plan, candidate)`：

```
score = 归一化缺口下降量 / 新增成本
缺口 = 营养下界缺口 + 三餐份数缺口 + 0.5 × 餐次能量份额缺口
空餐候选额外 ×1.5
```

- 硬约束在构造与修复中都不能被绕过：营养上界、预算、单餐/全天份数上限、
  菜品餐次可得性。能量份额允许构造途中暂时违反，但返回 `feasible` 前必须满足。
- 构造达到全部基础约束即停；否则进入 `repair_plan`：单份替换/移动 + 两份跨餐次交换，
  只接受总归一化违反量严格下降的移动，最多 `greedy_max_steps`（默认 500）次。
- 语义：
  - `status="feasible"`：找到满足基础约束的菜单，**不表示最优**；
  - `status="error"` + `metadata.heuristic_failed=True`：启发式未找到，
    `message` 明确写“not a proof of infeasibility”，绝不声称已证明不可行；
  - 失败时保留最后候选供诊断，`has_incumbent=False`。
- Greedy 不强制 `diversity_min`（它属于改进 ILP 的“完整可行性”）；metadata 同时给出
  `base_feasible`、`diversity_met`、`full_feasible`，供 C 的评价对照。
- 结果与抽样种子无关，确定性由 `food_id`、餐次顺序固定；同输入重复运行结果一致。

## 6. 与 B 号位的衔接结论

已把 B 的 `feature/b-solvers` 与 A 的分支在本地合并验证：

1. **`SolveResult` 构造参数**：B 的 `_make_result` 动态执行
   `from .contracts import SolveResult; SolveResult(**kwargs)`。A 的 dataclass
   字段名/顺序完全匹配，B 无需改代码即可自动使用正式契约（不再走 fallback）。
2. **plan 形状**：B 的 LP/ILP 只输出 `food_id/meal/portions` 三键且无重复，
   通过 A 的 `SolveResult` 校验。
3. **配置键**：B 读取的 `daily`、`meal_energy_share`、`meal_portions`、`budget_yuan`、
   `diversity_min`、`weights.preference`、`cost_scale`、`time_limit_s`、`tolerance`
   在 A 的 JSON 中全部存在；A 的 CSV 多出的 `category/source_meta` 不影响 B 的
   `_prepare_problem`（B 只要求它自己的必需列）。
4. **关键环境问题（集成分支已修正，需 B 确认）**：
   - PuLP 4.x 重写了 API，B 的代码在 PuLP 4.3.1 下会报
     `LpVariable.__init__() got an unexpected keyword argument 'lowBound'`，
     且 `PULP_CBC_CMD`、`LpStatus` 已不存在。
   - 已验证 `pulp>=3.0,<4`（实际 3.3.2）下 B 原有测试 **9 passed**。
   - 集成分支已把 `requirements.txt` 的 `pulp` 锁定为 `pulp>=3.0,<4`。
   - **CBC 线程参数死锁**：PuLP 3.3.2 自带的 CBC 2.10.3 在 Windows 上以
     `-threads 1` 启动时，会在 feasibility pump 找到整数解后卡死（CPU 几乎为 0，
     `-sec 30` 的限时也不生效）；同一 MPS 文件去掉 `-threads` 后 0.58 s 求得最优。
     已把 `src/solvers.py` 中的 `PULP_CBC_CMD(..., threads=1, ...)` 改为不传
     `threads`（CBC 默认单线程，确定性不变），并保留注释说明原因。
5. **B 的三条集成前置条件**：
   - 等 A 合并后核对 `SolveResult` 构造参数：本地已核对通过；
   - 安装 PuLP/CBC 后重跑全套测试：本地已用 PuLP 3.3.2 重跑；
   - 与 C 的独立评价模块端到端：待 C 的 `src/evaluate.py` 合并后执行，
     A 的 `tests/test_integration_ab.py` 已预留四求解器共用 `Problem` 的冒烟检查。

## 7. 验证记录

本机环境：Python 3.14.6、numpy 2.5.4、pandas 3.1.2、scipy 1.18.1、
PuLP 3.3.2（含 CBC）、pytest 9.2.0、matplotlib 3.11.2。

- `python -m compileall -q src tests`：通过。
- A 分支单测：`31 passed, 1 skipped`（跳过项是 B 未合并时的联调测试）。
- B 分支原有测试：PuLP 3.3.2 下 `9 passed`。
- **A+B 合并后全套：`41 passed`（5.24 s）**，四求解器共用 A 的 `Problem`，
  全部返回 A 的 `SolveResult`；LP 下界 ≤ ILP 最优值；Greedy 找到可行菜单。
- 真实 30 菜数据四求解器快照（同一 `Problem`，非调参后结果）：
  | 方法 | status | objective | 实际成本 | 不同菜品 | 份数 | 运行时间 |
  | --- | --- | --- | ---: | ---: | ---: | ---: |
  | Greedy | feasible | 23.0（成本） | 23.0 元 | 8 | 14 | 0.040 s |
  | LP（HiGHS） | optimal | 11.996219 | 11.996 元（连续松弛） | 5 | 9.58 | 0.025 s |
  | ILP（CBC） | optimal | 12.5（成本） | 12.5 元 | 4 | 9 | 0.111 s |
  | 改进 ILP（CBC） | optimal | 0.393571（J） | 13.0 元 | 6（满足 `diversity_min=6`） | 9 | 0.651 s |
  LP 的连续解不能当作可执行菜单；标准 ILP 不强制多样性，所以成本低于改进模型。
- 手算三菜例：牛奶早餐 + 米饭午餐 + 鸡胸肉晚餐，成本 6 元、470 kcal、
  蛋白 38 g、脂肪 11 g、碳水 50 g，Greedy 精确复现。
- 真实 30 菜数据上的 Greedy 一次运行：成本 23 元、8 种菜品、满足全部基础约束；
  这只是启发式快照，不是最优值。

运行命令（项目根目录）：

```bash
python -m compileall -q src tests
python -m pytest -q
```

本机嵌入式 Python 设置了 `sys.flags.safe_path=1`，不会自动把当前目录加入
`sys.path`，因此需使用：

```bash
python -m pytest -q -o pythonpath=.
```

这不是仓库缺陷；普通安装的 Python 直接用第一条命令即可。

## 8. 已知限制与后续

- Greedy 是构造式启发式，成本高于 ILP 最优值是正常的；不得把 `feasible` 写成 `optimal`。
- Greedy 不强制多样性下限，C 的 `full_feasible` 应以 `diversity_min` 为准。
- 30 行营养/价格为模拟数据；若课程要求真实食堂数据，需替换并保留
  `source_meta` 的真实 ref/basis/访问日期，不能把模拟值标成实测。
- C 的 `evaluate` 合并后，A 的手写 Mock 应被替换为对 `src.evaluate.evaluate`
  的调用，端到端复核后再关闭 A 的测试项。
- 集成分支对 B 的 `src/solvers.py` 只有一处环境修正：移除 CBC 的 `threads=1`
  （Windows 死锁），未改模型、目标函数、约束或状态映射；需 B 在自己的分支确认后同步。
