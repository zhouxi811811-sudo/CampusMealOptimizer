# B号位算法说明：LP、ILP 与改进 ILP

依据开发指南第 3–5、7、14 页。共享 `Problem` / `SolveResult` 由 A 在 `src/contracts.py` 维护，本分支不创建或修改共享契约。

## 输入输出

输入具有 `foods: DataFrame`、`config: dict`。菜品字段：`food_id`、`name`、`meal_tags`、`portion_g`、`price_yuan`、四类营养字段、`preference`、`max_per_meal`、`max_per_day`。餐次顺序固定为早餐、午餐、晚餐。输出统一为 `SolveResult(method,status,plan,objective,runtime_s,seed,message,metadata)`。

## LP

`build_lp` 返回 `(c,A_ub,b_ub,bounds,index)`，变量按 food_id、餐次顺序展开。营养上界写成 `a·x≤U`，下界必须乘负号：`-a·x≤-L`。预算、菜品每日份数、餐次份数上下限均写成线性不等式。不可供应餐次的 bounds 固定为 `(0,0)`。

餐次能量比例也是线性的。下界 `r_low E_total≤E_m` 改写为 `r_low E_total-E_m≤0`；上界 `E_m≤r_high E_total` 改写为 `E_m-r_high E_total≤0`。使用 SciPy `linprog(method="highs")`。LP 是连续松弛，分数份数不能直接作为可购买菜单。

## 标准 ILP

`build_ilp` 返回 `(model,x)`，PuLP 整数变量，目标为成本最小化，基础约束与 LP 一致。CBC 单线程，时间限制读取 `time_limit_s`。状态需结合 problem status、solution status、CBC 日志、变量值和独立约束检查；超时有候选仍是 `time_limit`，无候选时 `plan=None`。

## 改进 ILP

每日二元变量 y 表示是否选择菜品，双向关联：
- `y_i ≤ Σ_m x_im`
- `Σ_m x_im ≤ max_per_day_i · y_i`
- 开启多样性时 `Σ_i y_i ≥ diversity_min`

偏好惩罚固定分母 `T=Σ_m meal_portions[m][1]`：
`P=Σ(i,m)(1-preference_i)x_im/T`，目标 `J=C/cost_scale+λP`。通过 `use_preference` 与 `use_diversity` 两个开关实现四格消融。关闭偏好等价于 λ=0；关闭多样性则不加 D 下界。

## 状态与验证

允许状态：`optimal`、`feasible`、`infeasible`、`time_limit`、`unbounded`、`error`。元数据包含 incumbent、原始状态、求解器/版本、best_bound、mip_gap；无法获取的值留 null。C 的独立 evaluate 仍是正式评价依据。

运行：
```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

当前执行环境 Python 3.13.5、NumPy 2.3.5、pandas 2.2.3、SciPy 1.17.0、pytest 9.0.2。PuLP 未安装且环境无法联网安装，当前测试实际结果为 `3 passed, 10 skipped`；LP 已运行，PuLP/CBC 相关测试跳过，不能宣称 ILP/CBC 已实测。安装 PuLP/CBC 后必须重跑全套测试并记录版本。
