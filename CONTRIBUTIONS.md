# 个人贡献记录

## B号位：LP、ILP 与模型改进
- `src/solvers.py`：Problem 输入校验、LP 矩阵、SciPy/HiGHS 连续求解、PuLP/CBC 标准 ILP、状态与元数据映射。
- `src/improved_solver.py`：每日二元选择变量、双向份数关联、多样性下界、偏好惩罚和四格消融开关。
- `tests/test_solvers.py`：LP 矩阵、整数穷举真值、LP 下界、y 关联、四格消融和多样性不可行测试。
- `requirements.txt`：声明项目依赖。
- `docs_B_SOLVER_NOTES.md`：公式、接口、状态和验证说明。

验证：本地编译通过；当前测试为 3 passed、10 skipped。PuLP/CBC 未能安装，ILP/CBC 尚无实际求解证据。A 的 contracts、真实数据和 C 的独立评价不属于本模块，待集成后复核。

分支：`feature/b-solvers`。PR 待创建。
