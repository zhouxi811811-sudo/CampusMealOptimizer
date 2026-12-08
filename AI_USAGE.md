# AI 使用记录

## B号位：求解器与模型改进
- 日期：2026-12-08
- 工具：ChatGPT（GPT-6.2），用于代码设计、初稿编写、测试设计和文档整理。
- 文件：`src/solvers.py`、`src/improved_solver.py`、`tests/test_solvers.py`、`requirements.txt`、`docs_B_SOLVER_NOTES.md`。
- 使用依据：项目开发指南第 3–5、7、14 页；人工逐项核对 Problem/SolveResult 合同、营养下界符号、能量比例线性化、份数上限、偏好归一化与 y 双向关联。
- 验证证据：`python -m compileall -q src tests` 成功；`python -m pytest -q` 为 `3 passed, 10 skipped`。跳过原因是当前执行环境无 PuLP 且无法联网安装，CBC/ILP 未实际验证。
- 待完成：A 合并 contracts 后核对 dataclass 构造参数；安装 PuLP/CBC 后重跑全部测试；由 C 的独立 evaluate 对候选菜单复核。
- 不得将尚未运行的 CBC、完整实验或真实营养数据验证写成已完成事实。
