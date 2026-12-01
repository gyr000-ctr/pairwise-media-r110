# audiofreeze

## 题面（可直接粘贴）

冻结与冻结恢复（环形缓冲 + 交叉淡化桥接）。约束：冻结期间输出必须由环形缓冲循环读取，循环接缝处的样本差 ≤1e-9（不得产生爆音，可测）；冻结时长可配且恢复时用交叉淡化桥接，桥接权重和为 1（≤1e-12）且桥接端点值与两侧信号连续（≤1e-6）；冻结长度为 0 时退化为直通（≤1e-12）；100 万样本不超过 700 ms；非法冻结长度与非法循环长度可区分报错。 工作目录为仓库内的 audiofreeze/。 验收：cd audiofreeze && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiofreeze && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
