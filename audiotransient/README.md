# audiotransient

## 题面（可直接粘贴）

瞬态整形（双包络差分 + 前视补偿）。约束：必须维护快/慢两条包络并按差分检测瞬态，前视补偿使处理不产生预回声（瞬态起点前的样本变化 ≤1e-9，可测）；差分增益与解析式 ≤1e-9，且增益钳制到 [0,上限]；无瞬态段逐样本不变（≤1e-12）；快慢时间常数可配且必须满足快 < 慢（否则报错）；100 万样本不超过 700 ms；非法增益上限可区分报错。 工作目录为仓库内的 audiotransient/。 验收：cd audiotransient && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiotransient && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
