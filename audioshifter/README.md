# audioshifter

## 题面（可直接粘贴）

移频器（单边带调制 + 解析信号）。约束：必须用希尔伯特变换构造解析信号再做单边带移频，移频后频谱镜像分量 ≤-40 dB（相对主瓣，可测）；移频量为 0 时恒等（≤1e-9）；频率正负决定上/下边带且两者互为镜像（≤1e-9）；输入实信号输出仍为实信号；100 万样本不超过 800 ms；非法移频量（超过奈奎斯特）可区分报错。 工作目录为仓库内的 audioshifter/。 验收：cd audioshifter && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioshifter && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
