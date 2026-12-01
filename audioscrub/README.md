# audioscrub

## 题面（可直接粘贴）

变速播放（相位声码器 + 瞬时锁相）。约束：必须用相位声码器做时间伸缩且用瞬时频率锁相，伸缩后基频与输入基频的相对误差 ≤0.5%（可测）；相邻帧相位必须按瞬时频率累积（不得逐帧独立取相，可测）；伸缩比 1.0 时输出与输入逐样本一致（≤1e-6）；帧重叠必须满足 COLA（窗和误差 ≤1e-12）；100 万样本不超过 900 ms；非法伸缩比与非法帧长可区分报错。 工作目录为仓库内的 audioscrub/。 验收：cd audioscrub && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioscrub && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
