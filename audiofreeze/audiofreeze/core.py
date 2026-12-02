"""audiofreeze 核心实现（仅标准库）。

冻结：在输入中点捕获最近 loop_len 个样本到环形缓冲，冻结期间循环
读取该缓冲。捕获后把缓冲尾部 K 个样本向首样本做线性混合，使缓冲
末样本精确等于首样本，循环接缝处样本差为 0（<=1e-9，不产生爆音）。

恢复：冻结段结束后用交叉淡化桥接从循环信号切回实时信号。桥接第
i 个样本为 (1-G_i)*loop + G_i*live，两侧增益和恒为 1；G 由
bridge_weights 的累积归一化得到，G_0=0、G_末=1，保证桥接端点与
两侧信号连续。bridge_weights 本身为和为 1 的线性递增权重。

冻结时长为 0（或四舍五入后为 0 个样本）时退化为直通，原样返回输入。
"""

import math

__all__ = [
    "AudioFreeze",
    "AudioFreezeError",
    "InvalidSampleRateError",
    "InvalidLoopLengthError",
    "InvalidFreezeDurationError",
    "NonFiniteSampleError",
]


class AudioFreezeError(ValueError):
    """audiofreeze 参数错误基类（可区分的非法参数报错）。"""


class InvalidSampleRateError(AudioFreezeError):
    """采样率非法。"""


class InvalidLoopLengthError(AudioFreezeError):
    """循环长度非法。"""


class InvalidFreezeDurationError(AudioFreezeError):
    """冻结时长非法。"""


class NonFiniteSampleError(AudioFreezeError):
    """样本含 NaN/Inf。"""


def _is_num(x):
    return not isinstance(x, bool) and isinstance(x, (int, float))


class AudioFreeze:
    """环形缓冲冻结 + 交叉淡化恢复。"""

    # 接缝混合与桥接的最大样本数
    _SEAM_BLEND = 64
    _BRIDGE_MAX = 256

    def __init__(self, rate, loop_len):
        if not _is_num(rate) or not math.isfinite(rate) or rate <= 0:
            raise InvalidSampleRateError(
                "invalid sample rate: %r (need a positive finite number)" % (rate,))
        if isinstance(loop_len, bool) or not isinstance(loop_len, int) or loop_len < 1:
            raise InvalidLoopLengthError(
                "invalid loop length: %r (need a positive integer)" % (loop_len,))
        self.rate = float(rate)
        self.loop_len = int(loop_len)
        self._seam = 0.0

    def freeze(self, samples, dur):
        """在输入中点插入 dur 秒冻结段，返回新列表（不修改入参）。"""
        if not _is_num(dur) or not math.isfinite(dur) or dur < 0:
            raise InvalidFreezeDurationError(
                "invalid freeze duration: %r (need a finite number >= 0)" % (dur,))
        vals = [float(v) for v in samples]
        if not all(map(math.isfinite, vals)):
            raise NonFiniteSampleError("samples must be finite (no NaN/Inf)")

        n = len(vals)
        freeze_len = int(round(self.rate * dur))
        if freeze_len == 0 or n == 0:
            # 直通：零冻结长度退化为原样输出
            self._seam = 0.0
            return list(vals)

        mid = n // 2
        pre = vals[:mid]
        post = vals[mid:]

        # 捕获环形缓冲（冻结点之前最近的 loop_len 个样本）
        L = min(self.loop_len, len(pre))
        ring = list(pre[-L:]) if L >= 1 else [0.0]
        L = len(ring)

        # 接缝修复：尾部 K 个样本向 ring[0] 线性混合，末样本精确等于
        # ring[0]，使循环接缝差为 0。K < L 保证首样本不被改动。
        if L >= 2:
            K = min(self._SEAM_BLEND, L - 1)
            r0 = ring[0]
            base = L - K
            for j in range(K):
                t = (j + 1.0) / K  # t in (0, 1]，j=K-1 时 t=1
                idx = base + j
                ring[idx] = (1.0 - t) * ring[idx] + t * r0
        self._seam = abs(ring[-1] - ring[0])

        # 冻结段：环形缓冲循环读取
        seg = (ring * (freeze_len // L + 1))[:freeze_len]

        # 恢复桥接：循环信号交叉淡化回实时信号
        B = min(len(post), self._BRIDGE_MAX)
        if B == 0:
            return pre + seg
        w = self.bridge_weights(B)
        if B == 1:
            gains = [1.0]
        else:
            cum = []
            c = 0.0
            for x in w:
                c += x
                cum.append(c)
            c0 = cum[0]
            span = cum[-1] - c0
            # G_0 = 0、G_末 = 1：桥接两端分别精确等于循环延续与实时信号
            gains = [(x - c0) / span for x in cum]
        start = freeze_len % L
        bridge = [
            (1.0 - g) * ring[(start + i) % L] + g * post[i]
            for i, g in enumerate(gains)
        ]
        return pre + seg + bridge + post[B:]

    def seam(self):
        """最近一次冻结的环形缓冲循环接缝样本差（float）。"""
        return float(self._seam)

    def bridge_weights(self, n):
        """n 点和为 1 的线性递增桥接权重。"""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise AudioFreezeError(
                "invalid bridge length: %r (need a positive integer)" % (n,))
        total = n * (n + 1) / 2.0
        return [(i + 1) / total for i in range(n)]
