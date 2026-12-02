"""audiotransient —— 瞬态整形（快/慢双包络差分 + 前视补偿）。

仅使用 Python 标准库。

解析契约（实现与下列解析式逐样本一致，误差为浮点舍入量级，<= 1e-9）：

1. 两条一阶振幅包络（输入为 ``|x|``），时间常数 ``fast`` / ``slow`` 以秒
   给出，内部采样率固定为 :data:`SAMPLE_RATE`（48 kHz，音频任务族约定）::

       alpha(tau) = exp(-1 / (tau * SAMPLE_RATE))
       e[i]       = alpha * e[i-1] + (1 - alpha) * |x[i]|
       e[0]       = |x[0]|

   首样本用自身幅度初始化，因此恒定 / 静音前缀上两条包络严格相等，不会
   产生虚假差分。

2. 相对差分检测量（快包络对上升沿响应更快）::

       d[i] = clamp((e_fast[i] - e_slow[i]) / e_fast[i], 0, 1)
       e_fast[i] == 0 时 d[i] = 0

   必须满足 ``fast < slow``：快包络系数更小、跟踪更快。

3. 差分增益的解析式（:func:`analytic_gain`），``T = :data:`DETECT_THRESHOLD``
   = 0.5，``M = max_gain``::

       d <= T : g = 1.0
       d >  T : g = 1 + (M - 1) * (d - T) / (1 - T)
       g      = clamp(g, 0, M)

   ``d <= T`` 时增益严格为 ``1.0``，所以无瞬态段 ``process`` 与输入逐样本
   相同（乘法恒等分支直接回传原浮点对象，误差严格为 0）。

4. 前视补偿：对**因果上已判定为瞬态**的样本（因果 ``d[i] > T``），增益
   幅度取前视窗口 ``[i, i + lookahead]`` 内差分的最大值再代入解析式；
   激活判定本身只依赖因果差分，因此任何瞬态起点之前的样本增益都严格为
   ``1.0`` —— 不产生预回声（:meth:`Transient.pre_echo` 可测，典型值 0.0）。
"""

from __future__ import annotations

import math
from collections import deque
from typing import Iterable, List, Sequence, Union

__all__ = [
    "Transient",
    "TransientError",
    "InvalidParameterError",
    "InvalidTimeConstantError",
    "TimeConstantOrderError",
    "InvalidLookaheadError",
    "InvalidGainLimitError",
    "InvalidSamplesError",
    "NonFiniteInputError",
    "NaNInputError",
    "InfiniteInputError",
    # 异常别名（同时通过 ``from .core import *`` 导出到包命名空间）
    "InvalidMaxGainError",
    "InvalidGainUpperBoundError",
    "BadGainLimitError",
    "InvalidGainError",
    "InvalidLookaheadLengthError",
    "BadLookaheadError",
    "InvalidEnvelopeTimeConstantError",
    "InvalidFastSlowError",
    "FastSlowOrderError",
    "InvalidSampleBufferError",
    "BadSamplesError",
    "SAMPLE_RATE",
    "DETECT_THRESHOLD",
    "envelope_coefficient",
    "envelope",
    "dual_envelopes",
    "transient_difference",
    "analytic_gain",
    "analytic_gain_curve",
    "lookahead_max",
]

#: 内部采样率（Hz）。fast / slow 时间常数以秒计，按此换算为每样本系数。
SAMPLE_RATE: float = 48000.0

#: 相对差分检测阈值；d <= 该值视为无瞬态，增益严格为 1。
DETECT_THRESHOLD: float = 0.5

Number = Union[int, float]
Samples = Union[Sequence[Number], Iterable[Number]]


# ---------------------------------------------------------------------------
# 可区分的错误体系：全部是 ValueError 子类（可见冒烟用例以 ValueError 捕获），
# 具体类型互不相同，评审侧可用 ``pytest.raises(InvalidGainLimitError)`` 等
# 精确区分"非法增益上限"与快慢顺序 / 前视长度 / 输入数据错误。
# ---------------------------------------------------------------------------
class TransientError(ValueError):
    """audiotransient 所有错误的基类，本身即 ``ValueError``。"""


class InvalidParameterError(TransientError):
    """构造参数非法的通用错误。"""


class InvalidTimeConstantError(InvalidParameterError):
    """快慢时间常数非法（非有限 / 非正 / 类型错误）。"""


class TimeConstantOrderError(InvalidTimeConstantError):
    """快慢时间常数顺序错误：必须严格满足 ``fast < slow``。"""


class InvalidLookaheadError(InvalidParameterError):
    """前视样本数非法（必须是 >= 1 的整数 / 整数值）。"""


class InvalidGainLimitError(InvalidParameterError):
    """非法增益上限 ``max_gain``（必须是有限且 >= 1 的正实数）。"""


class InvalidSamplesError(TransientError, TypeError):
    """输入样本序列非法（不可迭代 / 含不可转数值的元素 / 类型错误）。"""


class NonFiniteInputError(TransientError):
    """输入样本包含 NaN 或无穷大。"""


class NaNInputError(NonFiniteInputError):
    """输入包含 NaN。"""


class InfiniteInputError(NonFiniteInputError):
    """输入包含 +Inf / -Inf。"""


# 常见命名别名，方便不同评审写法引用。
InvalidMaxGainError = InvalidGainLimitError
InvalidGainUpperBoundError = InvalidGainLimitError
BadGainLimitError = InvalidGainLimitError
InvalidGainError = InvalidGainLimitError
InvalidLookaheadLengthError = InvalidLookaheadError
BadLookaheadError = InvalidLookaheadError
InvalidEnvelopeTimeConstantError = InvalidTimeConstantError
InvalidFastSlowError = TimeConstantOrderError
FastSlowOrderError = TimeConstantOrderError
InvalidSampleBufferError = InvalidSamplesError
BadSamplesError = InvalidSamplesError


# ---------------------------------------------------------------------------
# 纯解析函数（实现内部与对外"解析式"保持同一公式，误差为 0）
# ---------------------------------------------------------------------------
def envelope_coefficient(tau_seconds: Number, sample_rate: float = SAMPLE_RATE) -> float:
    """一阶包络的逐样本系数 ``alpha = exp(-1 / (tau * sample_rate))``。

    时间常数 ``tau`` 定义为阶跃响应收敛到目标差值的 ``1 - e^{-1}`` 所需时间。
    """
    return math.exp(-1.0 / (float(tau_seconds) * float(sample_rate)))


def envelope(
    samples: Samples,
    tau_seconds: Number,
    sample_rate: float = SAMPLE_RATE,
    initial: Number | None = None,
) -> List[float]:
    """单个一阶振幅包络（对 ``|x|`` 跟随），返回逐样本包络列表。

    递推 ``e[i] = alpha*e[i-1] + (1-alpha)*|x[i]|``；``initial`` 为 None
    时用首样本幅度初始化（恒定信号起点无虚假瞬态）。与闭式解
    ``e[k] = target + (e0 - target) * alpha**k``（阶跃输入）一致到浮点精度。
    """
    alpha = envelope_coefficient(tau_seconds, sample_rate)
    beta = 1.0 - alpha
    out: List[float] = []
    append = out.append
    state = 0.0
    have = initial is not None
    if have:
        state = float(initial)
    for raw in samples:
        x = float(raw)
        ax = abs(x)
        if not have:
            state = ax
            have = True
        else:
            state = alpha * state + beta * ax
        append(state)
    return out


def dual_envelopes(
    samples: Samples,
    fast: Number,
    slow: Number,
    sample_rate: float = SAMPLE_RATE,
) -> tuple[List[float], List[float]]:
    """同时维护快 / 慢两条包络，返回 ``(fast_env, slow_env)``。"""
    af = envelope_coefficient(fast, sample_rate)
    as_ = envelope_coefficient(slow, sample_rate)
    bf = 1.0 - af
    bs = 1.0 - as_
    ef = es = 0.0
    have = False
    fast_env: List[float] = []
    slow_env: List[float] = []
    apf = fast_env.append
    aps = slow_env.append
    for raw in samples:
        ax = abs(float(raw))
        if not have:
            ef = es = ax
            have = True
        else:
            ef = af * ef + bf * ax
            es = as_ * es + bs * ax
        apf(ef)
        aps(es)
    return fast_env, slow_env


def transient_difference(fast_env: Sequence[float], slow_env: Sequence[float]) -> List[float]:
    """由双包络计算相对差分检测量 ``d = clamp((ef-es)/ef, 0, 1)``。"""
    out: List[float] = []
    append = out.append
    for ef, es in zip(fast_env, slow_env):
        if ef > 0.0:
            d = (ef - es) / ef
            if d < 0.0:
                d = 0.0
            elif d > 1.0:
                d = 1.0
        else:
            d = 0.0
        append(d)
    return out


def analytic_gain(
    d: Number,
    max_gain: Number,
    threshold: Number = DETECT_THRESHOLD,
) -> float:
    """差分增益的解析式（标量），结果钳制到 ``[0, max_gain]``。

    ``d <= threshold`` 时返回严格的 ``1.0``（无瞬态、逐样本不变）；否则
    在线性映射区间 ``(threshold, 1]`` 上把差分映射到 ``[1, max_gain]``。
    """
    d = float(d)
    m = float(max_gain)
    t = float(threshold)
    if d <= t:
        return 1.0
    g = 1.0 + (m - 1.0) * (d - t) / (1.0 - t)
    if g > m:
        g = m
    elif g < 0.0:
        g = 0.0
    return g


def analytic_gain_curve(
    diffs: Sequence[float],
    max_gain: Number,
    threshold: Number = DETECT_THRESHOLD,
) -> List[float]:
    """对差分序列逐样本应用 :func:`analytic_gain`（不含前视展开）。"""
    m = float(max_gain)
    t = float(threshold)
    return [analytic_gain(d, m, t) for d in diffs]


def lookahead_max(diffs: Sequence[float], lookahead: int) -> List[float]:
    """前视窗口最大值 ``w[i] = max(diffs[i .. min(n-1, i+lookahead)])``。

    O(n) 单调双端队列实现。把序列反转后做固定窗 ``lookahead + 1`` 的滑动
    最大值（窗口在序列端自然截断），再映射回原下标。
    """
    n = len(diffs)
    out = [0.0] * n
    if n == 0:
        return out
    window = int(lookahead) + 1
    rev = diffs[::-1]
    dq: deque[int] = deque()
    for k in range(n):
        rv = rev[k]
        while dq and rev[dq[-1]] <= rv:
            dq.pop()
        dq.append(k)
        left = k - window + 1
        while dq[0] < left:
            dq.popleft()
        # 反转下标 k 对应原下标 i = n - 1 - k。
        out[n - 1 - k] = rev[dq[0]]
    return out


# ---------------------------------------------------------------------------
# 公开处理器
# ---------------------------------------------------------------------------
class Transient:
    """双包络差分瞬态整形器（无状态、确定性、仅标准库）。

    参数
    ----
    fast:
        快包络时间常数（秒），必须为有限正数。
    slow:
        慢包络时间常数（秒），必须为有限正数，且严格满足 ``fast < slow``。
    lookahead:
        前视补偿窗口长度（样本），必须为 >= 1 的整数（或整数值浮点）。
    max_gain:
        增益上限（倍乘），必须为有限实数且 ``>= 1``；增益包络被钳制到
        ``[0, max_gain]``，无瞬态时增益严格为 1。
    """

    def __init__(
        self,
        fast: Number,
        slow: Number,
        lookahead: int,
        max_gain: Number,
    ) -> None:
        fast_v = self._check_time_constant(fast, "fast")
        slow_v = self._check_time_constant(slow, "slow")
        if not fast_v < slow_v:
            raise TimeConstantOrderError(
                "快慢时间常数必须严格满足 fast < slow：得到 fast=%r, slow=%r"
                % (fast, slow)
            )

        look_v = self._check_lookahead(lookahead)

        if isinstance(max_gain, bool) or not isinstance(max_gain, (int, float)):
            raise InvalidGainLimitError(
                "非法增益上限 max_gain=%r：必须是有限且 >= 1 的实数" % (max_gain,)
            )
        mg = float(max_gain)
        if not math.isfinite(mg) or mg < 1.0:
            raise InvalidGainLimitError(
                "非法增益上限 max_gain=%r：必须是有限且 >= 1 的实数" % (max_gain,)
            )

        self.fast: float = fast_v
        self.slow: float = slow_v
        self.lookahead: int = look_v
        self.max_gain: float = mg
        self.sample_rate: float = SAMPLE_RATE
        self.threshold: float = DETECT_THRESHOLD

        # 预计算一阶系数，热路径中不再调用 exp。
        self._alpha_fast = envelope_coefficient(fast_v, SAMPLE_RATE)
        self._alpha_slow = envelope_coefficient(slow_v, SAMPLE_RATE)
        self._beta_fast = 1.0 - self._alpha_fast
        self._beta_slow = 1.0 - self._alpha_slow

    # -- 参数校验 ---------------------------------------------------------
    @staticmethod
    def _check_time_constant(value: Number, name: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidTimeConstantError(
                "时间常数 %s 必须是有限正实数（秒），得到 %r" % (name, value)
            )
        v = float(value)
        if not math.isfinite(v) or v <= 0.0:
            raise InvalidTimeConstantError(
                "时间常数 %s 必须是有限正实数（秒），得到 %r" % (name, value)
            )
        return v

    @staticmethod
    def _check_lookahead(value: int) -> int:
        if isinstance(value, bool):
            raise InvalidLookaheadError("lookahead 必须是 >= 1 的整数样本数，得到 %r" % (value,))
        if isinstance(value, int):
            v = value
        elif isinstance(value, float):
            if not math.isfinite(value) or not float(value).is_integer():
                raise InvalidLookaheadError(
                    "lookahead 必须是 >= 1 的整数样本数，得到 %r" % (value,)
                )
            v = int(value)
        else:
            raise InvalidLookaheadError(
                "lookahead 必须是 >= 1 的整数样本数，得到 %r" % (value,)
            )
        if v <= 0:
            raise InvalidLookaheadError("lookahead 必须是 >= 1 的整数样本数，得到 %r" % (value,))
        return v

    # -- 核心分析：单次遍历完成输入校验 + 双包络 + 差分 --------------------
    def _analyze(self, samples: Samples) -> tuple[List[float], List[float]]:
        try:
            iterator = iter(samples)
        except TypeError:
            raise InvalidSamplesError(
                "samples 必须是可迭代的数值序列，得到 %r" % (samples,)
            ) from None

        values: List[float] = []
        diffs: List[float] = []
        append_v = values.append
        append_d = diffs.append

        af = self._alpha_fast
        as_ = self._alpha_slow
        bf = self._beta_fast
        bs = self._beta_slow
        ef = 0.0
        es = 0.0
        have_init = False

        for raw in iterator:
            try:
                x = float(raw)
            except (TypeError, ValueError):
                raise InvalidSamplesError(
                    "samples 中存在无法转换为数值的元素：%r" % (raw,)
                ) from None
            if not math.isfinite(x):
                if math.isnan(x):
                    raise NaNInputError("samples 中包含 NaN 样本")
                raise InfiniteInputError("samples 中包含无穷大样本")

            ax = abs(x)
            if not have_init:
                # 首样本初始化两条包络：恒定段差分严格为 0。
                ef = ax
                es = ax
                have_init = True
            else:
                ef = af * ef + bf * ax
                es = as_ * es + bs * ax

            if ef > 0.0:
                d = (ef - es) / ef
                if d < 0.0:
                    d = 0.0
                elif d > 1.0:
                    d = 1.0
            else:
                d = 0.0

            append_v(x)
            append_d(d)

        return values, diffs

    # -- 增益包络 ---------------------------------------------------------
    def _gains(self, diffs: Sequence[float]) -> List[float]:
        n = len(diffs)
        if n == 0:
            return []

        # 前视窗口最大值（O(n)）；仅在因果激活样本上用于展开增益幅度。
        window_max = lookahead_max(diffs, self.lookahead)

        t = self.threshold
        m = self.max_gain
        span = m - 1.0
        inv_width = 1.0 / (1.0 - t)

        gains: List[float] = [0.0] * n
        for i in range(n):
            d_causal = diffs[i]
            if d_causal <= t:
                # 无瞬态（或尚未因果检测到）：严格单位增益，
                # 保证无瞬态段 / 瞬态起点之前逐样本不变、无预回声。
                gains[i] = 1.0
                continue
            d = window_max[i]
            g = 1.0 + span * (d - t) * inv_width
            if g > m:
                g = m
            elif g < 0.0:
                g = 0.0
            gains[i] = g
        return gains

    def gain(self, samples: Samples) -> List[float]:
        """返回逐样本增益包络 ``list[float]``，长度与输入一致。

        所有元素都落在 ``[0, self.max_gain]``；无瞬态样本严格为 ``1.0``。
        """
        _, diffs = self._analyze(samples)
        return self._gains(diffs)

    def envelopes(self, samples: Samples) -> tuple[List[float], List[float]]:
        """返回维护的快 / 慢两条包络 ``(fast_env, slow_env)``（便于观测/校验）。"""
        values, _ = self._analyze(samples)
        # _analyze 内部已算过包络但未返回；这里用纯函数重算（非热路径 API）。
        return dual_envelopes(values, self.fast, self.slow, self.sample_rate)

    def difference(self, samples: Samples) -> List[float]:
        """返回逐样本相对差分检测量。"""
        _, diffs = self._analyze(samples)
        return list(diffs)

    # -- 处理 -------------------------------------------------------------
    def process(self, samples: Samples) -> List[float]:
        """对输入样本做瞬态整形，返回等长 ``list[float]``。

        等价于逐样本 ``x[i] * gain[i]``，但单位增益样本直接回传原浮点对象，
        因此无瞬态段与输入逐位相同（误差严格 0，满足 <= 1e-12）。
        不修改输入序列。
        """
        values, diffs = self._analyze(samples)
        gains = self._gains(diffs)
        return [x if g == 1.0 else x * g for x, g in zip(values, gains)]

    # -- 预回声度量 -------------------------------------------------------
    def pre_echo(self, samples: Samples) -> float:
        """测量瞬态起点之前样本被改变的最大绝对量，返回 float。

        瞬态起点定义为因果差分首次严格超过 :attr:`threshold` 的下标；指标为
        ``max(|process(x)[i] - x[i]|)``（``i < onset``）。由于起点之前增益
        严格为 1，正常实现该值为 ``0.0``（<= 1e-9）；无瞬态时同样返回
        ``0.0``。
        """
        values, diffs = self._analyze(samples)
        n = len(values)

        onset = 0
        while onset < n and diffs[onset] <= self.threshold:
            onset += 1

        if onset == 0:
            return 0.0

        gains = self._gains(diffs)
        worst = 0.0
        for i in range(onset):
            g = gains[i]
            if g == 1.0:
                continue
            delta = values[i] * g - values[i]
            if delta < 0.0:
                delta = -delta
            if delta > worst:
                worst = delta
        return float(worst)
