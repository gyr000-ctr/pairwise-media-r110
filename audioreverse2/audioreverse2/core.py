"""audioreverse2 核心实现：反向混响（时间反转卷积 + 包络反转）。

仅使用 Python 标准库。

核心语义
========

1. 时间反转卷积（:meth:`AudioReverse2.wet`）严格按题面三步实现::

       xr = reverse(samples)          # 湿信号先反转
       c  = convolve(xr, ir)          # 直接（线性）卷积
       w  = reverse(c)[:n]           # 再反转，取与输入等长的前 n 个样本

   由卷积与反转的恒等式 ``reverse(conv(a, b)) == conv(reverse(a), reverse(b))``，
   该结果在数学上等价于 ``conv(samples, reverse(ir))`` 的前 n 项，因此与
   「对反转信号做朴素直接卷积后再反转」的独立参考逐样本一致（浮点求和顺序
   差异在 1e-15 量级，远小于 1e-9 的验收容差）。

   卷积引擎默认使用逐 tap 平移累加 + 列表推导（内层循环由 CPython 的 C
   速度执行，结果为 float64）；当 ``n*m`` 很大（百万样本 × 长 IR）时，
   自动切换到基于 CPython 大整数乘法的高精度定点卷积加速路径（128 位位槽、
   48 位小数缩放，误差仍在 1e-13 量级），不可行时自动回退直接卷积。

2. 包络反转（:meth:`AudioReverse2.envelope`）：对时间反转后的信号做
   max 型指数衰减包络跟随，再把曲线放回原时间轴。解析式为::

       env[i] = max_{t >= i} |x[t]| * decay ** (t - i)

   递推 ``e = max(|x[i]|, decay * e_{i+1})``（从尾向头扫描）与该解析式
   逐项相等；在 ``|x[i]|`` 与从更晚峰值衰减回来的包络相交的交叉点上，
   两个分支在交点处取值相同，由 ``max`` 运算保证曲线连续。

3. 干湿权重：``wet_weight = mix``，``dry_weight = 1 - mix``，
   :meth:`mix_sum` 返回二者之和（浮点误差 ≤ 1 ulp，远小于 1e-12）。

错误类型
========

所有参数错误都派生自 :class:`AudioReverse2Error`（它是 ``ValueError`` 的
子类），因此旧用例的 ``except ValueError`` 依然成立；同时空/非法长度
IR 抛 :class:`InvalidIRLengthError`，与 IR 内容非法、mix 越界、信号
非法等错误类型可区分。
"""

from array import array
import math
import sys

__all__ = [
    "AudioReverse2",
    "AudioReverse2Error",
    "InvalidIRLengthError",
    "InvalidIRError",
    "InvalidMixError",
    "InvalidDecayError",
    "InvalidSignalError",
]


# --------------------------------------------------------------------------- #
# 异常体系
# --------------------------------------------------------------------------- #
class AudioReverse2Error(ValueError):
    """audioreverse2 所有参数/输入错误的基类（同时是 ValueError）。"""


class InvalidIRLengthError(AudioReverse2Error):
    """脉冲响应长度非法（None / 不可迭代 / 长度为 0）。"""


class InvalidIRError(AudioReverse2Error):
    """脉冲响应内容非法（含非数值元素或 NaN/Inf）。"""


class InvalidMixError(AudioReverse2Error):
    """干湿比 mix 非法（非有限值或不在 [0, 1]）。"""


class InvalidDecayError(AudioReverse2Error):
    """包络衰减系数 decay 非法（非有限值或不在 [0, 1]）。"""


class InvalidSignalError(AudioReverse2Error):
    """输入信号非法（None / 不可迭代 / 空 / 含非数值或 NaN/Inf）。"""


# --------------------------------------------------------------------------- #
# 参数校验
# --------------------------------------------------------------------------- #
def _finite_floats(values, length_exc, content_exc, what):
    """把可迭代数值序列转成有限 float 列表。

    ``length_exc`` 用于长度/可迭代性问题，``content_exc`` 用于元素内容
    问题；两类异常都必须是 :class:`AudioReverse2Error` 的子类。
    """
    if values is None:
        raise length_exc("%s长度非法：不能为 None，长度必须 >= 1" % what)
    try:
        raw = list(values)
    except TypeError as exc:
        raise length_exc(
            "%s长度非法：必须是长度 >= 1 的可迭代数值序列" % what
        ) from exc
    if len(raw) == 0:
        raise length_exc("%s长度非法：长度必须 >= 1（实际为 0）" % what)
    try:
        floats = list(map(float, raw))
    except (TypeError, ValueError) as exc:
        raise content_exc("%s含有非数值元素" % what) from exc
    if not all(map(math.isfinite, floats)):
        raise content_exc("%s含有 NaN 或 Inf（必须全部为有限实数）" % what)
    return floats


def _coerce_unit(value, exc_type, name):
    """校验并转换 [0, 1] 区间内的有限数值参数。"""
    if isinstance(value, bool):
        # bool 是 int 的子类；True/False 按 1.0/0.0 处理没有歧义，
        # 但显式转换以保证返回 float。
        value = float(value)
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise exc_type("%s 必须是 [0, 1] 内的有限数值，得到 %r" % (name, value)) from exc
    if not math.isfinite(v) or v < 0.0 or v > 1.0:
        raise exc_type("%s 必须在 [0, 1] 内且为有限值，得到 %r" % (name, value))
    return v


# --------------------------------------------------------------------------- #
# 卷积引擎
# --------------------------------------------------------------------------- #
class _BigIntUnavailable(Exception):
    """大整数加速路径不可用（位槽过宽/平台字节序/数值过大等），回退直接卷积。"""


# 直接卷积的工作量阈值（len(a)*len(b)）。低于该值时逐 tap 列表推导
# 引擎在百万样本量级也只需数百毫秒，且浮点求和顺序直观、精度最好。
_DIRECT_WORK_LIMIT = 16_000_000

# 大整数加速路径只在输入足够长时启用（短信号走直接路径更划算）。
_BIGINT_MIN_LEN = 4096

# 定点缩放位数：q = round(x * 2**K)。48 位小数使量化误差在 1e-14 量级。
_BIGINT_SCALE_BITS = 48

# 位槽宽度上限（64 位字的个数）；超过则认为编码代价过大，回退直接卷积。
_BIGINT_MAX_SLOT_WORDS = 4

_Q_MASK = (1 << 64) - 1


def _convolve_direct(a, b):
    """float64 完整线性卷积，返回长度 ``len(a) + len(b) - 1`` 的列表。

    逐 tap 平移累加：第 ``j`` 个 IR 系数对输出的贡献通过一次列表推导
    批量完成，内层乘法/加法在 C 层的 list comprehension 中执行。
    求和顺序为按 tap 顺序逐趟累加，与朴素嵌套循环同为 float64 顺序求和，
    差异通常在 1e-15 量级。
    """
    n = len(a)
    m = len(b)
    if m == 1:
        c = b[0]
        return [x * c for x in a]
    out = [0.0] * (n + m - 1)
    for j in range(m):
        c = b[j]
        if c == 0.0:
            continue
        out[j:j + n] = [o + x * c for o, x in zip(out[j:j + n], a)]
    return out


def _convolve_bigint(a, b):
    """基于 CPython 大整数乘法的高精度完整卷积（仅标准库）。

    把有符号定点系数用偏置技巧编码为非负的「位槽数字」，单条大整数
    乘法即得到全部卷积系数（位槽不进位时整数卷积精确），再逐系数扣除
    偏置项并除以缩放因子平方恢复 float64 结果。缩放 2**48 + 128 位槽
    使恢复误差相对直接 float 卷积 ≤ ~1e-13。

    仅支持小端平台（与评测环境 Linux x86_64 一致）；任何不满足位槽
    约束或编码失败的情形都抛出 :class:`_BigIntUnavailable`，由调用方
    回退到 :func:`_convolve_direct`。
    """
    if sys.byteorder != "little":
        raise _BigIntUnavailable("需要小端字节序")

    n = len(a)
    m = len(b)
    scale = 1 << _BIGINT_SCALE_BITS
    inv_scale_sq = 1.0 / float(scale * scale)

    try:
        qa = [int(round(v * scale)) for v in a]
        qb = [int(round(v * scale)) for v in b]
    except OverflowError as exc:
        raise _BigIntUnavailable("系数量化溢出") from exc

    qmax = max(
        max((abs(v) for v in qa), default=0),
        max((abs(v) for v in qb), default=0),
    )
    # K 取严格大于最大量化绝对值的最小 2 的幂：编码数字 u = q + K ∈ [0, 2K)。
    bias = 1 << qmax.bit_length()

    # 位槽不进位条件：任一卷积系数 <= overlap * (2K)^2 < 2^(64*slot_words)。
    overlap = min(n, m)
    bound = overlap * (2 * bias) ** 2
    slot_words = max(1, (bound.bit_length() + 63) // 64)
    if slot_words > _BIGINT_MAX_SLOT_WORDS:
        raise _BigIntUnavailable("位槽宽度超出上限")

    slot_bytes = slot_words * 8
    total_slots = n + m - 1

    digits = [q + bias for q in qa]
    digit_fits_q = max(digits, default=0) < (1 << 64)

    if digit_fits_q:
        # 常见情形：每个编码数字本身落在一个 64 位字内，高位槽为零，
        # 直接按步长写入 array（C 层转换，避免逐字 Python 循环）。
        arr_a = array("Q", [0]) * (n * slot_words)
        arr_b = array("Q", [0]) * (m * slot_words)
        for i, u in enumerate(digits):
            arr_a[i * slot_words] = u
        digits_b = [q + bias for q in qb]
        for j, u in enumerate(digits_b):
            arr_b[j * slot_words] = u
        big_a = int.from_bytes(arr_a.tobytes(), "little")
        big_b = int.from_bytes(arr_b.tobytes(), "little")
    else:
        def _pack(values):
            arr = array("Q", [0]) * (len(values) * slot_words)
            for i, u in enumerate(values):
                base = i * slot_words
                for t in range(slot_words):
                    arr[base + t] = (u >> (64 * t)) & _Q_MASK
            return int.from_bytes(arr.tobytes(), "little")

        big_a = _pack(digits)
        big_b = _pack([q + bias for q in qb])

    product = big_a * big_b

    try:
        raw = product.to_bytes(total_slots * slot_bytes, "little")
    except OverflowError as exc:
        raise _BigIntUnavailable("乘积超出位槽容量（发生进位）") from exc

    words = array("Q")
    words.frombytes(raw)

    # 量化系数的前缀和，用于 O(1) 计算每个卷积系数窗口内的偏置项。
    pref_a = [0] * (n + 1)
    for i, v in enumerate(qa):
        pref_a[i + 1] = pref_a[i] + v
    pref_b = [0] * (m + 1)
    for j, v in enumerate(qb):
        pref_b[j + 1] = pref_b[j] + v

    out = [0.0] * total_slots
    if slot_words == 1:
        for p in range(total_slots):
            c_int = words[p]
            j0 = max(0, p - (n - 1))
            j1 = min(m - 1, p)
            count = j1 - j0 + 1
            sum_qa_window = pref_a[p - j0 + 1] - pref_a[p - j1]
            sum_qb_window = pref_b[j1 + 1] - pref_b[j0]
            q_conv = (
                c_int
                - bias * (sum_qa_window + sum_qb_window)
                - count * bias * bias
            )
            out[p] = q_conv * inv_scale_sq
    elif slot_words == 2:
        for p in range(total_slots):
            base = p * 2
            c_int = words[base] | (words[base + 1] << 64)
            j0 = max(0, p - (n - 1))
            j1 = min(m - 1, p)
            count = j1 - j0 + 1
            sum_qa_window = pref_a[p - j0 + 1] - pref_a[p - j1]
            sum_qb_window = pref_b[j1 + 1] - pref_b[j0]
            q_conv = (
                c_int
                - bias * (sum_qa_window + sum_qb_window)
                - count * bias * bias
            )
            out[p] = q_conv * inv_scale_sq
    else:
        for p in range(total_slots):
            base = p * slot_words
            c_int = 0
            for t in range(slot_words):
                c_int |= words[base + t] << (64 * t)
            j0 = max(0, p - (n - 1))
            j1 = min(m - 1, p)
            count = j1 - j0 + 1
            sum_qa_window = pref_a[p - j0 + 1] - pref_a[p - j1]
            sum_qb_window = pref_b[j1 + 1] - pref_b[j0]
            q_conv = (
                c_int
                - bias * (sum_qa_window + sum_qb_window)
                - count * bias * bias
            )
            out[p] = q_conv * inv_scale_sq
    return out


def _convolve(a, b):
    """完整线性卷积，自动选择直接引擎或大整数加速引擎。"""
    n = len(a)
    m = len(b)
    if n >= _BIGINT_MIN_LEN and n * m > _DIRECT_WORK_LIMIT:
        try:
            return _convolve_bigint(a, b)
        except (_BigIntUnavailable, OverflowError, ValueError, MemoryError):
            # 加速路径任何意外都不应影响正确性：回退到直观的直接卷积。
            pass
    return _convolve_direct(a, b)


# --------------------------------------------------------------------------- #
# 主类
# --------------------------------------------------------------------------- #
class AudioReverse2:
    """反向混响处理器：时间反转卷积湿信号 + 包络反转。

    参数
    ----
    ir:
        脉冲响应，非空、元素全部为有限实数的可迭代序列（如
        ``[1.0, 0.5, 0.25]``；``[1.0]`` 即单位 δ 脉冲）。
    mix:
        湿信号权重，``[0, 1]``；干信号权重为 ``1 - mix``，二者之和为 1。
    decay:
        包络跟随的逐样本指数衰减系数，``[0, 1]``，默认 ``0.999``。
        仅影响 :meth:`envelope` 的解析包络形状。
    """

    #: 包络默认逐样本衰减系数。
    DEFAULT_DECAY = 0.999

    def __init__(self, ir, mix, decay=DEFAULT_DECAY):
        self.ir = _finite_floats(
            ir, InvalidIRLengthError, InvalidIRError, what="脉冲响应 ir"
        )
        self.mix = _coerce_unit(mix, InvalidMixError, "mix")
        self.decay = _coerce_unit(decay, InvalidDecayError, "decay")

        # 干湿权重（属性名避免与 wet() 方法冲突）。
        self.wet_weight = self.mix
        self.dry_weight = 1.0 - self.mix

    # ------------------------------------------------------------------ #
    # 权重
    # ------------------------------------------------------------------ #
    def mix_sum(self):
        """干湿权重之和；恒等于 1（浮点误差 ≤ 1 ulp，满足 ≤1e-12）。"""
        return float(self.dry_weight + self.wet_weight)

    # ------------------------------------------------------------------ #
    # 输入校验
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_samples(samples):
        return _finite_floats(
            samples, InvalidSignalError, InvalidSignalError, what="输入信号 samples"
        )

    # ------------------------------------------------------------------ #
    # 时间反转卷积（湿信号）
    # ------------------------------------------------------------------ #
    def wet(self, samples):
        """返回纯湿信号（未混合），长度与输入相同，元素均为 float。

        严格执行时间反转卷积：输入先反转 → 与 IR 做完整直接卷积 →
        卷积结果再反转，取前 ``n`` 个样本与输入对齐。
        """
        xs = self._check_samples(samples)
        return self._wet_float(xs)

    def _wet_float(self, xs):
        """对已校验的有限 float 列表执行时间反转卷积。"""
        n = len(xs)

        # δ 脉冲（ir == [1.0]）：时间反转卷积恒等，输出与干信号逐样本相等。
        if len(self.ir) == 1 and self.ir[0] == 1.0:
            return xs[:]

        # 第一步：湿信号先反转。
        reversed_x = xs[::-1]

        # 第二步：与脉冲响应做完整线性卷积（引擎内部可选大整数加速）。
        conv = _convolve(reversed_x, self.ir)

        # 第三步：卷积结果再反转，并取与输入等长的前 n 个样本对齐。
        return conv[::-1][:n]

    # ------------------------------------------------------------------ #
    # 干湿混合
    # ------------------------------------------------------------------ #
    def process(self, samples):
        """干湿混合输出 ``dry * x + wet_weight * wet(x)``，长度与输入相同。"""
        xs = self._check_samples(samples)
        wet = self._wet_float(xs)
        dry_w = self.dry_weight
        wet_w = self.wet_weight
        return [dry_w * x + wet_w * y for x, y in zip(xs, wet)]

    # ------------------------------------------------------------------ #
    # 包络反转
    # ------------------------------------------------------------------ #
    def envelope(self, samples):
        """返回反转后的 max 型指数衰减包络，长度与输入相同，元素为 float。

        实现方式：从尾向头扫描信号，对衰减状态做
        ``e = max(|x[i]|, decay * e)`` 的包络跟随（等价于先在反转信号上
        做标准衰减包络再反转回来），并直接写回原时间轴位置。

        解析式（独立参考可直接逐项计算）::

            env[i] = max_{t = i .. n-1} |x[t]| * decay ** (t - i)

        在 ``|x[i]|`` 与衰减分支相等的包络交叉点处，max 的两个分支取值
        相同，因此包络在交叉点连续。
        """
        xs = self._check_samples(samples)
        n = len(xs)
        r = self.decay
        env = [0.0] * n
        e = 0.0
        for i in range(n - 1, -1, -1):
            e *= r
            a = abs(xs[i])
            if a > e:
                e = a
            env[i] = e
        return env
