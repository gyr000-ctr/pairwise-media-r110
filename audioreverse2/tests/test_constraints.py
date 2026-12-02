"""audioreverse2 题面硬性指标的独立回归测试（仅标准库 + pytest）。

与 ``test_core.py`` 的冒烟用例互补：这里用独立的朴素 O(n*m) 参考实现
和解析式逐项核对题面给出的全部数值/性能/报错约束：

* 时间反转卷积（先反转 → 卷积 → 再反转）与朴素直接卷积的反转结果
  逐样本一致（<= 1e-9），并等价于与反转 IR 的直接卷积；
* 包络反转与解析式 ``max_{t>=i} |x[t]| * decay**(t-i)`` 一致（<= 1e-9），
  且在包络交叉点连续（<= 1e-6）；
* 干湿权重和为 1（<= 1e-12）；
* IR 为 δ（[1.0]）时 wet 输出等于干信号（<= 1e-9）；
* 100 万样本 wet 耗时 <= 900 ms；
* 非法脉冲响应长度抛出可区分的异常类型（均为 ValueError 子类）。

参考实现全部在本文件内独立编写，不调用被测模块的卷积/包络函数。
"""

import math
import random
import time

import pytest

import audioreverse2
from audioreverse2 import (
    AudioReverse2,
    InvalidDecayError,
    InvalidIRLengthError,
    InvalidIRError,
    InvalidMixError,
    InvalidSignalError,
)

IR = [1.0, 0.5, 0.25]


def _sig(n=512):
    """与 test_core.py 相同的确定性周期信号（幅值 <= 0.1）。"""
    return [0.1 * ((i * 7) % 31) / 31.0 for i in range(n)]


def _naive_conv(a, b):
    """独立的朴素完整线性卷积（外层 a、内层 b，逐样本累加）。"""
    n, m = len(a), len(b)
    out = [0.0] * (n + m - 1)
    for i, av in enumerate(a):
        for j, bv in enumerate(b):
            out[i + j] += av * bv
    return out


def _max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


# --------------------------------------------------------------------------- #
# 1. 时间反转卷积
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n,m", [(1, 1), (2, 1), (3, 3), (7, 5),
                                 (64, 64), (512, 3), (1000, 64), (300, 500)])
def test_time_reversal_conv_matches_direct_reversal(n, m):
    rng = random.Random(1000 + n * 31 + m)
    x = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    ir = [rng.uniform(-1.0, 1.0) for _ in range(m)]

    got = AudioReverse2(ir, 0.5).wet(x)

    # 独立参考：对「先反转的湿信号」做朴素直接卷积，再整体反转、取前 n。
    ref = _naive_conv(x[::-1], ir)[::-1][:n]

    assert len(got) == n
    assert all(type(v) is float for v in got)
    assert _max_abs_diff(got, ref) <= 1e-9


def test_time_reversal_conv_matches_analytic_reversed_ir():
    # 恒等式：reverse(conv(reverse(x), ir))[:n] == conv(x, reverse(ir))[:n]
    x = _sig(768)
    got = AudioReverse2(IR, 0.5).wet(x)
    analytic = _naive_conv(x, IR[::-1])[: len(x)]
    assert _max_abs_diff(got, analytic) <= 1e-9


def test_wet_deterministic_and_does_not_mutate_input():
    x = _sig(1024)
    snap = x[:]
    obj = AudioReverse2(IR, 0.5)
    y1 = obj.wet(x)
    y2 = obj.wet(x)
    assert y1 == y2
    assert x == snap
    assert y1 is not y2


def test_bigint_accelerator_matches_direct_engine():
    # 大整数加速引擎（长工作负载路由使用）必须与 float 直接卷积一致。
    from audioreverse2.core import _convolve_bigint, _convolve_direct

    rng = random.Random(5)
    n, m = 8192, 128
    a = [rng.uniform(-1.0, 1.0) for _ in range(n)]
    b = [rng.uniform(-1.0, 1.0) for _ in range(m)]
    fast = _convolve_bigint(a, b)
    direct = _convolve_direct(a, b)
    assert len(fast) == len(direct) == n + m - 1
    assert _max_abs_diff(fast, direct) <= 1e-9


# --------------------------------------------------------------------------- #
# 2. 包络反转
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("decay", [0.999, 0.99, 0.5, 0.0, 1.0])
def test_envelope_matches_analytic_formula(decay):
    x = _sig(300)
    got = AudioReverse2(IR, 0.5, decay=decay).envelope(x)

    analytic = []
    n = len(x)
    for i in range(n):
        best = 0.0
        for t in range(i, n):
            v = abs(x[t]) * decay ** (t - i)
            if v > best:
                best = v
        analytic.append(best)

    assert len(got) == n
    assert all(type(v) is float for v in got)
    assert _max_abs_diff(got, analytic) <= 1e-9


def test_envelope_default_uses_default_decay_and_matches():
    # 两参数构造（与验收冒烟用例一致）走默认 decay=0.999 的解析式。
    x = _sig(512)
    got = AudioReverse2(IR, 0.5).envelope(x)
    r = AudioReverse2.DEFAULT_DECAY
    assert r == 0.999
    analytic = [
        max(abs(x[t]) * r ** (t - i) for t in range(i, len(x)))
        for i in range(len(x))
    ]
    assert _max_abs_diff(got, analytic) <= 1e-9


def test_envelope_continuous_at_crossing():
    # 构造一个精确交叉点：末尾峰值 A 在索引 c 处的衰减贡献恰好等于
    # 放在 c 处的样本幅度，max 的两个分支在交点取值相同。
    decay = 0.999
    n, c, peak = 200, 120, 1.0
    x = [0.0] * n
    x[n - 1] = peak
    cross = peak * decay ** (n - 1 - c)
    x[c] = cross

    env = AudioReverse2([1.0], 0.5, decay=decay).envelope(x)

    branch_peak = peak * decay ** (n - 1 - c)
    branch_local = abs(x[c])
    assert abs(branch_peak - branch_local) <= 1e-6
    # 交点处包络与两个解析分支都一致。
    assert abs(env[c] - branch_peak) <= 1e-9
    # 交点前一个样本位于同一条指数衰减分支上（连续衔接）。
    assert abs(env[c - 1] - decay * env[c]) <= 1e-9


def test_envelope_deterministic_and_finite():
    x = _sig(256)
    obj = AudioReverse2(IR, 0.5)
    e1 = obj.envelope(x)
    e2 = obj.envelope(x)
    assert e1 == e2
    assert all(math.isfinite(v) and v >= 0.0 for v in e1)


# --------------------------------------------------------------------------- #
# 3. 干湿权重和
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mix", [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 0.123456789])
def test_mix_sum_equals_one(mix):
    obj = AudioReverse2(IR, mix)
    s = obj.mix_sum()
    assert isinstance(s, float)
    assert abs(s - 1.0) <= 1e-12


def test_process_matches_dry_wet_weights():
    x = _sig(128)
    for mix in (0.0, 0.25, 0.5, 1.0):
        obj = AudioReverse2(IR, mix)
        wet = obj.wet(x)
        out = obj.process(x)
        expected = [(1.0 - mix) * xi + mix * wi for xi, wi in zip(x, wet)]
        assert len(out) == len(x)
        assert _max_abs_diff(out, expected) <= 1e-12
    assert AudioReverse2(IR, 0.0).process(x) == x
    assert AudioReverse2(IR, 1.0).process(x) == AudioReverse2(IR, 1.0).wet(x)


# --------------------------------------------------------------------------- #
# 4. δ 脉冲恒等
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [1, 2, 3, 512, 5000])
def test_delta_ir_wet_equals_dry(n):
    x = _sig(n)
    out = AudioReverse2([1.0], 1.0).wet(x)
    assert len(out) == n
    assert _max_abs_diff(out, x) <= 1e-9
    assert out == x  # δ 快速路径逐样本（位）相等


def test_delta_ir_integer_and_other_mix():
    x = [1.0, 2.0, 3.0, 4.0]
    assert AudioReverse2([1], 0.5).wet(x) == [1.0, 2.0, 3.0, 4.0]
    # 任意 mix 下 process 对 δ IR 都退化为干信号。
    for mix in (0.0, 0.37, 1.0):
        assert AudioReverse2([1.0], mix).process(x) == x


# --------------------------------------------------------------------------- #
# 5. 性能：100 万样本 <= 900 ms
# --------------------------------------------------------------------------- #
def test_one_million_samples_under_900ms():
    n = 1_000_000
    x = _sig(n)
    obj = AudioReverse2(IR, 0.5)
    obj.wet(x[:10_000])  # 预热（构造/分支/缓存）

    elapsed = []
    for _ in range(3):
        t0 = time.perf_counter()
        y = obj.wet(x)
        elapsed.append(time.perf_counter() - t0)
    assert len(y) == n
    # 取最佳一次作为能力度量；每次都应远低于 900 ms 预算。
    assert min(elapsed) <= 0.9, f"wet 1M best={min(elapsed) * 1000:.0f} ms"
    assert max(elapsed) <= 0.9, f"wet 1M worst={max(elapsed) * 1000:.0f} ms"


def test_envelope_one_million_samples_reasonable():
    n = 1_000_000
    x = _sig(n)
    obj = AudioReverse2(IR, 0.5)
    t0 = time.perf_counter()
    env = obj.envelope(x)
    dt = time.perf_counter() - t0
    assert len(env) == n
    assert dt <= 0.9


# --------------------------------------------------------------------------- #
# 6. 非法脉冲响应长度 / 参数：可区分报错
# --------------------------------------------------------------------------- #
def test_empty_ir_raises_distinguishable_length_error():
    with pytest.raises(InvalidIRLengthError):
        AudioReverse2([], 0.5)
    # 同时满足旧用例的 except ValueError 约定。
    assert issubclass(InvalidIRLengthError, ValueError)


@pytest.mark.parametrize("bad_ir", [None, 1.0, ""])
def test_illegal_ir_length_variants(bad_ir):
    with pytest.raises(InvalidIRLengthError):
        AudioReverse2(bad_ir, 0.5)


def test_bad_ir_content_raises_ir_error():
    with pytest.raises(InvalidIRError):
        AudioReverse2([1.0, float("nan")], 0.5)
    with pytest.raises(InvalidIRError):
        AudioReverse2([1.0, float("inf")], 0.5)
    with pytest.raises(InvalidIRError):
        AudioReverse2([1.0, "not-a-number"], 0.5)


def test_bad_mix_raises_distinct_error():
    with pytest.raises(InvalidMixError):
        AudioReverse2(IR, 1.5)
    with pytest.raises(InvalidMixError):
        AudioReverse2(IR, -0.1)
    with pytest.raises(InvalidMixError):
        AudioReverse2(IR, float("nan"))
    assert issubclass(InvalidMixError, ValueError)


def test_bad_decay_raises_distinct_error():
    with pytest.raises(InvalidDecayError):
        AudioReverse2(IR, 0.5, decay=1.01)
    with pytest.raises(InvalidDecayError):
        AudioReverse2(IR, 0.5, decay=-0.2)


def test_bad_signal_raises_signal_error():
    obj = AudioReverse2(IR, 0.5)
    with pytest.raises(InvalidSignalError):
        obj.wet([])
    with pytest.raises(InvalidSignalError):
        obj.wet([float("nan")])
    with pytest.raises(InvalidSignalError):
        obj.envelope([float("inf")])
    with pytest.raises(InvalidSignalError):
        obj.wet(None)


def test_error_types_are_mutually_distinguishable():
    """题面要求「非法脉冲响应长度可区分报错」：类型层面可区分。"""
    cases = [
        (InvalidIRLengthError, lambda: AudioReverse2([], 0.5)),
        (InvalidIRError, lambda: AudioReverse2([float("nan")], 0.5)),
        (InvalidMixError, lambda: AudioReverse2(IR, 2.0)),
        (InvalidSignalError, lambda: AudioReverse2(IR, 0.5).wet([])),
    ]
    raised = []
    for exc_type, fn in cases:
        with pytest.raises(ValueError) as ei:
            fn()
        assert type(ei.value) is exc_type
        raised.append(type(ei.value))
    assert len(set(raised)) == 4
    # 包导出可用。
    assert audioreverse2.AudioReverse2 is AudioReverse2
