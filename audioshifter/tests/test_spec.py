"""题面硬性数值指标测试（仅用标准库，不依赖 numpy）。

覆盖：希尔伯特解析信号正确性、零移频恒等、±移频镜像对称、
镜像抑制 ≤ -40dB、实输入实输出、奈奎斯特边界与非法输入报错。
"""

import cmath
import math

import pytest

import audioshifter
from audioshifter import AudioShifter

RATE = 48000


def _dft(samples):
    """纯标准库 DFT（测试用，信号都很短）。"""
    n = len(samples)
    out = []
    for k in range(n):
        acc = 0.0j
        for j, v in enumerate(samples):
            acc += v * cmath.exp(-2j * math.pi * k * j / n)
        out.append(acc)
    return out


def _periodic_tone(n, bin_index, rate=RATE):
    """频率恰好落在 DFT 整数 bin 上的周期正弦（无频谱泄漏）。"""
    freq = bin_index * rate / n
    return [math.sin(2 * math.pi * freq * i / rate) for i in range(n)]


# --------------------------------------------------------------------------- #
# 解析信号
# --------------------------------------------------------------------------- #
def test_analytic_is_x_plus_hilbert_and_one_sided():
    n = 256
    x = _periodic_tone(n, 8)
    z = AudioShifter(RATE, 0.0).analytic(x)
    assert len(z) == n
    assert all(isinstance(v, complex) for v in z)
    # 实部恒等于原信号
    assert max(abs(v.real - xi) for v, xi in zip(z, x)) <= 1e-9
    # 解析信号频谱只含非负频率
    Z = _dft(z)
    half = n // 2
    neg_energy = sum(abs(Z[k]) ** 2 for k in range(half + 1, n))
    pos_energy = sum(abs(Z[k]) ** 2 for k in range(1, half))
    assert neg_energy <= 1e-12 * pos_energy


def test_analytic_dc_and_nyquist_preserved():
    n = 64
    x = [1.0] * n  # 纯直流
    z = AudioShifter(RATE, 0.0).analytic(x)
    assert max(abs(v.real - 1.0) for v in z) <= 1e-9
    assert max(abs(v.imag) for v in z) <= 1e-9


# --------------------------------------------------------------------------- #
# 零移频恒等
# --------------------------------------------------------------------------- #
def test_zero_shift_identity():
    x = [0.5 if (i // 8) % 2 == 0 else -0.5 for i in range(512)]
    y = AudioShifter(RATE, 0.0).process(x)
    assert y == x  # 逐位相同，误差严格为 0
    assert all(type(v) is float for v in y)


# --------------------------------------------------------------------------- #
# ±移频镜像对称（周期整数 bin 条件，机器精度）
# --------------------------------------------------------------------------- #
def test_plus_minus_shift_are_mirror_images():
    n = 512
    # 多音，频率都在整数 bin 上；移频量也取整数 bin
    t = range(n)
    x = [
        math.sin(2 * math.pi * (8 * RATE / n) * i / RATE)
        + 0.7 * math.sin(2 * math.pi * (20 * RATE / n) * i / RATE)
        + 0.4 * math.cos(2 * math.pi * (33 * RATE / n) * i / RATE)
        for i in t
    ]
    bins = 3
    f0 = bins * RATE / n
    yp = AudioShifter(RATE, f0).process(x)
    ym = AudioShifter(RATE, -f0).process(x)
    Yp, Ym = _dft(yp), _dft(ym)
    # 正频 bin 上，下移谱相对上移谱平移 2*bins 个 bin，幅度严格相等
    for k in range(1, n // 2):
        src = (k + 2 * bins) % n
        assert abs(abs(Ym[k]) - abs(Yp[src])) <= 1e-9


def test_mirror_target_bin_magnitude_single_tone():
    n = 512
    f0 = 3 * RATE / n
    x = _periodic_tone(n, 8)
    yp = AudioShifter(RATE, f0).process(x)
    ym = AudioShifter(RATE, -f0).process(x)
    Yp, Ym = _dft(yp), _dft(ym)
    # 上移目标 bin 11，下移目标 bin 5
    assert abs(abs(Yp[11]) - abs(Ym[5])) <= 1e-9


@pytest.mark.parametrize("n,bins", [(300, 3), (257, 3), (333, 2)])
def test_plus_minus_mirror_non_power_of_two(n, bins):
    # 任意长度（含素数长度，内核走 Bluestein/混合基数精确 n 点路径）下，
    # 整数 bin 周期输入 + 整数 bin 移频，± 移频谱平移镜像恒等仍 ≤ 1e-9。
    f0 = bins * RATE / n
    x = [
        math.sin(2 * math.pi * (8 * RATE / n) * i / RATE)
        + 0.7 * math.sin(2 * math.pi * (20 * RATE / n) * i / RATE)
        + 0.4 * math.cos(2 * math.pi * (33 * RATE / n) * i / RATE)
        for i in range(n)
    ]
    yp = AudioShifter(RATE, f0).process(x)
    ym = AudioShifter(RATE, -f0).process(x)
    Yp, Ym = _dft(yp), _dft(ym)
    worst = 0.0
    for k in range(1, n // 2):
        src = (k + 2 * bins) % n
        worst = max(worst, abs(abs(Ym[k]) - abs(Yp[src])))
    assert worst <= 1e-9, worst


# --------------------------------------------------------------------------- #
# 镜像抑制 ≤ -40 dB
# --------------------------------------------------------------------------- #
def test_image_suppression_integer_bin_shift():
    n = 512
    x = _periodic_tone(n, 8)
    f0 = 2 * RATE / n  # 整数 bin 移位 -> 理想抑制
    ratio = AudioShifter(RATE, f0).image_ratio(x)
    assert isinstance(ratio, float)
    assert ratio <= -40.0


def test_image_suppression_periodic_signals_fractional_shift():
    n = 512
    square = [0.5 if (i // 8) % 2 == 0 else -0.5 for i in range(n)]
    tone = _periodic_tone(n, 8)
    for sig in (square, tone):
        ratio = AudioShifter(RATE, 100.0).image_ratio(sig)
        assert ratio <= -40.0


def test_image_suppression_projection_metric_long_tone():
    # 长周期单音 + 分数移频：用复指数投影（SSB 抑制标准测法）
    n = 8192
    fc = 8 * RATE / n
    f0 = 100.0
    x = _periodic_tone(n, 8)
    y = AudioShifter(RATE, f0).process(x)

    def projection(freq):
        acc = 0.0j
        for i, v in enumerate(y):
            acc += v * cmath.exp(-2j * math.pi * freq * i / RATE)
        return abs(acc) / n

    wanted = projection(fc + f0)
    image = projection(fc - f0)  # 普通双边带会在此处放等幅能量
    assert 20 * math.log10(image / wanted) <= -40.0


def test_ssb_suppresses_where_double_sideband_has_energy():
    # 同一周期单音：SSB 在镜像频率（fc-f0）处应几乎无能量，
    # 而普通双边带环形调制在该处必然有与目标等幅的分量。
    n = 8192
    fc = 8 * RATE / n
    f0 = 100.0
    x = _periodic_tone(n, 8)
    ssb_y = AudioShifter(RATE, f0).process(x)
    dsb_y = [v * math.cos(2 * math.pi * f0 * i / RATE) for i, v in enumerate(x)]

    def projection(y, freq):
        acc = 0.0j
        for i, v in enumerate(y):
            acc += v * cmath.exp(-2j * math.pi * freq * i / RATE)
        return abs(acc) / n

    # DSB：目标与镜像近似等幅（比值约 0 dB；投影泄漏使短窗下略有偏差）
    dsb_contrast = projection(dsb_y, fc - f0) / projection(dsb_y, fc + f0)
    assert abs(dsb_contrast - 1.0) < 0.05
    # SSB：镜像相对目标至少低 40 dB
    ssb_contrast = projection(ssb_y, fc - f0) / projection(ssb_y, fc + f0)
    assert 20 * math.log10(ssb_contrast) <= -40.0


# --------------------------------------------------------------------------- #
# 实输入实输出 / 长度保持 / 不修改输入
# --------------------------------------------------------------------------- #
def test_output_is_real_and_same_length():
    x = [0.5 if (i // 8) % 2 == 0 else -0.5 for i in range(333)]  # 非 2 幂
    y = AudioShifter(RATE, 100.0).process(x)
    assert isinstance(y, list)
    assert len(y) == len(x)
    assert all(type(v) is float and math.isfinite(v) for v in y)


def test_does_not_mutate_input():
    x = [0.5 if (i // 8) % 2 == 0 else -0.5 for i in range(64)]
    snapshot = list(x)
    AudioShifter(RATE, 100.0).process(x)
    assert x == snapshot


# --------------------------------------------------------------------------- #
# 非法参数可区分报错
# --------------------------------------------------------------------------- #
def test_shift_beyond_nyquist_raises():
    with pytest.raises(ValueError):
        AudioShifter(RATE, RATE / 2 + 1.0)
    with pytest.raises(ValueError):
        AudioShifter(RATE, -(RATE / 2 + 1.0))


def test_shift_at_nyquist_allowed():
    AudioShifter(RATE, RATE / 2)
    AudioShifter(RATE, -RATE / 2)


def test_bad_rate_raises():
    with pytest.raises(ValueError):
        AudioShifter(0, 100.0)
    with pytest.raises(ValueError):
        AudioShifter(-48000, 100.0)


def test_nan_shift_raises():
    with pytest.raises(ValueError):
        AudioShifter(RATE, float("nan"))


def test_empty_and_nonfinite_samples_raise():
    shifter = AudioShifter(RATE, 100.0)
    with pytest.raises(ValueError):
        shifter.process([])
    with pytest.raises(ValueError):
        shifter.process([1.0, float("nan"), 2.0])
    with pytest.raises(ValueError):
        shifter.process([1.0, float("inf")])
    with pytest.raises(ValueError):
        shifter.analytic([1 + 2j])
