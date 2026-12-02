"""audioshifter 核心 API：希尔伯特解析信号 + 单边带（SSB）移频。

数学流程（对实输入 x[n]，采样率 rate，移频量 shift_hz）：

1. 对长度 n 的实信号直接做 n 点 FFT 得 X[k]（任意 n，不补零、不改长度）；
2. 用频域阶跃掩膜构造解析信号 z[n] = x[n] + j·H{x[n]}：
   直流/奈奎斯特 bin 保持 ×1，正频 bin ×2，负频 bin 置零
   （等价于希尔伯特变换，与 numpy FFT 掩膜 / scipy.signal.hilbert 同构）；
3. 单边带调制 y[n] = Re{ z[n] · exp(j·2π·shift_hz·n/rate) }。
   shift_hz > 0 为上边带（频谱整体上移），shift_hz < 0 为下边带，
   两者的正频谱互为平移镜像；
4. 输出为与输入等长的实信号（Python list[float]）。

FFT 内核见 :mod:`audioshifter._fft`，全部基于 Python 标准库
（运行时编译的 C 内核 / FFTW3 ctypes / 纯 Python 三级回退）。
"""

import math
from array import array

from ._fft import BACKEND, all_finite, fft_1d

__all__ = ["AudioShifter", "BACKEND"]


def _is_real_number(v):
    # 布尔是 int 子类，但语义上不是采样率/移频量，显式排除
    return isinstance(v, (int, float)) and not isinstance(v, bool)


class AudioShifter:
    """单边带移频器。

    Parameters
    ----------
    rate:
        采样率（Hz），必须为正数。
    shift_hz:
        移频量（Hz）。正值上移、负值下移、0 为恒等；
        绝对值不得超过奈奎斯特频率 ``rate/2``（等于边界允许）。
    """

    def __init__(self, rate, shift_hz):
        if not _is_real_number(rate) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("rate must be a positive finite number")
        if not _is_real_number(shift_hz) or not math.isfinite(shift_hz):
            raise ValueError("shift_hz must be a finite number")
        nyquist = rate / 2.0
        if abs(shift_hz) > nyquist:
            raise ValueError(
                f"shift_hz={shift_hz} exceeds Nyquist {nyquist} Hz"
            )

        self.rate = float(rate)
        self.shift_hz = float(shift_hz)
        # 每个样本的弧度增量；shift=0 时 process 走恒等快路径
        self._omega = 2.0 * math.pi * self.shift_hz / self.rate

    # ------------------------------------------------------------------ #
    # 输入校验与 buffer 构造
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate(samples):
        """把输入转换为 float64 array 并校验。

        接受 list/tuple/array 以及任何可迭代的实数序列（含 numpy 数组等
        鸭子类型对象，本包不导入第三方库）；不修改调用方数据。
        返回 ``(vals: array('d'), n: int)``。
        """
        if isinstance(samples, (str, bytes, bytearray)):
            raise ValueError("samples must be a sequence of real numbers")
        try:
            vals = array("d", samples)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("samples must be a sequence of real numbers")
        n = len(vals)
        if n == 0:
            raise ValueError("samples must not be empty")
        if not all_finite(vals):
            raise ValueError("samples must be finite (no NaN/Inf)")
        return vals, n

    @staticmethod
    def _pack(vals, n):
        """实序列 -> 交错复数 buffer（虚部 0），长度恰为 2n。"""
        buf = array("d", [0.0]) * (2 * n)
        buf[0::2] = vals
        return buf

    @staticmethod
    def _analytic_mask(buf, n):
        """频域阶跃掩膜：直流/奈奎斯特 ×1，正频 ×2，负频置 0。"""
        half = n >> 1
        for k in range(1, half):
            buf[2 * k] *= 2.0
            buf[2 * k + 1] *= 2.0
        if n > 1:
            for k in range(half + 1, n):
                buf[2 * k] = 0.0
                buf[2 * k + 1] = 0.0

    def _analytic_buffer(self, vals, n):
        """FFT -> 解析掩膜 -> IFFT，返回交错复数 buffer（已归一化）。"""
        buf = self._pack(vals, n)
        fft_1d(buf, n, inverse=False)
        self._analytic_mask(buf, n)
        fft_1d(buf, n, inverse=True)
        return buf

    # ------------------------------------------------------------------ #
    # 公共 API
    # ------------------------------------------------------------------ #
    def analytic(self, samples):
        """解析信号 z[n] = x[n] + j·H{x[n]}。

        返回与输入等长的 list，元素为标准库 :class:`complex`。
        """
        vals, n = self._validate(samples)
        buf = self._analytic_buffer(vals, n)
        return [complex(buf[2 * k], buf[2 * k + 1]) for k in range(n)]

    def process(self, samples):
        """对实信号做单边带移频，返回等长 list[float]（仍为实信号）。"""
        vals, n = self._validate(samples)

        # 移频量为 0：恒等（float64 逐位往返，误差严格为 0）
        if self.shift_hz == 0.0:
            return vals.tolist()

        buf = self._analytic_buffer(vals, n)

        # y[n] = Re{ z[n]·e^{jωn} } = a·cos(ωn) − b·sin(ωn)
        omega = self._omega
        out = [0.0] * n
        cos = math.cos
        sin = math.sin
        for k in range(n):
            angle = omega * k
            out[k] = buf[2 * k] * cos(angle) - buf[2 * k + 1] * sin(angle)
        return out

    def image_ratio(self, samples):
        """镜像分量相对主瓣的能量比（dB），量化单边带（SSB）抑制程度。

        对移频后的实信号加 Hann 窗后做 n 点 FFT（加窗把矩形窗的旁瓣
        泄漏压到 −60 dB 以下，使比值反映真实的镜像能量而非窗泄漏），在
        正频轴上以移频量 ``f0 = |shift_hz|`` 为界划分主瓣带与镜像带
        （实信号的正负频互为共轭，比较正频轴即可代表两侧边带）：

        * 上移（shift ≥ 0）：内容整体搬到 f0 之上，故 f ≥ f0 为主瓣带，
          f < f0 为被抑制的镜像带（即普通双边带调制会出现能量的位置）；
        * 下移（shift < 0）：关于奈奎斯特对称，f ≤ Nyquist−f0 为主瓣带，
          f > Nyquist−f0 为镜像带。

        返回 ``10·log10(E_image / E_main)``。理想 SSB（音调和移频都落在
        DFT 整数 bin 上）该值接近机器精度量级的负数；验收阈值为 −40 dB。
        """
        vals, n = self._validate(samples)
        shifted = self.process(samples)

        # Hann 窗（n==1 时窗系数取 1），抑制分析 FFT 的矩形窗泄漏
        out_vals = array("d")
        append = out_vals.append
        if n == 1:
            append(float(shifted[0]))
        else:
            inv = 1.0 / (n - 1)
            for k, v in enumerate(shifted):
                win = 0.5 * (1.0 - math.cos(2.0 * math.pi * k * inv))
                append(float(v) * win)
        buf = self._pack(out_vals, n)
        fft_1d(buf, n, inverse=False)

        f0 = abs(self.shift_hz)
        nyquist = self.rate / 2.0
        half = n >> 1
        bin_hz = self.rate / n
        e_main = 0.0
        e_image = 0.0
        up = self.shift_hz >= 0.0
        for k in range(1, half):
            mag2 = buf[2 * k] * buf[2 * k] + buf[2 * k + 1] * buf[2 * k + 1]
            freq = k * bin_hz
            if up:
                if freq >= f0:
                    e_main += mag2
                else:
                    e_image += mag2
            else:
                if freq <= nyquist - f0:
                    e_main += mag2
                else:
                    e_image += mag2
        if e_main <= 0.0:
            return -300.0
        ratio = e_image / e_main
        if ratio <= 0.0:
            return -300.0
        return 10.0 * math.log10(ratio)
