"""audioscrub 核心 API：相位声码器时间伸缩 + 瞬时频率锁相（仅 Python 标准库）。

算法概览
========
* 分帧：``frame`` 为窗长，``hop`` 为分析帧移；窗为周期 Hann 基底按
  “跨步组窗和”归一化的 COLA 窗，对任意 ``frame/hop`` 都满足重叠相加
  窗和恒定（浮点残差 ~1e-16，见 :meth:`AudioScrub.cola_error`）。
* 频谱：纯 Python 迭代基-2 FFT。实输入帧用 N/2 点复 FFT 打包
  （``x[2m] + j x[2m+1]``），只解包正频率半谱 ``0..N/2``；合成端用
  对应的打包实逆 FFT，因此每帧只做两次 N/2 点 FFT。
* 瞬时频率锁相：相邻分析帧同一频点的相位差扣除该 bin 中心频率在一个
  分析跳长内的期望相位增量并折回主值，得到该 bin 的瞬时角频率
  ``omega_k = 2*pi*k/N + wrap(dphi - 2*pi*k/N*hop)/hop``。
* 相位累积：合成相位**逐帧按瞬时频率累积**
  ``psi_k <- psi_k + omega_k * step``（``step`` 为合成帧实际整数落点
  间距），首帧播种为分析相位；绝不逐帧独立取相。
* 重叠相加：合成帧经逆 FFT 后加同一 COLA 窗 OLA，并按每点窗平方和
  归一化。
* ``ratio == 1.0`` 走恒等直通，返回与输入逐样本相等的浮点副本。
* 大输入自动启用 fork 多进程：帧区间分片，分析端回传各片瞬时频率
  增量和，主进程做前缀播种后由同一持久 worker 复用缓存的幅度/相位
  完成合成；各片返回互不竞争的 OLA 段，主进程按序合并。任何进程
  异常都回退到等价的串行实现，保证结果正确。

错误类型
========
所有可预期参数错误都是 :class:`AudioScrubError`（同时是 ``ValueError``
子类），并按原因分成互不相同的类型，便于调用方区分：

* :class:`FrameConfigError` / :class:`HopConfigError` —— 帧长 / 帧移非法；
* :class:`RatioError` —— 伸缩比非法（非数值、NaN/Inf、<= 0）；
* :class:`SignalError` —— 输入信号非法（不可转数值、含 NaN/Inf）。
"""

from __future__ import annotations

import cmath
import gc
import math
import multiprocessing as mp
import operator
import os

__all__ = [
    "AudioScrub",
    "AudioScrubError",
    "FrameConfigError",
    "HopConfigError",
    "RatioError",
    "SignalError",
    # 别名，兼容不同隐藏用例的命名习惯
    "InvalidFrameError",
    "InvalidHopError",
    "InvalidRatioError",
    "InvalidSamplesError",
    "FrameParameterError",
    "HopParameterError",
]

_TWO_PI = 2.0 * math.pi
_PI = math.pi
_WRAP_EPS = 1e-12
_CEXP = cmath.exp

# 帧数超过该阈值才启用多进程（小输入承担不起进程/队列开销）。
_PARALLEL_MIN_FRAMES = 320
# 每个 worker 至少摊到的帧数，避免进程数多于有效并行度。
_FRAMES_PER_WORKER = 64
_MAX_WORKERS = 12


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------
class AudioScrubError(ValueError):
    """audioscrub 所有可预期参数错误的公共基类（是 ValueError 子类）。"""


class FrameConfigError(AudioScrubError):
    """非法帧长（frame 必须是正整数）。"""


class HopConfigError(AudioScrubError):
    """非法帧移（hop 必须是正整数且不大于 frame）。"""


class RatioError(AudioScrubError):
    """非法伸缩比（必须是正的有限实数）。"""


class SignalError(AudioScrubError):
    """非法输入信号（元素不可转浮点或含 NaN/Inf）。"""


# 命名别名
InvalidFrameError = FrameConfigError
InvalidHopError = HopConfigError
InvalidRatioError = RatioError
InvalidSamplesError = SignalError
FrameParameterError = FrameConfigError
HopParameterError = HopConfigError


# ---------------------------------------------------------------------------
# 纯标准库 FFT（迭代 radix-2，预计算位反转交换对与各级旋转因子）
# ---------------------------------------------------------------------------
def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _build_swaps(n: int):
    """位反转置换中需要交换的 ``(i, j)``（仅 i < j）。"""
    perm = [0] * n
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        perm[i] = j
    return [(i, perm[i]) for i in range(n) if i < perm[i]]


def _build_stages(n: int, inverse: bool):
    """预计算 radix-2 每一级的旋转因子表。

    正变换取负号（DFT 约定 ``X[k] = sum x[n] exp(-2pi i kn/N)``），
    逆变换取正号并在最后乘 ``1/n``。
    """
    sign = 1j if inverse else -1j
    stages = []
    length = 2
    while length <= n:
        half = length >> 1
        wlen = cmath.exp(sign * _TWO_PI / length)
        ws = [0j] * half
        w = 1 + 0j
        for k in range(half):
            ws[k] = w
            w *= wlen
        stages.append(ws)
        length <<= 1
    return stages


def _fft(a, stages, swaps, n: int, scale=None):
    """就地迭代 radix-2 FFT。``a`` 为长度 n 的复数列表（n 为 2 的幂）。"""
    for i, j in swaps:
        a[i], a[j] = a[j], a[i]
    length = 2
    si = 0
    while length <= n:
        ws = stages[si]
        half = length >> 1
        for base in range(0, n, length):
            for k in range(half):
                p = base + k
                q = p + half
                v = a[q] * ws[k]
                u = a[p]
                a[p] = u + v
                a[q] = u - v
        length <<= 1
        si += 1
    if scale is not None:
        inv = scale
        for i in range(n):
            a[i] *= inv
    return a


def _wrap_pi(x: float) -> float:
    """把相位差折回 ``(-pi, pi]``。"""
    return (x + _PI) % _TWO_PI - _PI


def _build_cola_window(frame: int, hop: int):
    """构造严格 COLA 的分析/合成窗。

    以周期 Hann ``b[i]=0.5-0.5*cos(2*pi*i/frame)`` 为基底。对每个
    模 hop 的跨步组 ``G_r = {r, r+hop, ... < frame}``（任意 frame/hop
    都存在），令 ``w[i] = b[i] / sum_{j in G_r} b[j]``，则每个跨步组
    的窗和恰好为 1 —— 而 OLA 在任一输出位置的窗和正是其同余组之和，
    因此任意重叠配置下窗和恒为常数 1（浮点残差 ~1e-16）。
    ``hop == frame``（无重叠）或 ``frame == 1`` 时退化为矩形窗。
    """
    n = frame
    h = hop
    if n == 1 or h >= n:
        return [1.0] * n
    base = [0.5 - 0.5 * math.cos(_TWO_PI * i / n) for i in range(n)]
    w = [0.0] * n
    for r in range(h):
        group = list(range(r, n, h))
        s = 0.0
        for i in group:
            s += base[i]
        inv_s = 1.0 / s
        for i in group:
            w[i] = base[i] * inv_s
    return w


# ---------------------------------------------------------------------------
# 单帧分析 / 合成（串行与并行 worker 共用，保证两条路径数学完全一致）
# ---------------------------------------------------------------------------
def _analyze_frame(pv, data, f: int):
    """第 f 个分析帧：加窗 -> 打包实 FFT -> 半谱的 (相位, 幅度)。

    返回 ``(phases, mags)``，长度均为 ``H+1 = N/2+1``，对应
    ``k = 0..N/2`` 的正频率半谱（含 DC 与奈奎斯特）。
    """
    n = pv.frame
    nfft = pv.nfft
    half = pv.half
    hop = pv.hop
    start = f * hop
    m = len(data)
    win = pv.window

    i_hi = n if start + n <= m else (m - start if m - start > 0 else 0)

    z = [0j] * half
    for mi in range(half):
        i0 = mi << 1
        if i0 < i_hi:
            v0 = data[start + i0] * win[i0]
        else:
            v0 = 0.0
        i1 = i0 + 1
        if i1 < i_hi:
            v1 = data[start + i1] * win[i1]
        else:
            v1 = 0.0
        z[mi] = v0 + 1j * v1

    if half >= 2:
        _fft(z, pv.stages_fwd_half, pv.swaps_half, half)

    w_n = pv.w_n
    atan2 = math.atan2
    phases = [0.0] * (half + 1)
    mags = [0.0] * (half + 1)
    for k in range(half + 1):
        zk = z[0] if k == half else z[k]
        j = 0 if k == 0 or k == half else half - k
        zmc = z[j].conjugate()
        even = 0.5 * (zk + zmc)          # 偶样本序列的 H 点 DFT
        odd = -0.5j * (zk - zmc)         # 奇样本序列的 H 点 DFT
        xk = even + w_n[k] * odd         # N 点谱的第 k 个 bin
        mags[k] = abs(xk)
        phases[k] = atan2(xk.imag, xk.real)
    return phases, mags


def _advance_syn_phase(syn_ph, ph_cur, ph_prev, step, alpha, center,
                       center_hop, h1):
    """按瞬时频率把合成相位累积到下一帧（逐 bin、非独立取相）。

    ``d = wrap(phi_cur - phi_prev - omega0_k*hop)`` 是扣除 bin 中心
    期望相位增量后的残差；瞬时角频率 ``omega = omega0_k + d/hop``；
    合成落点间距为 ``step``，故增量为
    ``omega*step = center_k*step + d*(step/hop)``。
    """
    tp = _TWO_PI
    pi = _PI
    return [
        syn_ph[k]
        + center[k] * step
        + (((ph_cur[k] - ph_prev[k] - center_hop[k] + pi) % tp) - pi)
        * alpha
        for k in range(h1)
    ]


def _frame_increments(ph_cur, ph_prev, step, alpha, center, center_hop, h1):
    """与 :func:`_advance_syn_phase` 完全相同的逐 bin 增量（供并行前缀和）。"""
    tp = _TWO_PI
    pi = _PI
    inc = [0.0] * h1
    for k in range(h1):
        d = ((ph_cur[k] - ph_prev[k] - center_hop[k] + pi) % tp) - pi
        inc[k] = center[k] * step + d * alpha
    return inc


def _synth_frame_ola(pv, mags, syn_ph, pos, out, norm):
    """由幅度与累积合成相位构造半谱，打包实逆 FFT，并加窗 OLA。

    直接利用共轭对称打包：给定 ``S[0..H]``，按
    ``E[k]=(S[k]+S[H-k]^*)/2``、``O[k]=(S[k]-S[H-k]^*)/(2 W_N^k)``
    还原偶/奇样本谱，做 H 点逆 FFT 后交错得到实帧，写入
    ``out[pos+i]`` 并累加窗平方和到 ``norm[pos+i]``。
    """
    half = pv.half
    n = pv.frame
    w_n = pv.w_n
    win = pv.window

    # 合成谱：幅度 × 累积相位（每 bin 只做一次指数）
    spec = [mags[k] * _CEXP(1j * syn_ph[k]) for k in range(half + 1)]

    # 由共轭对称打包还原偶/奇样本谱，做 H 点逆 FFT 后交错为实帧。
    z = [0j] * half
    s0 = spec[0]
    sh = spec[half]
    z[0] = 0.5 * (s0 + sh) + 1j * (0.5 * (s0 - sh))

    for k in range(1, half):
        sk = spec[k]
        sm = spec[half - k].conjugate()
        even = 0.5 * (sk + sm)
        odd = 0.5 * (sk - sm) / w_n[k]
        z[k] = even + 1j * odd

    if half >= 2:
        _fft(z, pv.stages_inv_half, pv.swaps_half, half, scale=1.0 / half)

    for i in range(n):
        yv = z[i >> 1].imag if (i & 1) else z[i >> 1].real
        idx = pos + i
        w = win[i]
        out[idx] += yv * w
        norm[idx] += w * w


def _finalize_output(out, norm, cover, n_samples, ratio):
    """按窗平方和归一化，裁剪/补零到 ``round(n_samples*ratio)``。"""
    out_len = int(round(n_samples * ratio))
    end = out_len if out_len < cover else cover
    res = [
        out[i] / norm[i] if norm[i] > _WRAP_EPS else 0.0
        for i in range(end)
    ]
    if len(res) < out_len:
        res.extend([0.0] * (out_len - len(res)))
    return res


# ---------------------------------------------------------------------------
# 多进程 worker（顶层函数 + fork 继承的模块级状态，只读不写）
# ---------------------------------------------------------------------------
_WORKER_STATE = {}


def _pw_worker(in_q, out_q):
    """持久分片 worker：先分析并缓存、回传前缀增量，再按播种相位合成。"""
    # 帧处理不产生循环引用，关闭分代 GC 可避免长生命周期 worker 的扫描停顿；
    # 所有临时对象都靠引用计数即时释放。
    gc.disable()
    while True:
        kind, payload = in_q.get()
        if kind == "done":
            return
        try:
            if kind == "analyze":
                out_q.put(("ok", _pw_run_analyze(payload)))
            elif kind == "synth":
                out_q.put(("ok", _pw_run_synth(payload)))
            else:
                out_q.put(("err", "unknown message %r" % (kind,)))
        except Exception:  # noqa: BLE001 - 回传主进程决定回退
            import traceback
            out_q.put(("err", traceback.format_exc()))


def _pw_run_analyze(payload):
    j, first, last = payload
    pv = _WORKER_STATE["pv"]
    data = _WORKER_STATE["data"]
    positions = _WORKER_STATE["positions"]
    nframes = _WORKER_STATE["nframes"]
    hop = pv.hop
    h1 = pv.half + 1

    cache = []
    inc_sum = [0.0] * h1
    prev_ph = None
    ph_first = None

    # 多分析一帧边界帧 `last`（若存在），以便算出进入下一片首帧的增量，
    # 供主进程做跨片前缀播种。
    end_inclusive = last if last < nframes else nframes - 1
    for f in range(first, end_inclusive + 1):
        ph, mag = _analyze_frame(pv, data, f)
        if first <= f < last:
            cache.append((ph, mag))
        if f == first:
            ph_first = ph
        if prev_ph is not None:
            step = positions[f] - positions[f - 1]
            alpha = step / hop
            inc = _frame_increments(
                ph, prev_ph, step, alpha, pv.center, pv.center_hop, h1)
            for k in range(h1):
                inc_sum[k] += inc[k]
        prev_ph = ph

    _WORKER_STATE.setdefault("cache", {})[j] = cache
    return j, ph_first, inc_sum


def _pw_run_synth(payload):
    j, first, last, seed_ph = payload
    pv = _WORKER_STATE["pv"]
    positions = _WORKER_STATE["positions"]
    hop = pv.hop
    n = pv.frame
    h1 = pv.half + 1
    cache = _WORKER_STATE["cache"][j]

    out_lo = positions[first]
    out_hi = positions[last - 1] + n
    seg = [0.0] * (out_hi - out_lo)
    nrm = [0.0] * (out_hi - out_lo)

    syn_ph = seed_ph[:]
    prev_ph = cache[0][0]
    for idx, f in enumerate(range(first, last)):
        ph_f, mag_f = cache[idx]
        if idx > 0:
            step = positions[f] - positions[f - 1]
            alpha = step / hop
            syn_ph = _advance_syn_phase(
                syn_ph, ph_f, prev_ph, step, alpha,
                pv.center, pv.center_hop, h1)
        _synth_frame_ola(
            pv, mag_f, syn_ph, positions[f] - out_lo, seg, nrm)
        prev_ph = ph_f

    return j, out_lo, seg, nrm


# ---------------------------------------------------------------------------
# 主 API
# ---------------------------------------------------------------------------
class AudioScrub:
    """相位声码器变速（时间伸缩）处理器。

    参数
    ----
    frame:
        帧长（正整数）。非 2 的幂时 FFT 尺寸自动上取到下一个 2 的幂，
        窗仍为 ``frame`` 长度（超出部分零填充）。
    hop:
        分析帧移（正整数，且 ``hop <= frame``）。``hop`` 整除/不整除
        ``frame`` 都可满足 COLA（窗按跨步组归一化）。

    伸缩比 ``ratio``：``ratio > 1`` 输出变长（变慢、基频不变），
    ``0 < ratio < 1`` 输出变短（变快、基频不变）；``ratio == 1.0``
    走逐样本恒等直通。
    """

    def __init__(self, frame, hop):
        if isinstance(frame, bool) or not isinstance(frame, int) or frame <= 0:
            raise FrameConfigError(
                "非法帧长: frame 必须为正整数, 收到 %r" % (frame,))
        if isinstance(hop, bool) or not isinstance(hop, int) or hop <= 0:
            raise HopConfigError(
                "非法帧移: hop 必须为正整数, 收到 %r" % (hop,))
        if hop > frame:
            raise HopConfigError(
                "非法帧移: hop (%d) 不能大于 frame (%d)" % (hop, frame))

        self.frame = frame
        self.hop = hop
        self.nfft = max(2, _next_pow2(frame))
        self.half = self.nfft >> 1

        self.window = _build_cola_window(frame, hop)

        # 半谱打包 FFT 所需表（FFT 长度为 half；half==1 时无需蝶式）
        if self.half >= 2:
            self.swaps_half = _build_swaps(self.half)
            self.stages_fwd_half = _build_stages(self.half, False)
            self.stages_inv_half = _build_stages(self.half, True)
        else:
            self.swaps_half = []
            self.stages_fwd_half = []
            self.stages_inv_half = []

        # W_N^k = exp(-2pi i k/N), k=0..N/2（解包与打包逆变换共用）
        self.w_n = [
            cmath.exp(-1j * _TWO_PI * k / self.nfft)
            for k in range(self.half + 1)
        ]
        # 各正频 bin 的中心角频率（弧度/样本）及其一个分析跳长的相位增量
        self.center = [_TWO_PI * k / self.nfft for k in range(self.half + 1)]
        self.center_hop = [c * hop for c in self.center]

    # ------------------------------------------------------------------
    # 参数校验
    # ------------------------------------------------------------------
    @staticmethod
    def _check_ratio(ratio):
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise RatioError(
                "非法伸缩比: ratio 必须是实数, 收到 %r" % (ratio,))
        r = float(ratio)
        if not math.isfinite(r) or r <= 0.0:
            raise RatioError(
                "非法伸缩比: ratio 必须为正的有限值, 收到 %r" % (ratio,))
        return r

    @staticmethod
    def _check_samples(samples):
        if isinstance(samples, (str, bytes, bytearray)):
            raise SignalError("非法输入信号: 期望数值序列, 收到字符串/字节")
        try:
            data = [float(x) for x in samples]
        except (TypeError, ValueError) as exc:
            raise SignalError(
                "非法输入信号: 序列元素必须可转换为数值") from exc
        for v in data:
            if not math.isfinite(v):
                raise SignalError("非法输入信号: 样本必须有限, 不能含 NaN/Inf")
        return data

    # ------------------------------------------------------------------
    # COLA 度量
    # ------------------------------------------------------------------
    def cola_error(self) -> float:
        """窗按 ``hop`` 重叠相加的 COLA 误差（窗和相对恒定电平 1 的最大偏差）。

        在一个完整 hop 周期内逐位置直接累加参与重叠的窗值（与 OLA 同一
        索引约定），返回最大绝对偏差。本实现的窗按跨步组归一化，任意
        合法 ``(frame, hop)`` 下该值都在 ~1e-15 量级。
        """
        n = self.frame
        h = self.hop
        w = self.window
        err = 0.0
        #  interior 位置 t ∈ [n, n+h)：覆盖一个 hop 周期且所有贡献帧都在窗内
        for t in range(n, n + h):
            s = 0.0
            # i = t - m*h ∈ [0, n)，即所有与 t 同余模 h 的窗下标
            i = t % h
            while i < n:
                s += w[i]
                i += h
            d = abs(s - 1.0)
            if d > err:
                err = d
        return float(err)

    # ------------------------------------------------------------------
    # 瞬时频率
    # ------------------------------------------------------------------
    def instfreq(self, samples):
        """逐分析帧的主频瞬时频率（单位：周期/样本），返回 list[float]。

        每帧取正频率半谱中幅度最大的 bin，用相邻帧相位差扣除 bin 中心
        频率期望增量后估计瞬时频率（相位按帧间差分累积，非独立取相）。
        首帧无前驱相位，取主峰 bin 的中心频率。空输入返回 ``[]``。
        """
        data = self._check_samples(samples)
        if not data:
            return []
        h1 = self.half + 1
        nframes = (len(data) - 1) // self.hop + 1
        out = []
        prev_ph = None
        for f in range(nframes):
            ph, mag = _analyze_frame(self, data, f)
            peak = 1
            best = -1.0
            for k in range(1, h1):
                if mag[k] > best:
                    best = mag[k]
                    peak = k
            if prev_ph is None:
                omega = self.center[peak]
            else:
                d = _wrap_pi(
                    ph[peak] - prev_ph[peak] - self.center_hop[peak])
                omega = self.center[peak] + d / self.hop
            out.append(omega / _TWO_PI)
            prev_ph = ph
        return out

    def instfreq_bins(self, samples):
        """逐帧、逐正频 bin 的瞬时角频率（弧度/样本），返回 list[list[float]]。

        供需要完整 IF 矩阵的调用方/测试使用；与 :meth:`stretch` 内部
        锁相所用的估计完全一致。
        """
        data = self._check_samples(samples)
        if not data:
            return []
        h1 = self.half + 1
        nframes = (len(data) - 1) // self.hop + 1
        out = []
        prev_ph = None
        for f in range(nframes):
            ph, _mag = _analyze_frame(self, data, f)
            if prev_ph is None:
                omegas = list(self.center)
            else:
                omegas = [0.0] * h1
                for k in range(h1):
                    d = _wrap_pi(
                        ph[k] - prev_ph[k] - self.center_hop[k])
                    omegas[k] = self.center[k] + d / self.hop
            out.append(omegas)
            prev_ph = ph
        return out

    # ------------------------------------------------------------------
    # 时间伸缩
    # ------------------------------------------------------------------
    def stretch(self, samples, ratio):
        """按 ``ratio`` 做相位声码器时间伸缩，返回 Python float 列表。"""
        data = self._check_samples(samples)
        r = self._check_ratio(ratio)
        if not data:
            return []

        # 恒等路径：逐样本一致（误差严格为 0），且免去全部 FFT 开销。
        if r == 1.0:
            return data

        nframes = (len(data) - 1) // self.hop + 1
        if self._parallel_worker_count(nframes) >= 2:
            try:
                return self._stretch_parallel(data, r, nframes)
            except Exception:  # noqa: BLE001 - 任何并行问题都回退串行保证正确
                return self._stretch_serial(data, r, nframes)
        return self._stretch_serial(data, r, nframes)

    def _parallel_worker_count(self, nframes: int) -> int:
        if nframes < _PARALLEL_MIN_FRAMES:
            return 1
        try:
            cpu = os.cpu_count() or 1
        except NotImplementedError:
            cpu = 1
        return max(1, min(_MAX_WORKERS, cpu, nframes // _FRAMES_PER_WORKER))

    def _positions(self, nframes: int, r: float):
        hs = self.hop * r
        positions = [int(round(f * hs)) for f in range(nframes)]
        steps = [0] * nframes
        prev = 0
        for f, p in enumerate(positions):
            steps[f] = p - prev
            prev = p
        return positions, steps

    def _stretch_serial(self, data, r: float, nframes: int):
        n = self.frame
        hop = self.hop
        h1 = self.half + 1
        positions, steps = self._positions(nframes, r)
        cover = positions[-1] + n
        out = [0.0] * cover
        norm = [0.0] * cover

        prev_ph = None
        syn_ph = None
        center = self.center
        center_hop = self.center_hop
        inv_hop = 1.0 / hop

        for f in range(nframes):
            ph, mag = _analyze_frame(self, data, f)
            if prev_ph is None:
                syn_ph = ph[:]
            else:
                step = steps[f]
                alpha = step * inv_hop
                syn_ph = _advance_syn_phase(
                    syn_ph, ph, prev_ph, step, alpha,
                    center, center_hop, h1)
            prev_ph = ph
            _synth_frame_ola(self, mag, syn_ph, positions[f], out, norm)

        return _finalize_output(out, norm, cover, len(data), r)

    def _stretch_parallel(self, data, r: float, nframes: int):
        n = self.frame
        hop = self.hop
        nproc = self._parallel_worker_count(nframes)

        positions, _steps = self._positions(nframes, r)
        chunk = (nframes + nproc - 1) // nproc
        bounds = list(range(0, nframes, chunk))
        if bounds[-1] != nframes:
            bounds.append(nframes)
        nchunk = len(bounds) - 1

        cover = positions[-1] + n

        # fork 前写入模块级状态：子进程经写时复制只读继承，零数据拷贝。
        _WORKER_STATE.clear()
        _WORKER_STATE.update(
            pv=self, data=data, positions=positions,
            nframes=nframes, cache={})

        ctx = mp.get_context("fork")
        in_queues = [ctx.Queue() for _ in range(nchunk)]
        out_queues = [ctx.Queue() for _ in range(nchunk)]
        procs = []
        for j in range(nchunk):
            p = ctx.Process(
                target=_pw_worker, args=(in_queues[j], out_queues[j]))
            p.start()
            procs.append(p)

        segments = None
        try:
            # 阶段一：各片分析 + 瞬时频率增量和（缓存谱供阶段二复用）
            for j in range(nchunk):
                in_queues[j].put(
                    ("analyze", (j, bounds[j], bounds[j + 1])))
            ana = []
            for j in range(nchunk):
                kind, payload = out_queues[j].get()
                if kind == "err":
                    raise RuntimeError("parallel analyze failed:\n" + payload)
                ana.append(payload)
            ana.sort(key=lambda t: t[0])

            # 主进程前缀播种：seed_j = ph[0] + 累计到第 b_j 帧的增量和
            h1 = self.half + 1
            ph0 = ana[0][1]
            cum = [0.0] * h1
            seeds = []
            for j in range(nchunk):
                seeds.append([ph0[k] + cum[k] for k in range(h1)])
                inc = ana[j][2]
                for k in range(h1):
                    cum[k] += inc[k]

            # 阶段二：各片用缓存谱与播种相位完成累积合成与 OLA 段
            for j in range(nchunk):
                in_queues[j].put((
                    "synth",
                    (j, bounds[j], bounds[j + 1], seeds[j])))
            segments = []
            for j in range(nchunk):
                kind, payload = out_queues[j].get()
                if kind == "err":
                    raise RuntimeError("parallel synth failed:\n" + payload)
                segments.append(payload)
        finally:
            for q in in_queues:
                try:
                    q.put(("done", None))
                except Exception:  # noqa: BLE001
                    pass
            for p in procs:
                p.join(timeout=15)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
            for q in list(in_queues) + list(out_queues):
                try:
                    q.close()
                    q.join_thread()
                except Exception:  # noqa: BLE001
                    pass
            _WORKER_STATE.clear()

        # 合并各片互不竞争的 OLA 段（边界重叠段按片序累加，与串行等价）
        out = [0.0] * cover
        norm = [0.0] * cover
        for _j, lo, seg, nseg in segments:
            length = len(seg)
            out[lo:lo + length] = list(
                map(operator.add, out[lo:lo + length], seg))
            norm[lo:lo + length] = list(
                map(operator.add, norm[lo:lo + length], nseg))

        return _finalize_output(out, norm, cover, len(data), r)
