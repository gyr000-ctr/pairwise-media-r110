"""FFT 后端抽象（仅使用 Python 标准库）。

按优先级选择三种实现，对外只暴露 :func:`fft_1d`：

1. ``c``      —— 包内 ``_fftkernel.c`` 经 gcc 运行时编译、ctypes 加载。
   内核为迭代基-2 FFT + 递归混合基数（2/3/5/7/11/13）+ 朴素小 DFT 叶节点
   + Bluestein（粗糙大素数），**任意长度 n 都是精确的 n 点 DFT**；
2. ``fftw``   —— 通过 ctypes 加载系统 FFTW3（若存在），天然支持任意长度；
3. ``python`` —— 纯 Python 基-2 FFT（2 的幂）+ Bluestein（任意长度）兜底，
   任何环境都能跑通正确性。

所有后端的输入输出统一为 :class:`array.array('d')`，长度 ``2*n``，按
``[re0, im0, re1, im1, ...]`` 交错排列；变换原地进行。约定与 numpy 的
``np.fft.fft`` 一致：正变换（``inverse=False``）使用 ``e^{-2πi·jk/n}``，
逆变换已按 ``1/n`` 归一化。
"""

import atexit
import ctypes
import math
import os
import subprocess
import tempfile
from array import array

__all__ = ["BACKEND", "fft_1d", "next_pow2", "all_finite"]

# 记录运行时编译产生的临时共享库，进程退出时清理
_TEMP_SO = []


def _cleanup_temp_so():
    for path in _TEMP_SO:
        try:
            os.unlink(path)
        except OSError:
            pass


atexit.register(_cleanup_temp_so)


def next_pow2(n):
    """不小于 n 的最小 2 的幂。"""
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


# --------------------------------------------------------------------------- #
# 后端 1：包内 C 内核，运行时 gcc 编译
# --------------------------------------------------------------------------- #
class _CBackend:
    name = "c"

    def __init__(self):
        src = os.path.join(os.path.dirname(__file__), "_fftkernel.c")
        # 编译产物放到系统临时目录，避免向包目录写文件；进程退出时删除
        fd, so_path = tempfile.mkstemp(prefix="audioshifter_", suffix=".so")
        os.close(fd)
        cc = os.environ.get("CC", "cc")
        try:
            subprocess.run(
                [cc, "-O3", "-fPIC", "-shared", "-o", so_path, src, "-lm"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            # 编译失败时清理残留临时文件，再把异常抛给后端选择器
            try:
                os.unlink(so_path)
            except OSError:
                pass
            raise
        _TEMP_SO.append(so_path)
        self._so_path = so_path
        lib = ctypes.CDLL(so_path)
        lib.cfft_any.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.cfft_any.restype = ctypes.c_int
        lib.as_finite.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.as_finite.restype = ctypes.c_int
        self._lib = lib

    def fft(self, buf, n, inverse):
        view = (ctypes.c_double * (2 * n)).from_buffer(buf)
        ptr = ctypes.cast(view, ctypes.c_void_p)
        # sign: -1 正变换（numpy 约定），+1 逆变换；逆变换的 1/n 缩放
        # 已在 C 内核内完成。
        rc = self._lib.cfft_any(ptr, n, 1 if inverse else -1)
        if rc != 0:
            raise RuntimeError(f"cfft_any failed (rc={rc}, n={n})")

    def all_finite(self, buf):
        view = (ctypes.c_double * len(buf)).from_buffer(buf)
        return bool(self._lib.as_finite(ctypes.cast(view, ctypes.c_void_p), len(buf)))


# --------------------------------------------------------------------------- #
# 后端 2：系统 FFTW3（ctypes）
# --------------------------------------------------------------------------- #
class _FftwBackend:
    name = "fftw"

    _FORWARD = -1
    _BACKWARD = 1
    _ESTIMATE = 64

    def __init__(self):
        for cand in ("libfftw3.so.3", "libfftw3.so", "libfftw3.3.dylib"):
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                lib = None
        if lib is None:
            raise OSError("FFTW3 shared library not found")
        lib.fftw_plan_dft_1d.restype = ctypes.c_void_p
        lib.fftw_plan_dft_1d.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_uint,
        ]
        lib.fftw_execute_dft.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.fftw_destroy_plan.argtypes = [ctypes.c_void_p]
        self._lib = lib
        # plan 与首次分配的 buffer 同尺寸；ESTIMATE 模式下可安全复用到
        # 其他同尺寸 buffer（fftw_execute_dft 显式传入数组指针）。
        self._plans = {}

    def fft(self, buf, n, inverse):
        view = (ctypes.c_double * (2 * n)).from_buffer(buf)
        ptr = ctypes.cast(view, ctypes.c_void_p)
        key = (n, bool(inverse))
        plan = self._plans.get(key)
        if plan is None:
            sign = self._BACKWARD if inverse else self._FORWARD
            plan = self._lib.fftw_plan_dft_1d(n, ptr, ptr, sign, self._ESTIMATE)
            if not plan:
                raise RuntimeError("FFTW plan creation failed")
            self._plans[key] = plan
        self._lib.fftw_execute_dft(plan, ptr, ptr)
        if inverse:
            scale = 1.0 / n
            for i in range(2 * n):
                buf[i] *= scale

    @staticmethod
    def all_finite(buf):
        return all(math.isfinite(v) for v in buf)


# --------------------------------------------------------------------------- #
# 后端 3：纯 Python 兜底（基-2 + Bluestein，任意长度）
# --------------------------------------------------------------------------- #
class _PythonBackend:
    name = "python"

    def __init__(self):
        self._twiddles = {}

    def _stages(self, n):
        """n 必须是 2 的幂；返回各级 (half, re, im) 旋转因子表。

        表按正变换的相反符号约定生成（见 :meth:`_r2`），与 C 内核/
        numpy 的正变换方向对齐。
        """
        stages = self._twiddles.get(n)
        if stages is not None:
            return stages
        stages = []
        m = 2
        while m <= n:
            half = m >> 1
            re = [1.0] * half
            im = [0.0] * half
            stages.append((half, re, im))
            if half > 1:
                ang = 2.0 * math.pi / m
                c, s = math.cos(ang), math.sin(ang)
                cr, ci = 1.0, 0.0
                for k in range(1, half):
                    cr, ci = cr * c - ci * s, cr * s + ci * c
                    re[k], im[k] = cr, ci
            m <<= 1
        self._twiddles[n] = stages
        return stages

    def _r2(self, buf, n, inverse):
        """对交错 buffer 原地做 n 点基-2 FFT（n 为 2 的幂），不做归一化。"""
        stages = self._stages(n)
        # 位反转置换
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                ri, ii = 2 * i, 2 * i + 1
                rj, ij = 2 * j, 2 * j + 1
                buf[ri], buf[rj] = buf[rj], buf[ri]
                buf[ii], buf[ij] = buf[ij], buf[ii]
        # 旋转因子表按 +角度 生成；正变换取共轭（翻转虚部），逆变换原样
        conj = 1.0 if inverse else -1.0
        for half, re, im in stages:
            m = half << 1
            for k in range(0, 2 * n, 2 * m):
                for jj in range(half):
                    wr = re[jj]
                    wi = conj * im[jj]
                    u = k + 2 * jj
                    v = u + 2 * half
                    tr = wr * buf[v] - wi * buf[v + 1]
                    ti = wr * buf[v + 1] + wi * buf[v]
                    ur, ui = buf[u], buf[u + 1]
                    buf[u] = ur + tr
                    buf[u + 1] = ui + ti
                    buf[v] = ur - tr
                    buf[v + 1] = ui - ti

    def _bluestein(self, buf, n, inverse):
        """任意 n 的 Bluestein DFT，结果写回 buf；逆变换按 1/n 归一化。"""
        m = next_pow2(2 * n - 1)
        a = array("d", [0.0]) * (2 * m)
        b = array("d", [0.0]) * (2 * m)
        sigma = 1.0 if inverse else -1.0  # 与 C 内核符号约定一致
        pi = math.pi
        cos = math.cos
        sin = math.sin
        for j in range(n):
            ang = sigma * pi * j * j / n
            c, s = cos(ang), sin(ang)
            xr, xi = buf[2 * j], buf[2 * j + 1]
            a[2 * j] = xr * c - xi * s
            a[2 * j + 1] = xr * s + xi * c
            bang = -sigma * pi * j * j / n
            bc, bs = cos(bang), sin(bang)
            b[2 * j] = bc
            b[2 * j + 1] = bs
            if j > 0:
                b[2 * (m - j)] = bc
                b[2 * (m - j) + 1] = bs
        self._r2(a, m, False)
        self._r2(b, m, False)
        for i in range(0, 2 * m, 2):
            ar, ai = a[i], a[i + 1]
            br, bi = b[i], b[i + 1]
            a[i] = ar * br - ai * bi
            a[i + 1] = ar * bi + ai * br
        self._r2(a, m, True)
        inv_m = 1.0 / m
        for k in range(n):
            cr, ci = a[2 * k] * inv_m, a[2 * k + 1] * inv_m
            ang = sigma * pi * k * k / n
            c, s = cos(ang), sin(ang)
            buf[2 * k] = cr * c - ci * s
            buf[2 * k + 1] = cr * s + ci * c
        if inverse:
            scale = 1.0 / n
            for i in range(2 * n):
                buf[i] *= scale

    def fft(self, buf, n, inverse):
        if n & (n - 1) == 0:
            self._r2(buf, n, inverse)
            if inverse:
                scale = 1.0 / n
                for i in range(2 * n):
                    buf[i] *= scale
        else:
            self._bluestein(buf, n, inverse)

    @staticmethod
    def all_finite(buf):
        return all(math.isfinite(v) for v in buf)


# --------------------------------------------------------------------------- #
# 后端选择
# --------------------------------------------------------------------------- #
def _select_backend():
    # 允许通过环境变量强制指定后端（测试/排查用）
    forced = os.environ.get("AUDIOSHIFTER_FFT")
    order = [_CBackend, _FftwBackend, _PythonBackend]
    errors = []
    for cls in order:
        if forced and cls.name != forced:
            continue
        try:
            return cls(), errors
        except Exception as exc:  # pragma: no cover - 环境相关分支
            errors.append(f"{cls.name}: {exc!r}")
    # 理论上不会到达：纯 Python 后端永不失败
    raise RuntimeError("no FFT backend available: " + "; ".join(errors))


_BACKEND, _BACKEND_ERRORS = _select_backend()
BACKEND = _BACKEND.name


def fft_1d(buf, n, inverse=False):
    """对交错 double buffer 原地做 n 点 FFT（n 任意；inverse 已归一化）。"""
    _BACKEND.fft(buf, n, inverse)


def all_finite(buf):
    """检查 array('d') 中是否全部为有限数（NaN/Inf 返回 False）。"""
    return _BACKEND.all_finite(buf)
