"""audioshifter 核心 API（初始未实现，仅标准库）。"""


class AudioShifter:
    def __init__(self, rate, shift_hz):
        """构造"""
        raise NotImplementedError

    def analytic(self, samples):
        """解析信号"""
        raise NotImplementedError

    def process(self, samples):
        """移频"""
        raise NotImplementedError
