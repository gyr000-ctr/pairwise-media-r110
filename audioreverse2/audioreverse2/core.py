"""audioreverse2 核心 API（初始未实现，仅标准库）。"""


class AudioReverse2:
    def __init__(self, ir, mix):
        """构造"""
        raise NotImplementedError

    def wet(self, samples):
        """湿信号"""
        raise NotImplementedError

    def envelope(self, samples):
        """包络"""
        raise NotImplementedError
