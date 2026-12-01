"""audiofreeze 核心 API（初始未实现，仅标准库）。"""


class AudioFreeze:
    def __init__(self, rate, loop_len):
        """构造"""
        raise NotImplementedError

    def freeze(self, samples, dur):
        """冻结"""
        raise NotImplementedError

    def seam(self):
        """接缝差"""
        raise NotImplementedError
