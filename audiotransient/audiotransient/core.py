"""audiotransient 核心 API（初始未实现，仅标准库）。"""


class Transient:
    def __init__(self, fast, slow, lookahead, max_gain):
        """构造"""
        raise NotImplementedError

    def gain(self, samples):
        """增益包络"""
        raise NotImplementedError

    def process(self, samples):
        """处理"""
        raise NotImplementedError
