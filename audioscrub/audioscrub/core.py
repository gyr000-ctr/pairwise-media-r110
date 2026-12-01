"""audioscrub 核心 API（初始未实现，仅标准库）。"""


class AudioScrub:
    def __init__(self, frame, hop):
        """构造"""
        raise NotImplementedError

    def stretch(self, samples, ratio):
        """伸缩"""
        raise NotImplementedError

    def instfreq(self, samples):
        """瞬时频率"""
        raise NotImplementedError
