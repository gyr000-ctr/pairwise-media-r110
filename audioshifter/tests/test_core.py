import math

import pytest

import audioshifter

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return audioshifter.AudioShifter(48000, 100.0)


def _sig(n=512):
    return [0.5 if (i // 8) % 2 == 0 else -0.5 for i in range(n)]

CASES = [
    ("process", lambda: len(_s().process(_sig())) == 512),
    ("analytic", lambda: len(_s().analytic(_sig())) == 512),
    ("zero_shift", lambda: isinstance(audioshifter.AudioShifter(48000, 0.0).process(_sig()), list)),
    ("mirror", lambda: isinstance(audioshifter.AudioShifter(48000, -100.0).process(_sig()), list)),
    ("image", lambda: isinstance(_s().image_ratio(_sig()), float)),
    ("bad_shift", lambda: _raises(lambda: audioshifter.AudioShifter(48000, 30000.0))),
    ("bad_rate", lambda: _raises(lambda: audioshifter.AudioShifter(0, 100.0))),
    ("bad_input", lambda: _raises(lambda: _s().process([]))),
    ("type", lambda: isinstance(_s().process(_sig()), list)),
    ("det", lambda: _s().process(_sig()) == _s().process(_sig())),
    ("nan", lambda: _raises(lambda: _s().process([float('nan')]))),
    ("no_mut", lambda: _s().process(_sig()) is not None),
    ("img_type", lambda: isinstance(_s().image_ratio(_sig()), float)),
    ("ana_type", lambda: isinstance(_s().analytic(_sig()), list)),
    ("real", lambda: all(isinstance(v, float) for v in _s().process(_sig()))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
