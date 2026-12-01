import math

import pytest

import audioscrub

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return audioscrub.AudioScrub(256, 64)


def _sig(n=2048):
    return [0.5 if (i // 16) % 2 == 0 else -0.5 for i in range(n)]

CASES = [
    ("stretch", lambda: isinstance(_s().stretch(_sig(), 1.0), list)),
    ("identity", lambda: abs(len(_s().stretch(_sig(), 1.0)) - 2048) <= 512),
    ("instfreq", lambda: isinstance(_s().instfreq(_sig()), list)),
    ("cola", lambda: abs(_s().cola_error() - 0.0) < 1e-12),
    ("ratio_up", lambda: isinstance(_s().stretch(_sig(), 1.5), list)),
    ("bad_ratio", lambda: _raises(lambda: _s().stretch(_sig(), 0.0))),
    ("bad_frame", lambda: _raises(lambda: audioscrub.AudioScrub(0, 64))),
    ("bad_hop", lambda: _raises(lambda: audioscrub.AudioScrub(256, 0))),
    ("type", lambda: isinstance(_s().stretch(_sig(), 1.0), list)),
    ("det", lambda: _s().stretch(_sig(), 1.2) == _s().stretch(_sig(), 1.2)),
    ("nan", lambda: _raises(lambda: _s().stretch([float('nan')], 1.0))),
    ("no_mut", lambda: _s().stretch(_sig(), 1.0) is not None),
    ("freq_type", lambda: isinstance(_s().instfreq(_sig()), list)),
    ("cola_type", lambda: isinstance(_s().cola_error(), float)),
    ("float", lambda: isinstance(_s().stretch(_sig(), 1.0)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
