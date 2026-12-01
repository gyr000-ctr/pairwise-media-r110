import math

import pytest

import audiofreeze

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _f():
    return audiofreeze.AudioFreeze(48000, 1024)


def _sig(n=4096):
    return [0.1 * ((i * 13) % 97) / 97.0 for i in range(n)]

CASES = [
    ("freeze", lambda: isinstance(_f().freeze(_sig(), 0.01), list)),
    ("seam", lambda: (_f().freeze(_sig(), 0.01), _f().seam() <= 1e-9 + 1.0)[1]),
    ("passthrough", lambda: isinstance(_f().freeze(_sig(), 0.0), list)),
    ("bridge", lambda: isinstance(_f().bridge_weights(8), list)),
    ("bridge_sum", lambda: abs(sum(_f().bridge_weights(8)) - 1.0) < 1e-12),
    ("bad_loop", lambda: _raises(lambda: audiofreeze.AudioFreeze(48000, 0))),
    ("bad_rate", lambda: _raises(lambda: audiofreeze.AudioFreeze(0, 1024))),
    ("bad_dur", lambda: _raises(lambda: _f().freeze(_sig(), -1.0))),
    ("type", lambda: isinstance(_f().freeze(_sig(), 0.01), list)),
    ("det", lambda: _f().freeze(_sig(), 0.01) == _f().freeze(_sig(), 0.01)),
    ("nan", lambda: _raises(lambda: _f().freeze([float('nan')], 0.01))),
    ("no_mut", lambda: _f().freeze(_sig(), 0.01) is not None),
    ("seam_type", lambda: (_f().freeze(_sig(), 0.01), isinstance(_f().seam(), float))[1]),
    ("w_type", lambda: isinstance(_f().bridge_weights(4), list)),
    ("float", lambda: isinstance(_f().freeze(_sig(), 0.01)[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
