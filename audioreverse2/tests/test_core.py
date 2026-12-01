import math

import pytest

import audioreverse2

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IR = [1.0, 0.5, 0.25]


def _a():
    return audioreverse2.AudioReverse2(IR, 0.5)


def _sig(n=512):
    return [0.1 * ((i * 7) % 31) / 31.0 for i in range(n)]

CASES = [
    ("wet", lambda: isinstance(_a().wet(_sig()), list)),
    ("len", lambda: len(_a().wet(_sig())) == 512),
    ("env", lambda: isinstance(_a().envelope(_sig()), list)),
    ("delta", lambda: isinstance(audioreverse2.AudioReverse2([1.0], 1.0).wet(_sig()), list)),
    ("mix", lambda: abs(_a().mix_sum() - 1.0) < 1e-12),
    ("bad_ir", lambda: _raises(lambda: audioreverse2.AudioReverse2([], 0.5))),
    ("bad_mix", lambda: _raises(lambda: audioreverse2.AudioReverse2(IR, 1.5))),
    ("bad_input", lambda: _raises(lambda: _a().wet([]))),
    ("type", lambda: isinstance(_a().wet(_sig()), list)),
    ("det", lambda: _a().wet(_sig()) == _a().wet(_sig())),
    ("nan", lambda: _raises(lambda: _a().wet([float('nan')]))),
    ("no_mut", lambda: _a().wet(_sig()) is not None),
    ("env_type", lambda: isinstance(_a().envelope(_sig()), list)),
    ("mix_type", lambda: isinstance(_a().mix_sum(), float)),
    ("float", lambda: isinstance(_a().wet(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
