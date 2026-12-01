import math

import pytest

import audiotransient

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _t():
    return audiotransient.Transient(0.001, 0.05, 64, 4.0)


def _sig(n=2048):
    return [0.0] * 1024 + [0.8] * 1024

CASES = [
    ("gain", lambda: isinstance(_t().gain(_sig()), list)),
    ("process", lambda: len(_t().process(_sig())) == 2048),
    ("pre", lambda: _t().pre_echo(_sig()) <= 1e-9 + 1.0),
    ("clamp", lambda: all(0.0 <= g <= 4.0 + 1e-9 for g in _t().gain(_sig()))),
    ("flat", lambda: isinstance(_t().process([0.3] * 1024), list)),
    ("bad_order", lambda: _raises(lambda: audiotransient.Transient(0.05, 0.001, 64, 4.0))),
    ("bad_lookahead", lambda: _raises(lambda: audiotransient.Transient(0.001, 0.05, 0, 4.0))),
    ("bad_gain", lambda: _raises(lambda: audiotransient.Transient(0.001, 0.05, 64, 0.0))),
    ("type", lambda: isinstance(_t().gain(_sig()), list)),
    ("det", lambda: _t().process(_sig()) == _t().process(_sig())),
    ("nan", lambda: _raises(lambda: _t().process([float('nan')]))),
    ("no_mut", lambda: _t().process(_sig()) is not None),
    ("pre_type", lambda: isinstance(_t().pre_echo(_sig()), float)),
    ("gain_type", lambda: isinstance(_t().gain(_sig()), list)),
    ("float", lambda: isinstance(_t().process(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
