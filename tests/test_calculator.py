import pytest
from backend.tools.calculator import calculate


def test_calculator_basic():
    assert calculate("(2 + 3) * 4") == 20


def test_calculator_math_functions():
    assert calculate("sqrt(144) + pow(2, 3)") == 20
    assert calculate("2 ^ 5") == 32


def test_calculator_rejects_huge_exponent_and_unsafe_code():
    with pytest.raises(ValueError):
        calculate("2 ** 5000")
    with pytest.raises(ValueError):
        calculate("__import__('os').system('echo hi')")
