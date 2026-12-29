import pytest

from exocat.training import loop

pytestmark = pytest.mark.unit


def test_learning_rate_warmup_and_cosine():
    total = 1000
    assert loop.learning_rate_at(0, total) == pytest.approx(1e-3 / 50)
    warm = 50
    assert loop.learning_rate_at(warm - 1, total) == pytest.approx(1e-3)
    assert loop.learning_rate_at(warm, total) == pytest.approx(1e-3)
    assert loop.learning_rate_at(total, total) == 0.0
    mid = loop.learning_rate_at(525, total)
    assert 0.0 < mid < 1e-3
    values = [loop.learning_rate_at(step, total) for step in range(warm, total + 1)]
    assert all(values[i] >= values[i + 1] - 1e-12 for i in range(len(values) - 1))


def test_stage_fractions_thirty_thirty_forty():
    assert loop.stage_for_step(0, 100, True) == (1, 4, "1/4 res")
    assert loop.stage_for_step(29, 100, True) == (1, 4, "1/4 res")
    assert loop.stage_for_step(30, 100, True) == (2, 2, "1/2 res")
    assert loop.stage_for_step(59, 100, True) == (2, 2, "1/2 res")
    assert loop.stage_for_step(60, 100, True) == (3, 1, "full res")
    assert loop.stage_for_step(99, 100, True) == (3, 1, "full res")
    assert loop.stage_for_step(0, 100, False) == (0, 1, "full resolution")
