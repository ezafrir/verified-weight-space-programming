import pytest
from studies.sampling_coverage import detection
from studies.reliability import patch_from
from studies.common import recorded_usage


def test_sampling():
    assert detection(4520, 16, 1) == pytest.approx(16 / 4520)
    assert detection(4520, 4520, 1) == 1
    assert detection(4520, 256, 10) == pytest.approx(0.44213688)
    assert detection(4520, 0, 10) == 0
    with pytest.raises(ValueError):
        detection(12, 13, 3)


def test_normalization_preserves_values():
    text = '{"patch":[{"tensor":"2.bias","index":4,"old":0.2,"new":0.7}]}'
    assert patch_from(text, True)[0]["index"] == 4
    assert patch_from(text, True, True) == [
        dict(tensor="2.bias", index=[4], old=0.2, new=0.7)
    ]
    assert patch_from(text, False, True) is None
    assert patch_from(text + text, True, True) is None


def test_historical_counts():
    assert sum(r["requests"] for r in recorded_usage()) == 203
