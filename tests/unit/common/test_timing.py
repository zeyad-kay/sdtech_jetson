"""PredictTiming (common/timing.py), and StreamingModel's timed() and note(), which use it."""

import sys
import time
from types import SimpleNamespace

import pytest

from common.model import StreamingModel
from common.timing import PredictTiming


def test_parts_and_notes_are_kept_with_the_prediction() -> None:
    model = StreamingModel()
    timing = model.timing = PredictTiming()
    with timing.measure():
        with model.timed("a"):
            time.sleep(0.02)
            model.note(tokens=3)
        with model.timed("b"):
            pass
        with model.timed("a"):  # again: its times add up
            time.sleep(0.02)
        model.note(objects=2)
    record = timing.record()
    assert set(record) == {"seconds", "objects", "parts"} and record["objects"] == 2
    assert set(record["parts"]) == {"a", "b"}
    assert record["parts"]["a"]["tokens"] == 3
    assert 0.04 <= record["parts"]["a"]["seconds"] <= record["seconds"]
    assert record["parts"]["b"]["seconds"] < 0.02


def test_timed_and_note_do_nothing_without_a_timing() -> None:
    model = StreamingModel()
    with model.timed("a"):
        model.note(tokens=3)
    assert model.timing is None


@pytest.mark.parametrize("initialized", [True, False])
def test_the_clock_is_read_once_the_gpu_is_done(monkeypatch: pytest.MonkeyPatch, initialized: bool) -> None:
    """With a stand-in for torch, whose synchronize() takes 20 ms: the time counts, before and
    in measure(), only if the process uses the GPU."""
    waits: list[float] = []

    def wait() -> None:
        time.sleep(0.02)
        waits.append(0.02)

    cuda = SimpleNamespace(is_initialized=lambda: initialized, synchronize=wait)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    timing = PredictTiming()
    with timing.measure():
        pass
    assert len(waits) == (2 if initialized else 0)
    assert (timing.seconds >= 0.02) is initialized  # the wait at the end is part of it
