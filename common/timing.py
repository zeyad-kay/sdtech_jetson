"""How long a model's predict() takes, for benchmarking (BENCHMARK, see WorkerService)."""

import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Optional


def synchronize() -> None:
    """Waits until the GPU has finished the work it was given: torch returns before it has, so a
    clock read without this can stop too early. Does nothing in a process that hasn't used the
    GPU with torch (which this never imports)."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.synchronize()


class PredictTiming:
    """The timing of one predict(): its seconds, those of its parts, and what was noted about it.

        timing = PredictTiming()
        with timing.measure():              # the whole predict()
            with timing.part("asr"):        # a part of it (parts don't nest)
                timing.note(tokens=12)      # kept with the part
            timing.note(audio_seconds=1.1)  # kept with the prediction
        timing.record()   # {"seconds", "audio_seconds", "parts": {"asr": {"seconds", "tokens"}}}
    """

    def __init__(self) -> None:
        self.seconds = 0.0
        self._notes: dict[str, Any] = {}
        self._parts: dict[str, dict[str, Any]] = {}
        self._part: Optional[dict[str, Any]] = None  # the part being timed

    @contextmanager
    def measure(self) -> Iterator[None]:
        """Times the block as the whole predict()."""
        synchronize()  # so work given to the GPU before isn't counted
        start = time.perf_counter()
        yield
        synchronize()
        self.seconds = time.perf_counter() - start

    @contextmanager
    def part(self, name: str) -> Iterator[None]:
        """Times the block as the part called name; its times add up if it is timed again."""
        part = self._part = self._parts.setdefault(name, {"seconds": 0.0})
        start = time.perf_counter()
        try:
            yield
            synchronize()
        finally:
            part["seconds"] += time.perf_counter() - start
            self._part = None

    def note(self, **values: Any) -> None:
        """Keeps values with the part being timed, or with the prediction outside of one."""
        (self._notes if self._part is None else self._part).update(values)

    def record(self) -> dict[str, Any]:
        """The timing as a dict for JSON, seconds rounded to the microsecond."""
        parts = {name: {**part, "seconds": round(part["seconds"], 6)} for name, part in self._parts.items()}
        return {"seconds": round(self.seconds, 6), **self._notes, **({"parts": parts} if parts else {})}
