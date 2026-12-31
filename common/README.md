# common

The code every service shares. This README explains how a model service works and how to add one.

| File | Holds |
|---|---|
| `service.py` | `WorkerService`, the base class of every model service, and `run_service()` |
| `model.py` | `StreamingModel`, the interface of every model |
| `timing.py` | `PredictTiming`, the timing of one `predict()`, for benchmarking |
| `singleton.py` | `SingletonMeta`, a metaclass that makes a model load its weights only once |
| `config.py` | reading settings from `.env` and the environment |
| `io.py` | atomic writes, done markers, ffmpeg conversions |
| `log.py` | logging setup |
| `utils.py` | reading transcript segments, matching quotes to words |

The model services (`asr_service`, `llm_extraction_service`, `video_service`) are built on
`WorkerService`. The `server`, `sync_agent` and `dashboard` are not; they use only the config,
logging and file helpers.

## How a service works

### Services talk through files

A service never calls another service. Each one follows an input file in the session's directory
as it grows, and writes its own output there. Two conventions make this safe:

- **Atomic writes.** `write_json`, `write_text` and `write_jpeg` replace the file in one step, so a
  reader never sees half of it.
- **Done markers.** When a writer has finished with a file, it writes `<file>.done` next to it,
  holding `{"status": ...}`. A reader that sees the marker reads the rest and stops.

```
server ──▶ audio/audio.pcm ──▶ asr_service ──▶ transcript/segments.json ──▶ llm_extraction_service ──▶ extractions/
       └─▶ video/video.ts ──▶ video_service ──▶ video/wounds/
```

### Which session it works on

`run()` loads the model once, then looks for work every second. It takes the **newest** session (by
`session.json`) if all of these hold:

- it is at most `SESSION_MAX_AGE` seconds old
- its `services` list, if it has one, names this service
- this service's output has no done marker yet
- this run of the service hasn't tried it already

A session already under way is finished even if a newer one starts. To redo the newest session,
delete the service's outputs and marker, then restart the service.

### The steps of a session

```
resume(session_dir)            read where an earlier run left off
open_reader(session_dir)       open the input
setup(session_dir)             reset the session's state, start the model
repeat:
    inputs = poll()            the reader's next input, or None if there is none yet
    outputs = predict(inputs)  run the model
    save(inputs, outputs)      write the results
cleanup()                      close the reader, stop the model, finalize_outputs(), write the marker
```

| Step | Who implements it |
|---|---|
| `load_model`, `output_path`, `open_reader`, `setup`, `save` | every service |
| `resume` | a service that can carry on a session; otherwise the session starts over |
| `finalize_outputs` | a service with something left to write at the end |
| `poll`, `predict`, `cleanup` | `WorkerService` |

### How a session ends

| What happened | Marker status |
|---|---|
| the input was marked complete and all of it is processed | `ok` |
| a step raised an exception; it is logged and the service moves on | `failed` |
| the input was never marked complete, and nothing in the session changed for `SESSION_ABANDON_TIMEOUT` seconds | `abandoned` |
| the service was stopped (SIGTERM) before the input finished | no marker, so the next run resumes the session |

After a crash there is no marker either, so the session is resumed too.

### Heartbeat

Every 5 seconds, and whenever its state changes, a service writes `STATUS_DIR/<service>.json`:

```json
{"service": "asr_service", "pid": 1, "state": "working", "session": "3f9a12c4", "updated": 1764700000.0}
```

`state` is `loading`, `idle`, `working` or `stopped`. The server counts a service as up if it is
`idle` or `working` and the heartbeat is recent.

## Adding a service

The example below is a complete service, `word_count_service`. It follows the transcript and keeps
a running count of its words in `word_count/count.json`. Replace the model and the output with
yours.

### 1. Write the service

Create a directory named after the service. Use the same name everywhere: the package, the
heartbeat, `session.json` and `docker-compose.yml`.

**`word_count_service/config.py`.** `service_settings` and `shared_paths` read the settings every
service shares. Prefix your own.

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from common.config import env_getter, service_settings, shared_paths


@dataclass(frozen=True)
class Config:
    sessions_dir: str = "/sessions"
    status_path: Optional[str] = "/run/status/word_count_service.json"
    max_session_age: float = 24 * 3600
    abandon_timeout: float = 1800.0
    benchmark_dir: Optional[str] = None
    poll_interval: float = 0.5
    log_level: str = "INFO"
    log_file: Optional[str] = None

    @classmethod
    def load(cls, env_file: Optional[Union[str, Path]] = None) -> "Config":
        get = env_getter(env_file)
        defaults = cls()
        return cls(
            **service_settings(get, "word_count_service", defaults),
            **shared_paths(get, "word_count", defaults),  # logs to <LOGS_DIR>/word_count.log
            poll_interval=get("WORD_COUNT_POLL_INTERVAL", float, defaults.poll_interval),
        )
```

**`word_count_service/model.py`.** A model gets one input at a time. It never reads files or waits.
Load the weights in `__init__`, and import heavy libraries such as `torch` there too, so the unit
tests can import the module without them.

```python
from common.model import StreamingModel
from common.singleton import SingletonMeta


class WordCounter(StreamingModel, metaclass=SingletonMeta):
    def start(self) -> None:
        """Begins a session: reset any state kept between inputs."""

    def predict(self, inputs: dict) -> dict:
        return {"words": len(inputs["text"])}

    def stop(self) -> None:
        """Ends the session: release its state. May be called twice, or without start()."""
```

With `BENCHMARK=true`, the base class times each `predict()` (see the main README's
[Benchmarking](../README.md#benchmarking)). To time parts of it separately, wrap them in
`with self.timed("name"):`, and record what the time depends on with `self.note(tokens=n)`. Both do
nothing when not benchmarking.

**`word_count_service/reader.py`.** A reader has two methods:

- `read()` returns the next input as a dict, or `None` if there is none yet. It must not block. It
  raises `EOFError` once the input is marked complete and everything has been handed out.
- `close()` releases what it holds.

A file that doesn't exist yet means "nothing yet", not an error. **Check the done marker before
reading the file**, or you can miss what was written just before the marker.

```python
from pathlib import Path
from typing import Optional

from common.io import done_marker
from common.utils import read_segments


class SegmentReader:
    def __init__(self, path: Path, after: int = 0) -> None:
        self.path = path
        self.last = after  # the last segment handed out

    def read(self) -> Optional[dict]:
        complete = done_marker(self.path).exists()  # before reading the file
        for segment in read_segments(self.path):
            if segment["segment_id"] > self.last:
                self.last = segment["segment_id"]
                return segment
        if complete:
            raise EOFError(f"{self.path} is complete")
        return None

    def close(self) -> None:
        pass
```

**`word_count_service/service.py`.** One service object handles many sessions, so reset everything
that belongs to a session in `resume` or `setup`.

```python
import json
from pathlib import Path

from common.io import write_json
from common.log import get_logger
from common.service import WorkerService
from word_count_service.config import Config
from word_count_service.model import WordCounter
from word_count_service.reader import SegmentReader

log = get_logger(__name__)


class WordCountService(WorkerService):
    def __init__(self, config: Config):
        super().__init__("word_count_service", config.sessions_dir, config.poll_interval, log,
                         status_path=config.status_path, max_session_age=config.max_session_age,
                         abandon_timeout=config.abandon_timeout, benchmark_dir=config.benchmark_dir)

    def load_model(self) -> WordCounter:
        return WordCounter()  # run() keeps it as self._model

    def output_path(self, session_dir: Path) -> Path:
        return session_dir / "word_count" / "count.json"  # its marker is count.json.done

    def resume(self, session_dir: Path) -> None:
        self._count = {"segment": 0, "words": 0}
        try:
            self._count = json.loads(self.output_path(session_dir).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return
        log.info("resuming after segment %s", self._count["segment"])

    def open_reader(self, session_dir: Path) -> SegmentReader:
        return SegmentReader(session_dir / "transcript" / "segments.json", after=self._count["segment"])

    def setup(self, session_dir: Path) -> None:
        self._output = self.output_path(session_dir)
        self._model.start()

    def save(self, inputs: dict, outputs: dict) -> None:
        self._count = {"segment": inputs["segment_id"], "words": self._count["words"] + outputs["words"]}
        write_json(self._output, self._count)
```

To be resumable, save how far you got along with the results. If they are in separate files, write
the progress file last: a crash in between then repeats one input instead of losing it. Start the
log line with `resuming after`; the integration tests look for it.

**`word_count_service/main.py`**

```python
from common.log import get_logger, setup_logging
from common.service import run_service
from word_count_service.config import Config
from word_count_service.service import WordCountService

log = get_logger("word_count_service.main")


def main() -> None:
    config = Config.load()
    setup_logging("word_count_service", level=config.log_level, log_file=config.log_file, also_stderr=True)
    log.info("starting word_count_service")
    run_service(WordCountService(config))
    log.info("word_count_service stopped")


if __name__ == "__main__":
    main()
```

### 2. Put it in a container

- **`word_count_service/Dockerfile`:** copy the one of the most similar service, and change the
  directory names and the packages. The build context is the repository root.
- **`docker-compose.yml`:** copy an existing model service's entry and change the names. Keep the
  mounts for the sessions, logs, status directory and code. For a GPU service, keep the
  `hf_cache` mount and give it its own `CUDA_VISIBLE_DEVICES: ${WORD_COUNT_GPU}`. For a CPU
  service, drop `privileged` and the `environment` block.
- **`start.sh`:** it refuses services it doesn't know.
  - A CPU service goes next to `server|sync_agent|dashboard`, in both `case` statements.
  - A GPU service goes everywhere `video_service` and `VIDEO_GPU` appear, including
    `stop_gpu_services`.
- **`.env.example`:** add the new settings.

### 3. Connect it to the other services

| Where | Add | Why |
|---|---|---|
| `server/config.py` | the name, in both the `services` default and `Config.load` | `session.json` then names the service; without this it ignores every session the server makes |
| `sync_agent/sessions.py`, `OUTPUTS` | the name, its `output_path` relative to the session, and a label | the dashboard waits for it and reports its failures |
| `sync_agent/sessions.py`, `ACTIVITY_FILES` | a file it updates as it works | the session doesn't show as stalled while only this service is working |

Once the server names a service, every session waits for it. If it isn't running, sessions never
show as done.

To show its results on the dashboard, the sync agent must also send them. It already sends every
`.json` file in `extractions/`, but outputs elsewhere need to be added to `Sessions.detail`, and to
its `ETag` so that changes are noticed. The page is built in `dashboard/epcr.py` and
`dashboard/static/`.

### 4. Test it

- **Unit tests**, in `tests/unit/word_count_service/`. Test the service with a fake model;
  `tests/unit/conftest.py` has helpers to make sessions and run a service. File names must be
  unique across the test directories, such as `test_word_count_reader.py`. `WorkerService` itself
  is already tested in `tests/unit/common/`.
- **Existing tests:** the service names are also listed in `tests/unit/server/test_server_config.py`,
  `tests/unit/sync_agent/sync_helpers.py` and `tests/integration/server/main.py`. Update them.
- **Integration test**, in `tests/integration/word_count/main.py`, with a `word_count_test` entry in
  `docker-compose.yml`. `tests/integration/harness.py` makes the session, waits for the marker and
  tests resuming; you write what feeds the input and what checks the output.
  `tests/integration/video/main.py` is the shortest example.

```bash
docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \
    -m pytest -p no:cacheprovider tests/unit/common tests/unit/word_count_service
```

### 5. Document it

Add a `README.md` with the same six sections as the other services, and list the service in the
[main README](../README.md).
