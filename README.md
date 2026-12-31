# Jetson model framework

Real-time EMS scene capture on a Jetson. A phone streams audio and video to the Jetson; model
services transcribe the audio, build a structured **electronic Patient Care Report (ePCR)** from
the transcript, and find wounds in the video, all live while the session is recorded.

| Service | Does | Runs on |
|---|---|---|
| [`server`](server/README.md) | takes the phone's audio and video, over HTTP | CPU |
| [`asr_service`](asr_service/README.md) | transcribes the audio, with speakers | GPU |
| [`llm_extraction_service`](llm_extraction_service/README.md) | builds the ePCR from the transcript | GPU |
| [`video_service`](video_service/README.md) | finds wounds in the video | GPU |
| [`sync_agent`](sync_agent/README.md) | pushes the sessions to the dashboard | CPU |
| [`dashboard`](dashboard/README.md) | shows the ePCR on a web page | CPU |

This README covers the system as a whole. Each service's README has its settings, tests, API, model,
and inputs and outputs. [`common/README.md`](common/README.md) explains how a model service works
inside, and how to add one.

**Contents:** [Quick start](#quick-start) · [Setup](#setup) · [How it works](#how-it-works) ·
[Session directory](#session-directory) · [Security and patient data](#security-and-patient-data) ·
[Deploying the dashboard separately](#deploying-the-dashboard-separately) ·
[Testing](#testing-the-live-stack) · [Troubleshooting](#troubleshooting) · [Layout](#layout)

## Quick start

On a Jetson that meets the [prerequisites](#prerequisites), from the repository root:

```bash
# 1. Configure: set HF_TOKEN in .env
cp .env.example .env
mkdir -p sessions logs/tests run hf_cache dashboard_data

# 2. Build. The first time downloads the NVIDIA base images, which takes a while
docker compose build
docker compose build server_test

# 3. Start. This also starts a Wi-Fi hotspot: see "Build and start" first
sudo ./start.sh server sync_agent dashboard asr_service llm_extraction_service video_service
docker compose logs -f    # wait for "waiting for a session" from the three model services

# 4. Stream a test session, as the phone would
docker compose run --rm e2e_test
```

Then open `http://<jetson-address>:8080/` to follow the session.

Two things are not in git and have to be copied in first: the
[medication code index](llm_extraction_service/README.md#2-setup) (or set
`LLM_EXTRACTION_LINK=false`), and for step 4, `audio.aac` and `video.mp4` in
`tests/integration/server/inputs/`.

## Setup

### Prerequisites

- **A Jetson with JetPack** (developed on L4T R39) and about **100 GB of free disk**: the three
  model images are built on NVIDIA's PyTorch and NeMo images, over 30 GB each.
- **Docker with Compose v2 and the NVIDIA Container Toolkit**, with `nvidia` as Docker's
  **default runtime**. `docker-compose.yml` doesn't request GPUs itself, so the model services
  only get one through the default runtime. Check with `docker info | grep -i runtime`; if the
  default isn't `nvidia`, set it in `/etc/docker/daemon.json` and restart Docker:

  ```json
  {
    "runtimes": { "nvidia": { "path": "nvidia-container-runtime", "args": [] } },
    "default-runtime": "nvidia"
  }
  ```

  ```bash
  sudo systemctl restart docker
  ```

- **An NVIDIA GPU** (developed on a Jetson Thor). `start.sh` runs the model services on the whole
  GPU, or with `--mig` on MIG instances of it (see [Build and start](#2-build-and-start)).
- **A Hugging Face account and access token**, with access granted to the gated
  [`facebook/sam3`](https://huggingface.co/facebook/sam3) model (request it on the model page).

### 1. Configure

```bash
cp .env.example .env          # then set HF_TOKEN=hf_... in .env
mkdir -p sessions logs/tests run hf_cache dashboard_data   # mounted into the containers; must exist before starting
```

`HF_TOKEN` is the only value you must set. A setting left out of `.env` uses the default in the
service's `config.py`. These settings are shared; each service's own are in its README.

| Setting | `.env.example` | Meaning |
|---|---|---|
| `HF_TOKEN` | *(empty)* | Hugging Face token; its account needs access to `facebook/sam3`. No service reads it: Compose puts it in every container's environment, where the Hugging Face library picks it up when downloading weights |
| `SAMPLING_RATE` | `16000` | audio sample rate (Hz) of the recording; read by the server and the ASR |
| `LOG_LEVEL` | `INFO` | log level of every service |
| `SESSIONS_DIR` | `/sessions` | session directories, inside the containers (`./sessions` on the host) |
| `LOGS_DIR` | `/logs` | one log per service (`server.log`, `asr.log`, `llm_extraction.log`, `video.log`, `sync_agent.log`, `dashboard.log`), inside the containers (`./logs` on the host) |
| `STATUS_DIR` | `/run/status` | the model services' heartbeats (`<service>.json`), which the server reads, inside the containers (`./run` on the host) |
| `SESSION_MAX_AGE` | `86400` | the model services pick up sessions created at most this many seconds ago |
| `SESSION_ABANDON_TIMEOUT` | `1800` | a model service gives up on a session whose input isn't marked complete once nothing in the session's directory has changed for this many seconds, and marks its output `abandoned` |
| `BENCHMARK` | `false` | time each prediction of the model services (see [Benchmarking](#benchmarking)) |

After changing `.env`, recreate the services that use the setting: `sudo ./start.sh <service> ...`
for the model services, `docker compose up -d <service>` for the others.

### 2. Build and start

```bash
docker compose build              # the six services
docker compose build server_test  # the tests image
sudo ./start.sh server sync_agent dashboard asr_service llm_extraction_service video_service
docker compose ps                 # all six "Up"
docker compose logs -f            # "waiting for a session" from each model service
```

Run `start.sh` from the repository root. It starts (or recreates) only the services named, in one
of two modes:

| Mode | Command | Model services run on |
|---|---|---|
| whole GPU | `sudo ./start.sh <service> ...` | the whole GPU, shared |
| MIG | `sudo ./start.sh --mig server asr_service 1g video_service 1g llm_extraction_service 2g` | the MIG instance whose profile (`1g` or `2g`) follows the service's name |

- **Changing modes** stops all three model services, and only the ones named are started again.
  Turning MIG on also switches to `multi-user.target`, which stops the desktop; turning it off
  brings back the default target.
- **After a reboot**, run it again with `--mig`: the MIG instances get new UUIDs.
- **Wi-Fi hotspot:** it ends by starting a hotspot, `ThorHotspot`, on the interface `wlP1p1s0`, for
  the phone to join. That takes the interface over from any network it was connected to. The
  interface, name and password are in `hotspot()` in `start.sh`: change the password before use.

Start or recreate the model services through `start.sh`, not `docker compose up` on its own. The
script gives each its GPU (`ASR_GPU`, `LLM_GPU` and `VIDEO_GPU`, which `docker-compose.yml` passes
on as `CUDA_VISIBLE_DEVICES`); without it they see no GPU. `docker compose restart` and `stop` keep
a container's settings, so they're fine, as is `docker compose up -d` for `server`, `sync_agent` and
`dashboard`. The model services run with `privileged: true`.

The model services download their weights to `hf_cache/` on their first start. One that isn't ready
when a session starts takes it up once it is.

`common/` and each service's directory are mounted into the containers, so `docker compose restart
<service>` picks up code edits. Dockerfile changes need `docker compose build` first.

### 3. Stop

```bash
docker compose down
```

## How it works

```
phone ──HTTP :8000──▶ server ──▶ sessions/<id>/session.json ──▶ asr_service / llm_extraction_service /
        │               │           (and the done markers)        video_service
        │  AAC ─────────┼──▶ audio/audio.aac ──▶ ffmpeg (decode) ──▶ audio/audio.pcm
        └─ MP4 chunks ──┴──▶ video/chunks/000000.mp4, ... ──▶ ffmpeg (remux) ──▶ video/video.ts
```

1. The phone starts a session. The server creates `sessions/<id>/` with a `session.json`, which the
   model services find on disk.
2. The phone records to files and uploads them as it goes, so a network dropout loses nothing. The
   server converts the uploads to PCM and MPEG-TS as they come, and the services follow those files
   as they grow.
3. The phone stops the session once everything is uploaded. The server marks both recordings
   complete, and each service finishes what is left and marks its own output complete.
4. The server exports an MP3 and an MP4 in the background.
5. Throughout, the sync agent pushes what changed to the dashboard.

Files are the only way the services on the Jetson talk to each other. The server records one session
at a time, and the model services only work on the newest one.

### Client API

The phone app uses the server's HTTP API on port 8000. The spec is in the
[server README](server/README.md#4-api).

### Done markers

A file that is written as the session goes on is marked complete by its writer with
`<file>.done` next to it, `{"status": ...}`, once it will write no more. Whoever follows
the file reads the rest and stops, without waiting for a timeout. Each writer marks its
output even when it fails, and writes the marker after its last write; readers check the
marker before reading (`done_marker`, `write_done` in `common/io.py`).

| Status | Means |
|---|---|
| `ok` | the file is complete |
| `failed` | its writer failed part way; the file holds what it wrote until then |
| `aborted` | the server died while recording it and didn't carry on with the session (see the [server README](server/README.md#if-the-server-dies)) |
| `abandoned` | a service gave up waiting for its input, which nobody marked complete and nothing in the session changed for `SESSION_ABANDON_TIMEOUT` seconds; it processed all the input there was |

Each marker is about its own file: a service whose input ended `aborted` or `failed` still marks its
output `ok` once it has processed all of that input.

### Recovering from a crash

Every service restarts on its own and carries on with the newest session:

| Service | Carries on from |
|---|---|
| `server` | the uploads on disk; the phone's next uploads go on from there ([details](server/README.md#if-the-server-dies)) |
| `asr_service` | the end of the last segment written; speakers are numbered again from 0 |
| `llm_extraction_service` | the segment after the last one extracted |
| `video_service` | the frame after the last one segmented |
| `sync_agent` | whatever the dashboard doesn't hold yet |

To redo the newest session from scratch, delete the service's outputs and its done marker, then
restart the service: it tries a session only once per run.

## Session directory

Everything about a session is in `sessions/<id>/`:

| Path | Written by | Read by |
|---|---|---|
| `session.json` | server | model services, sync agent |
| `audio/audio.aac` | server, as uploaded | |
| `audio/audio.pcm` | server | `asr_service` |
| `audio/audio.mp3` | server, after the stop | sync agent |
| `transcript/segments.json` | `asr_service` | `llm_extraction_service` |
| `extractions/<category>.json`, `medication_administrations.json`, `aggregate_*.json` | `llm_extraction_service` | sync agent |
| `extractions/progress.json` | `llm_extraction_service` | itself, to resume; sync agent |
| `video/chunks/<nnnnnn>.mp4` | server, as uploaded; deleted once converted | |
| `video/rejected/` | server, chunks it couldn't read | |
| `video/video.ts` | server | `video_service` |
| `video/video.mp4` | server, after the stop | sync agent |
| `video/wounds/<seconds>.jpg`, `.box` | `video_service` | sync agent |
| `video/progress.json` | `video_service` | itself, to resume; sync agent |

The done markers are `audio/audio.pcm.done`, `video/video.ts.done`, `transcript/segments.json.done`,
`extractions/extractions.done` and `video/wounds.done`. The formats are in section 6 of each
service's README.

## Security and patient data

**Nothing here is authenticated or encrypted yet.** Keep it on a trusted network.

- **Server (port 8000):** anyone who can reach it can end the active session or start another.
- **Dashboard (port 8080):** anyone who can reach it can read every session, and push data to it.
- **Sync agent:** sends patient data unencrypted unless `SYNC_DASHBOARD_URL` is `https://`.
- **Hotspot:** its password is a placeholder in `start.sh`. Change it before use.
- **Tests:** the test containers mount the Docker socket, which gives them control of Docker on the
  Jetson. The model services run `privileged`.

Patient data is kept in these places, all ignored by git. **Nothing deletes it automatically.**

| Where | What |
|---|---|
| `sessions/` | recordings, transcripts, extractions and wound images |
| `dashboard_data/` | the dashboard's copy of the same, without the transcript files |
| `logs/` | can quote the transcript, more so with `LOG_LEVEL=DEBUG`. A service's log is overwritten when it starts |
| `tests/integration/*/inputs/`, `ground_truth/` | the test media, if it comes from real cases |

The model services also log to Docker (`docker compose logs`), which keeps those logs until the
container is removed.

## Deploying the dashboard separately

For the demo everything runs on the Jetson. In the field the Jetson is on cellular, where nothing can
connect to it, so the dashboard runs on a server the Jetson can reach.

1. **On the server**, with Docker and this repository. It needs no GPU:

   ```bash
   cp .env.example .env
   mkdir -p dashboard_data logs/tests
   docker compose build dashboard
   docker compose up -d dashboard
   ```

2. **Put HTTPS and access control in front of it**, for example with a reverse proxy. The dashboard has
   neither. The proxy must accept request bodies of up to 64 MiB. The sync agent sends no
   credentials, so restrict its `/ingest/` requests by network, such as a VPN, not by a login.
3. **On the Jetson**, set `SYNC_DASHBOARD_URL=https://<server>` in `.env`, then:

   ```bash
   docker compose up -d sync_agent
   docker compose stop dashboard
   ```

4. **Check** `logs/sync_agent.log`: it warns if it can't reach the dashboard.

The first start pushes every session of the last day (`SYNC_MAX_AGE`), recordings included.

## Testing the live stack

`server_test` (see [Integration tests](#integration-tests)) drives the server like the phone
app: it starts a session, uploads `tests/integration/server/inputs/audio.aac` and `video.mp4` in
real time as the app records them (the audio as a growing file every 2 s, the video in 2 s MP4
chunks), and stops the session. The server's sessions name every model service, so with the
whole stack up it goes through the server to every service at once, and it is the one test of
the handoffs between them (ASR to extraction). Start the stack and build the tests image first
([Setup](#setup), step 2), wait for each model service's "waiting for a session", then:

```bash
docker compose run --rm server_test                # crashes the server twice to test recovery
docker compose run --rm server_test --no-restart   # an ordinary session, no crashes
```

The server takes one session at a time, and starting one ends the active one, so run it only
when no real session is in progress, and one at a time. Its checks are about the server only
(see its [README](server/README.md#3-running-the-tests)); what the model services made of the session is for you to look at. Its
session id is in its log (`logs/tests/server-<YYYYmmdd-HHMMSS>.log`), and everything lands in
`sessions/<session_id>/`:

| While streaming | After the stop |
|---|---|
| `audio/audio.aac` and `audio/audio.pcm` grow with each upload | `audio/audio.pcm.done`, then `audio/audio.mp3` |
| `transcript/segments.json`, as each segment closes | the last segment, then `segments.json.done` |
| `video/video.ts` grows by a chunk at a time, plus the video service's output | `video/video.ts.done`, the last frames, `video/wounds.done`, then `video/video.mp4` |
| `extractions/<category>.json`, `medication_administrations.json`, the `aggregate_*.json` files and `progress.json`, updated as each segment closes | the last segment's update, then `extractions.done` |

```bash
ls -R sessions/<session_id>
tail -f logs/*.log         # service logs
```

The ASR closes a segment at the first speaker change after `ASR_SEGMENT_MIN_LENGTH` seconds of audio
(without diarization, the first sentence end), or after `ASR_SEGMENT_PAUSE` seconds of silence, so
`segments.json` and the `extractions/` files may stay empty until a short session ends.

The test's sessions are also pushed to the dashboard, like any other.

`e2e_test` (`tests/integration/e2e/main.py`) only streams: one ordinary session of the same
inputs, with no crashes, ground truth or checks (yet) of what the services make of it. It fails
only if it couldn't stream. The same caution applies: it ends the active session.

```bash
docker compose run --rm e2e_test    # logs to logs/tests/e2e-<YYYYmmdd-HHMMSS>.log
```

## Unit tests

`tests/unit/` tests the services' logic without models or GPUs, with a directory per service and
`common/` for what they share. Run them in the tests image (`docker compose build server_test`), all
but the extraction service's, which need PyYAML and so run on the host for now:

```bash
docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \
    -m pytest -p no:cacheprovider tests/unit --ignore=tests/unit/llm_extraction_service

python3 -m pytest -p no:cacheprovider tests/unit/llm_extraction_service   # needs pytest, numpy, pyyaml
```

The others run on the host too, but those that need Flask or a full ffmpeg are skipped if it lacks
them.

## Integration tests

Each service has an integration test that drives it on its own. The commands, inputs and options are
in section 3 of each service's README.

| Command | Tests | Needs running |
|---|---|---|
| `docker compose run --rm server_test` | `server` | `server` |
| `docker compose run --rm asr_test` | `asr_service` | `asr_service` |
| `docker compose run --rm llm_extraction_test` | `llm_extraction_service` | `llm_extraction_service` |
| `docker compose run --rm video_test` | `video_service` | `video_service` |
| `docker compose run --rm e2e_test` | streaming to the whole stack; no checks of the results | everything |

- Build the tests image once with `docker compose build server_test`. `tests/integration/` is mounted,
  so edits to the tests need no rebuild.
- The inputs and ground truth are not in git and have to be supplied locally.
- `server_test` and `e2e_test` end the active session, so don't run them during a real one. The others
  make a session (`sessions/it-<id>/`) that only their service works on; a service that is busy
  finishes its session first.
- A test exits non-zero if a check fails. Its log is `logs/tests/<service>-<YYYYmmdd-HHMMSS>.log`.

### Testing recovery

`--restart-after <s>` on `asr_test`, `video_test` or `llm_extraction_test` tests that the service
resumes a session after a crash. Once the service has started on the test's session, the test
waits that many seconds, kills the service's container with SIGKILL (no shutdown, no clean-up)
and starts it again, while it goes on feeding the input. It then checks that the restarted
service logged `resuming after ...` and marked its output `ok`, and runs the same output checks
as without a restart (for `asr_test`, segments that don't overlap in time and boundaries against
the ground truth; its WER report, per segment, shows whether the restart lost or repeated words). Pick a time after the service has written some output
and before it finishes, e.g. `docker compose run --rm asr_test --restart-after 60` (the first
segment of the default audio ends at 37 s). The test talks to Docker through its socket, which
`docker-compose.yml` mounts into the test containers (`tests/integration/docker_api.py`).
`server_test` does the same to the server on every run, unless given `--no-restart`.

## Benchmarking

With `BENCHMARK=true` in `.env`, the model services time every `model.predict()` and add a JSON line
for each to `logs/benchmarks/<service>-<session>.jsonl`. Recreate the services with `start.sh` after
changing it. Only `predict()` is timed: not waiting for input, decoding video or writing results.

```json
{"time": 1766500000.1, "index": 3, "seconds": 0.2, "audio_seconds": 0.56, "final": false, "parts": {"asr": {"seconds": 0.15}, "diarizer": {"seconds": 0.05, "chunks": 1}}}
```

(The numbers are made up.) `index` counts a session's predictions from 0, and starts again if the
session is resumed. The rest depends on the service:

| Service | One prediction | Noted with it | `parts` |
|---|---|---|---|
| `asr_service` | an audio chunk | `audio_seconds` (new audio in it), `final` (the last one, which also ends the decoding) | `asr`; `diarizer`, with the `chunks` it scored (can be 0) |
| `llm_extraction_service` | a transcript segment | `segment`, `words` | one per category, with `input_tokens` and `output_tokens` |
| `video_service` | a frame | `objects` tracked | none |

To time a service on its own, start only that one and run its integration test; `e2e_test` times them
sharing the GPU. The first predictions after a service starts are slower (warm-up): leave them out.
Timing waits for the GPU to finish at the end of each part, so turn it off when not benchmarking.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| Starting fails with `bind source path does not exist` | A mounted directory is missing: run the `mkdir` in [Configure](#1-configure) |
| A model service keeps restarting or can't find a GPU | It was started without `start.sh`, or `nvidia` isn't Docker's default runtime (`docker info \| grep -i runtime`) |
| The model services fail after a reboot in MIG mode | The MIG instances have new UUIDs: run `start.sh --mig ...` again |
| `start.sh` ends with an error from `nmcli` | Only the hotspot failed; the services are already started. Check the interface name in `hotspot()` |
| The Jetson lost its Wi-Fi connection | The hotspot took the interface over (see [Build and start](#2-build-and-start)) |
| `video_service` can't download its model | The account behind `HF_TOKEN` needs access to [`facebook/sam3`](https://huggingface.co/facebook/sam3) |
| `llm_extraction_service` stops with `code index not found` | `terminology/index/` is missing: copy it in, or set `LLM_EXTRACTION_LINK=false` |
| Medications have no codes (`"atc": null`) | `atc.emb.npy` and `atc.codes.json` are missing from `terminology/index/` |
| A setting has no effect | The container wasn't recreated after `.env` changed, or `.env` predates a renamed setting: compare it with `.env.example` |
| The transcript stays empty | Only closed segments are written: after a speaker change past `ASR_SEGMENT_MIN_LENGTH`, a long pause, or the end of the session |
| No wound images | `logs/video.log` gives the session's best score at its end; compare it with `VIDEO_MIN_SCORE` |
| A session never shows as done on the dashboard | A service it waits for is down; the badge's tooltip says which. Start it while the session is still the newest |
| The dashboard shows a session as offline, or not at all | Check `logs/sync_agent.log` and `SYNC_DASHBOARD_URL`. Sessions older than `SYNC_MAX_AGE` aren't pushed |
| Extraction unit tests fail with `No module named 'yaml'` | The tests image lacks PyYAML: run them on the host (see [Unit tests](#unit-tests)) |

Each service logs to `logs/<name>.log`, and the model services' heartbeats are in `run/`.

## Layout

```
server/                   the client's HTTP API (api.py: the routes; listener.py: HTTP), sessions (sessions.py), uploads (uploads.py: the raw stores; converters.py: decoding and remuxing them), service heartbeats (services.py)
asr_service/              streaming speech recognition and diarization, segmented at speaker turns, sentence ends and pauses
llm_extraction_service/   live ePCR, extracted per segment (prompts/, schema.py, terminology_linker.py, terminology/index/)
video_service/            SAM 3 video segmentation
sync_agent/               pushes the sessions to the dashboard (agent.py: the loops; cloud.py: the dashboard's ingest API; sessions.py: reading the session directories)
dashboard/                web dashboard of a session's ePCR timeline, from what the sync agent pushes (app.py: the routes; store.py: what it keeps; epcr.py; static/)
common/                   shared WorkerService, StreamingModel, config, logging, file helpers
start.sh                  starts the services named, on the whole GPU or on MIG instances
tests/                    unit tests (unit/), integration tests (integration/: one per service, and the server's reference client), their Dockerfile
sessions/                 one directory per session (created at runtime)
logs/                     one log file per service, the test runs' logs (tests/) and prediction timings (benchmarks/)
run/                      the model services' heartbeats
hf_cache/                 the Hugging Face cache the model services share (weights downloaded once)
dashboard_data/           what the dashboard keeps of the pushed sessions
```
