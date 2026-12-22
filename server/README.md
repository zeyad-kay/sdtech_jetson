# server

## 1. Description

The HTTP API the phone app talks to. It starts and stops recording sessions, takes the audio and
video the phone uploads, and turns them into the recordings the model services read:

- audio (AAC) is decoded to raw PCM, `audio/audio.pcm`
- video (MP4 chunks) is remuxed, not re-encoded, to MPEG-TS, `video/video.ts`

Both grow while the session is recorded. After the session stops, the server exports
`audio/audio.mp3` and `video/video.mp4` in the background.

One session is active at a time. The server never calls the model services: they find sessions on
disk, and the server reads their heartbeat files to tell which are up. If the server dies while
recording, it carries on with the session when it restarts, provided the recordings changed within
`SERVER_RESUME_WINDOW` seconds (see [If the server dies](#if-the-server-dies)). `docker compose stop`
ends the active session instead.

| File | Holds |
|---|---|
| `api.py` | the routes |
| `listener.py` | the HTTP server |
| `sessions.py` | sessions: create, stop, resume, export |
| `uploads.py` | storing the uploads |
| `converters.py` | decoding the audio, remuxing the video |
| `services.py` | the model services' heartbeats |

## 2. Setup

Needs Docker with Compose v2. No GPU. The image (Ubuntu 24.04) installs Python and ffmpeg; the
code uses only the standard library.

From the repository root:

```bash
cp .env.example .env      # skip if you already have one
mkdir -p sessions logs/tests run
docker compose build server
docker compose up -d server
tail -f logs/server.log   # "listening on http://0.0.0.0:8000"
```

The server logs to `logs/server.log` only, not to `docker compose logs`. It uses host networking,
so clients reach it at the Jetson's address. `start.sh` also starts a Wi-Fi hotspot the phone can
join (see the [main README](../README.md#2-build-and-start)).

Settings, in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `SERVER_HOST`, `SERVER_PORT` | `0.0.0.0`, `8000` | where the API listens |
| `SERVER_UPLOAD_MAX_AUDIO_BYTES` | `2097152` | largest audio upload (2 MiB) |
| `SERVER_UPLOAD_MAX_VIDEO_BYTES` | `134217728` | largest video chunk (128 MiB) |
| `SERVER_RESUME_WINDOW` | `1800` | carry on with an interrupted session if it changed within this many seconds; `0` never. Keep it at most `SESSION_ABANDON_TIMEOUT` |
| `SERVER_MONITOR` | `true` | check the heartbeats in the background and log changes |
| `SERVER_MONITOR_INTERVAL` | `20` | seconds between those checks |
| `SERVER_STATUS_TIMEOUT` | `15` | a service with an older heartbeat counts as down |
| `SAMPLING_RATE` | `16000` | rate of the decoded PCM; shared with the ASR service |

`SESSIONS_DIR`, `LOGS_DIR`, `STATUS_DIR` and `LOG_LEVEL` are shared by the services. Code edits
need `docker compose restart server`; `.env` changes need `docker compose up -d server`.

## 3. Running the tests

Build the tests image once: `docker compose build server_test`.

**Unit tests** (no running server needed):

```bash
docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \
    -m pytest -p no:cacheprovider tests/unit/server
```

**Integration test.** Uploads media in real time as the phone does, and compares what the server
makes of it with the ground truth. By default it also kills the server twice to test recovery.

```bash
docker compose up -d server
docker compose run --rm server_test                # with the two crashes
docker compose run --rm server_test --no-restart   # without them
```

> Starting a session ends the active one, so don't run it during a real session. Any model
> service that is running will process the test's sessions too.

It needs `audio.aac` and `video.mp4` in `tests/integration/server/inputs/`, and matching files in
`ground_truth/`. They are not in git; the ffmpeg commands that make them are at the top of
`tests/integration/server/main.py`. Results go to `logs/tests/server-<time>.log`, and the exit
code is non-zero if a check fails.

## 4. API

JSON replies over plain HTTP on port 8000. There is **no authentication or encryption**: expose it
only to a trusted network.

| Request | Does |
|---|---|
| `POST /sessions` | start a session |
| `POST /sessions/<id>/stop` | stop it, once everything is uploaded |
| `PUT /sessions/<id>/audio?offset=<n>` | upload the audio stream's bytes from byte `n` |
| `GET /sessions/<id>/audio` | bytes of audio the server holds |
| `PUT /sessions/<id>/video/<n>` | upload video chunk `n` (from 0), a whole MP4 file |
| `GET /sessions/<id>/video` | video chunks the server holds |

### Start a session

`POST /sessions`, no body. A session still active is stopped first. Reply `201`:

```json
{
  "session_id": "3f9a12c4",
  "audio_upload_url": "http://192.168.4.1:8000/sessions/3f9a12c4/audio",
  "video_upload_url": "http://192.168.4.1:8000/sessions/3f9a12c4/video",
  "max_audio_bytes": 2097152,
  "max_video_bytes": 134217728,
  "services": {"asr_service": true, "llm_extraction_service": true, "video_service": false}
}
```

`services` says which model services are up. One that is down picks the session up when it is back,
if it is still the newest session.

### Upload

Each `PUT` needs a `Content-Length`. Upload each stream in order, one request at a time, always
from the position the server last reported. A `PUT` that succeeds and a `GET` both reply `200`:

```json
{"received": 245760}
```

`received` is bytes for audio and chunks for video, so it is also the next `offset` or chunk
number. By the time an upload gets `200`, it is safely on disk. An upload is stored whole or not at
all.

### Stop a session

`POST /sessions/<id>/stop`, no body. Replies `200` once both recordings are finished:

```json
{"session_id": "3f9a12c4", "audio_received": 2126039, "video_received": 127}
```

Check the counts against what you uploaded.

### Errors

Every error reply has `"error"`, a message.

| Status | When | Also has |
|---|---|---|
| `400` | bad `offset`, chunk number or `Content-Length` | |
| `404` | unknown URL, or a session this run of the server doesn't know | |
| `405` | the URL takes another method | |
| `409` | upload: not the next piece (a gap, or already stored); go on from `received` | `received` |
| `409` | stop: the session isn't the active one | |
| `410` | the session has stopped and takes no more uploads | `received` |
| `411` | no `Content-Length` | |
| `413` | body too large | `max_bytes` |
| `500` | the server couldn't start the session or store the upload; retry | |

### Client loop

```
received = GET                        # when (re)connecting
every few seconds, and when the recording ends:
    while there is more past received:
        received = PUT(next piece).received
        on 409:           use the reply's received
        on network error: back off (1, 2, 4 ... s), then received = GET
POST /sessions/<id>/stop              # once everything is uploaded
```

With `Expect: 100-continue`, a refused upload is refused before its body is sent, which saves
resending a large chunk whose reply was lost. `tests/integration/server/client.py` is a reference
client.

Upload the audio's backlog before the video's when catching up after a dropout: the transcript and
the extraction need only the audio. The transcript lags the recording by the upload interval, and
the video service by the chunk length.

### Recording on the phone

| | Android | iOS |
|---|---|---|
| Audio, one growing ADTS file | `MediaRecorder` with `OutputFormat.AAC_ADTS` | Core Audio's `kAudioFileAAC_ADTSType` |
| Video, one MP4 per chunk | `MediaRecorder.setNextOutputFile` | a new `AVAssetWriter` per chunk |
| Allowing plain HTTP | cleartext traffic for the server's address in a network security config (API 28+) | `NSAllowsLocalNetworking` in Info.plist, and the Local Network permission |

48 kbps mono audio is plenty for speech. Video chunks of a few to 20 seconds are usual.

### With curl


```bash
curl -X POST http://localhost:8000/sessions
curl -T audio.aac "http://localhost:8000/sessions/<id>/audio?offset=0"
curl -T chunk0.mp4 http://localhost:8000/sessions/<id>/video/0
curl -X POST http://localhost:8000/sessions/<id>/stop
```

### If the server dies

It restarts on its own and makes the interrupted session active again, if that is the newest session,
neither recording was marked complete, and it changed within `SERVER_RESUME_WINDOW` seconds. The
client needs nothing special: its uploads fail for a while, then go on from the server's `received`.

- Nothing acknowledged is lost, because every upload is on disk before its reply.
- The audio is decoded again from its start, and only what `audio.pcm` lacks is appended.
- The video goes on from the last chunk recorded in `video/remuxed.json`.
- Any other session left unfinished is marked `aborted`, so the model services stop waiting for it.
- Exports that were cut short are made again.

## 5. Model

None. The server runs on the CPU.

## 6. Inputs and outputs

**Inputs**

| Input | Format |
|---|---|
| Audio | one continuous AAC stream in ADTS format, cut anywhere. Any sample rate and bitrate. Not M4A, and not a separate recording per upload |
| Video | MP4 files numbered from 0, each starting on a keyframe. Only the first video stream is used; its audio is ignored |
| Heartbeats | `STATUS_DIR/<service>.json`, written by the model services |

**Outputs**, in `sessions/<id>/`:

| File | Holds |
|---|---|
| `session.json` | `{"id", "created", "services"}`; how the services find the session |
| `audio/audio.aac` | the audio as uploaded |
| `audio/audio.pcm` | 16-bit little-endian mono PCM at `SAMPLING_RATE`; read by the ASR service |
| `video/chunks/<nnnnnn>.mp4` | uploaded chunks, deleted once converted |
| `video/video.ts` | MPEG-TS; read by the video service |
| `video/rejected/` | chunks that couldn't be read; the video goes on without them |
| `video/remuxed.json` | conversion progress, for recovery; deleted when the video finishes |
| `audio/audio.mp3`, `video/video.mp4` | the exports, made after the stop |
| `audio/audio.pcm.done`, `video/video.ts.done` | `{"status": ...}`, written when that recording is complete |

A done marker's status is `ok`, `failed` (the conversion failed part way) or `aborted` (the server
died and did not carry on with the session).
