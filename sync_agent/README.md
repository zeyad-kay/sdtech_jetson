# sync_agent

## 1. Description

Pushes sessions from the Jetson to the dashboard. The Jetson is on cellular, behind the carrier's
NAT, so nothing can connect to it; this service connects out instead. It only reads the session
directories, never writes to them.

It runs two loops, so a long upload doesn't hold up the live view:

- **Snapshots.** Every `SYNC_INTERVAL` seconds, sends each session that changed: its state, its
  extractions and its new wound images. A heartbeat every `SYNC_HEARTBEAT_INTERVAL` seconds tells
  the dashboard the Jetson is online.
- **Exports.** Once a session has stopped recording, uploads its MP3 and MP4 in pieces, going on
  from where it left off after a dropout.

It always sends the latest state rather than a list of changes, so a dropout loses nothing.

| File | Holds |
|---|---|
| `agent.py` | the two loops |
| `cloud.py` | the client of the dashboard's API |
| `sessions.py` | reading the session directories, and working out each session's state |

## 2. Setup

Needs Docker with Compose v2, and a reachable [dashboard](../dashboard/README.md). No GPU. The code
uses only the Python standard library.

From the repository root:

```bash
cp .env.example .env      # skip if you already have one; set SYNC_DASHBOARD_URL
mkdir -p sessions logs/tests
docker compose build sync_agent
docker compose up -d sync_agent
docker compose logs -f sync_agent    # "pushing /sessions to http://..."
```

If the dashboard can't be reached, it logs one warning and keeps retrying.

Settings, in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `SYNC_DASHBOARD_URL` | `http://127.0.0.1:8080` | the dashboard to push to |
| `SYNC_INTERVAL` | `2` | seconds between passes |
| `SYNC_HEARTBEAT_INTERVAL` | `10` | seconds between heartbeats |
| `SYNC_LIVE_WINDOW` | `120` | an unfinished session is `stalled` once nothing has changed for this many seconds |
| `SYNC_MAX_AGE` | `86400` | only push sessions at most this many seconds old; `0` pushes all, recordings included |
| `SYNC_CHUNK_SIZE` | `1048576` | bytes per request when uploading a recording |
| `SYNC_TIMEOUT` | `30` | seconds to wait for the dashboard |

`SESSIONS_DIR`, `LOGS_DIR` and `LOG_LEVEL` are shared by the services. Code edits need
`docker compose restart sync_agent`; `.env` changes need `docker compose up -d sync_agent`.

## 3. Running the tests

Build the tests image once: `docker compose build server_test`. Then:

```bash
docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \
    -m pytest -p no:cacheprovider tests/unit/sync_agent
```

These include pushing to a real dashboard started by the tests. There is no separate integration
test.

## 4. API

It serves none. It is a client of the dashboard's `/ingest` API, whose spec is in the
[dashboard README](../dashboard/README.md#device-api). There is no authentication yet, so use an
`https://` URL and a trusted network path for real patient data.

## 5. Model

None. The service runs on the CPU.

## 6. Inputs and outputs

**Inputs**, read from `sessions/<id>/`:

| File | Used for |
|---|---|
| `session.json` | which services the session waits for, and its age |
| `extractions/*.json` | the ePCR data, sent as written |
| `video/wounds/` | wound images and `.box` files |
| `audio/audio.mp3`, `video/video.mp4` | the recordings |
| the `.done` markers | the session's state, and any problems |

**Outputs.** It writes nothing to the sessions. It sends the dashboard the wound files, the
recordings, and a gzipped snapshot of each session:

```json
{
  "id": "3f9a12c4",
  "started": 1764700000.0,
  "updated": 1764700120.5,
  "state": "processing",
  "live": true,
  "waiting": ["extraction"],
  "problems": [{"what": "wound detection", "status": "failed"}],
  "has_epcr": true,
  "extractions": {"vital_signs": [], "progress": {"segment": 4, "start": 95.1, "end": 118.0}},
  "wounds": [{"name": "000012.340.jpg", "time": 1764700020.1, "seconds": 12.34, "url": "...", "boxes": "..."}],
  "download": {"url": "/api/sessions/3f9a12c4/download", "files": ["audio.mp3", "video.mp4"]}
}
```

`extractions` has one key per file in `extractions/`. `download` is `null` until there is an export.

| State | Means |
|---|---|
| `recording` | the server hasn't marked both recordings complete |
| `processing` | recorded, but a model service hasn't finished |
| `stalled` | either of the above, with no change for `SYNC_LIVE_WINDOW` seconds |
| `done` | everything is marked complete; `problems` lists any marker that isn't `ok` |
