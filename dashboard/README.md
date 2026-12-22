# dashboard

## 1. Description

The web page that shows a session's electronic Patient Care Report (ePCR): injuries on a body map,
wound images, vital signs, medical history, and a timeline of the patient's condition, medications
and interventions. It follows live sessions and offers the recordings for download.

It is meant to run in the cloud. The Jetson's [sync agent](../sync_agent/README.md) pushes the
sessions to it; it stores them and serves the page from that copy. It never reads the Jetson's
session directories. For the demo, both run on the Jetson.

| File | Holds |
|---|---|
| `app.py` | the routes |
| `store.py` | storing what the sync agent pushes |
| `epcr.py` | building the page's ePCR from the extractions |
| `static/` | the page |

### The page

The page re-reads the selected session every 2 s, and the list of sessions every 10 s. It loads
nothing from the internet but the dashboard.

- **Header:** the patient's sex and age (`aggregate_demographics`, with a `?` on one the transcript gave more than one value for; the tooltip adds the weight, how many statements agree and the other values), the
  latest mechanism of injury (its trauma type, cause and details: "Blunt · Fall: from a ladder of about 3 m"), and the session's state, from its done markers: **Recording**
  until the server marks both recordings complete, then **Processing** until every service
  the session is for (its `session.json`) marks its output complete, then **Done**. A session
  still recording or processing whose files haven't changed for `SYNC_LIVE_WINDOW`
  seconds shows as **Stalled** (a service may be down), and one still recording or
  processing while the dashboard hasn't heard from the device at all for
  `DASHBOARD_OFFLINE_AFTER` seconds as **Offline** (no coverage, or the Jetson is off; also
  after the dashboard restarts, until the device is next heard from). A marker whose status
  isn't `ok` (`failed`, `abandoned`, `aborted`) is added to the badge, e.g. *Done · extraction
  failed* (*N problems* for several), and turns it amber; its tooltip gives the last update,
  what the session still waits for, and every problem. The dashboard lists every session it
  holds, and keeps them.
- **Download** (top right): downloads `session-<id>.zip` (uncompressed, streamed) with the
  recordings the server exported (`audio.mp3`, `video.mp4`) that the dashboard holds whole.
  The button is enabled once the session has ended and at least one has been uploaded from
  the device; until then it is disabled, and its tooltip says why. Uploads are written to a
  `.part` file and renamed when complete, so the zip never holds a half-uploaded file.
- **Injuries:** the items of `patient_condition` that name a body part. A
  front and back body map marks each where its name or body site names a body part (*left
  side of the neck*, *jaw*, *chest*…). The locations are numbered: a badge on the map and a
  chip (number and name) per location, and the list below gives every injury with the
  numbers of its locations, so injuries at the same spot share a number. An item that names
  no body part has no location, and a side that isn't named marks both. Clicking a badge, chip
  or list item finds it on the timeline. The bottom half of the panel shows the wound images a model
  predicts into the session's `video/wounds/*.jpg` (or `.jpeg`, `.png`), one at a time, in video order (by the
  timestamp in the name, `000012.340.jpg`), with how far into the video each was taken
  (images without one come last, captioned with their clock time). The **Boxes** switch (on
  by default, remembered by the browser) draws each image's bounding boxes (its `.box` file)
  over it. The latest shows by default and new ones replace it as they arrive; the left and
  right arrows (or the arrow keys) step through the rest, and clicking an image opens it full size.
- **Medical history** (right column, top): the medical history grouped by kind (allergies,
  medications, baseline conditions, prior symptoms, surgeries, substance use), and a relative's history (its `member`) under
  family history, named after the relative; each item's quotes with when it was first mentioned;
  hover or focus one for every time it was mentioned. It isn't on the timeline.
- **Vital signs** (right column, bottom): the latest reading of each vital sign (BP, MAP, HR,
  SpO₂, RR, EtCO₂, temperature, GCS, glucose, …) as a tile with when it was read; hover or
  focus one for a chart of all its readings over time (systolic and diastolic for BP). A reading
  the transcript says was taken earlier (`"timing": "earlier"`: "initial BP was 188/111", "improved
  from 91%") is left out of both, since its time is only when it was said. Vital signs aren't on
  the timeline.
- **Patient timeline:** three lanes on one time axis. *Patient condition* is the patient's
  condition (its injuries and symptoms), *Medications* the
  medication administrations (a bolus is an event, an infusion a bar from start to stop, with
  a dot at each rate change), *Interventions* the interventions. Times are elapsed from the
  start of the recording. Hover or focus an event for its details, every time it was
  mentioned and the transcript quotes; a lane labels at most three rows of events, and the
  rest show as dots with the same details.
- **Controls:** the session picker (each with its start time, its state unless done, and ⚠ if
  it has problems; by default the newest live session with an ePCR, else the newest live one,
  else the newest with an ePCR, else the newest; `?session=<id>` in the URL picks one, and
  picking one sets it), the visible span (10 min, 20 min, 1 h, All), and **Follow**, which
  keeps the latest events in view, turns off when you scroll back or click an injury, and
  back on when you scroll to the end.

## 2. Setup

Needs Docker with Compose v2. No GPU. The image (Ubuntu 24.04) installs Python and Flask.

From the repository root:

```bash
cp .env.example .env      # skip if you already have one
mkdir -p dashboard_data logs/tests
docker compose build dashboard
docker compose up -d dashboard
```

Open `http://<host>:8080/`. A session appears once the sync agent has pushed it. To run the
dashboard on another machine, see
[Deploying the dashboard separately](../README.md#deploying-the-dashboard-separately).

> There is no authentication. Anyone who can reach the port can read the patient data and push
> to it, so put it behind something that controls access before using it for real patients.

Settings, in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `DASHBOARD_HOST`, `DASHBOARD_PORT` | `0.0.0.0`, `8080` | where it is served |
| `DASHBOARD_DATA_DIR` | `/data` | where it keeps the sessions, in the container (`./dashboard_data` on the host) |
| `DASHBOARD_OFFLINE_AFTER` | `30` | a live session shows as offline after this many seconds without hearing from the Jetson |

`LOGS_DIR` and `LOG_LEVEL` are shared by the services. Code edits need
`docker compose restart dashboard`; `.env` changes need `docker compose up -d dashboard`.
Sessions are kept until you delete them from `dashboard_data/`.

## 3. Running the tests

Build the tests image once: `docker compose build server_test`. Then:

```bash
docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \
    -m pytest -p no:cacheprovider tests/unit/dashboard
```

The sync agent's unit tests also push to a real dashboard. There is no separate integration test.

## 4. API

Errors are `{"error": <why>}` with their status. A request body may hold at most 64 MiB (`413`).

### Browser API

| Request | Reply |
|---|---|
| `GET /` | the page |
| `GET /static/<file>` | its scripts and styles |
| `GET /api/sessions` | every session, newest first: `[{id, started, updated, state, live, waiting, problems, has_epcr}]` |
| `GET /api/sessions/<id>` | one session, with `epcr`, `wounds` and `download` (see [section 6](#6-inputs-and-outputs)). Has an `ETag`: `304` while unchanged |
| `GET /api/sessions/<id>/wounds/<name>` | a wound image, or its `.box` file |
| `GET /api/sessions/<id>/download` | `session-<id>.zip` with the recordings held whole; `404` until there is one |

An unknown session gets `404`.

### Device API

Used by the sync agent. Any of these requests counts as hearing from the Jetson.

| Request | Body | Reply |
|---|---|---|
| `POST /ingest/heartbeat` | none | `{"sessions": {<id>: <etag>}}`, the snapshots held |
| `GET /ingest/sessions/<id>` | none | `{"etag", "wounds": {<name>: <time_ms>}, "exports": {<name>: {"received", "size", "complete"}}}` |
| `PUT /ingest/sessions/<id>` | `{"etag", "snapshot"}` as JSON, optionally gzipped | `204` |
| `PUT /ingest/sessions/<id>/wounds/<name>?time=<ms>` | a `.jpg`, `.jpeg`, `.png` or `.box` file | `204` |
| `PUT /ingest/sessions/<id>/exports/<name>?offset=<n>&size=<total>` | the next bytes of `audio.mp3` or `video.mp4` | `200 {"received", "size", "complete"}` |

An export piece that isn't the next one gets `409` with the same body: go on from `received`.
`offset=0` starts the file over. Bad parameters or bodies get `400`.

## 5. Model

None. The dashboard runs on the CPU, and builds the ePCR from the extractions without a model.

## 6. Inputs and outputs

**Inputs:** what the sync agent pushes, namely each session's snapshot
([its format](../sync_agent/README.md#6-inputs-and-outputs)), wound images with their `.box` files,
and recordings.

**Outputs:** the page and the API above, and what it stores in `DASHBOARD_DATA_DIR/<id>/`:

| File | Holds |
|---|---|
| `snapshot.json` | the latest snapshot, its ETag, and when it came |
| `wounds/` | the wound images and `.box` files |
| `exports/` | the recordings; `<name>.part` and `<name>.size` while one is uploading |

`GET /api/sessions/<id>` returns:

```json
{
  "id": "3f9a12c4",
  "started": 1764700000.0,
  "updated": 1764700120.5,
  "state": "recording",
  "live": true,
  "waiting": ["audio recording", "video recording", "transcription", "extraction", "wound detection"],
  "problems": [],
  "wounds": [{"name": "000012.340.jpg", "time": 1764700020.1, "seconds": 12.34, "url": "...", "boxes": "..."}],
  "download": null,
  "epcr": {
    "medications": [], "interventions": [], "vital_signs": [], "demographics": [],
    "mechanism_of_injury": [], "medical_history": [], "patient_condition": []
  }
}
```

`epcr` is `null` until the first segment has been extracted. Each of its items has `quotes` (the
words said), `times` (when, in seconds from the start of the session), and `time`, the earliest;
medications have `start_time` and `end_time` instead of `time`. `state` is the one the sync agent
reported, or `offline`.
