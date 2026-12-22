# video_service

## 1. Description

Finds wounds in a session's video as it is recorded. It follows `video/video.ts` as the server
writes it, runs every frame through SAM 3 with a text prompt (`wound`), and saves the frames that
have a confident detection, with their bounding boxes. The dashboard shows those images.

The service works on the newest session only. If it is restarted mid-session, it carries on after
the last frame it processed: the video is decoded again from its start, but earlier frames are not
segmented again.

| File | Holds |
|---|---|
| `service.py` | the session steps, on top of `common/service.py` |
| `reader.py` | `FrameReader`, decodes the video as it grows |
| `model.py` | `Sam3`, segmentation and tracking |

## 2. Setup

Needs:

- a Jetson with JetPack, and an NVIDIA GPU
- Docker with Compose v2 and the NVIDIA Container Toolkit, with `nvidia` as the default runtime
  ([how to set it](../README.md#prerequisites))
- about 35 GB of disk for the image, plus the model weights
- a Hugging Face token whose account has access to the gated
  [`facebook/sam3`](https://huggingface.co/facebook/sam3); request it on the model page

The image is built on `nvcr.io/nvidia/pytorch:25.08-py3` with ffmpeg, `transformers`, `accelerate`
and `av`.

From the repository root:

```bash
cp .env.example .env      # skip if you already have one; set HF_TOKEN
mkdir -p sessions logs/tests run hf_cache
docker compose build video_service
sudo ./start.sh video_service              # on the whole GPU
sudo ./start.sh --mig video_service 1g     # or on a MIG instance
docker compose logs -f video_service       # ready at "waiting for a session"
```

Use one of the two `start.sh` lines. Start it through `start.sh` rather than `docker compose up`,
which leaves the service without a GPU. Switching between the two modes stops the other GPU
services, and `start.sh` also brings up a Wi-Fi hotspot: see the
[main README](../README.md#2-build-and-start). The first start downloads the weights to `hf_cache/`.

Settings, in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `VIDEO_PROMPT` | `wound` | what SAM 3 looks for |
| `VIDEO_MIN_SCORE` | `0.9` | lowest detection score, 0–1, for a frame to be saved |
| `VIDEO_JPEG_QUALITY` | `90` | quality of the saved frames, 1–95 |
| `VIDEO_PROBE_TIMEOUT` | `60` | seconds the video file may exist without a readable stream before the session fails |
| `VIDEO_POLL_INTERVAL` | `0.05` | seconds between checks for new frames |

Shared by the model services: `SESSION_MAX_AGE`, `SESSION_ABANDON_TIMEOUT`, `SESSIONS_DIR`,
`LOGS_DIR`, `STATUS_DIR` and `LOG_LEVEL`. Code edits need `docker compose restart video_service`;
`.env` changes need `start.sh` again.

## 3. Running the tests

Build the tests image once: `docker compose build server_test`.

**Unit tests** (no GPU or model):

```bash
docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \
    -m pytest -p no:cacheprovider tests/unit/video_service
```

**Integration test.** Needs the service running and idle, but not the server. It feeds a clip in
real time, and checks that at least one frame was saved and that every image and `.box` file is
valid.

```bash
docker compose run --rm video_test --video-file /tests/integration/video/inputs/<clip>.mp4
```

Put a clip that shows a wound in `tests/integration/video/inputs/` (clips are not in git). Without
`--video-file`, the test uses `video.mp4` there. Other options: `--restart-after <s>` kills the
service that far in and checks it resumes, `--dry-run` prints what would be fed, and `--help` lists
the rest. Results go to `logs/tests/`.

If no frame is saved, `logs/video.log` gives the best score the session reached, to compare with
`VIDEO_MIN_SCORE`.

## 4. API

None. The service doesn't talk to clients: it reads and writes files in the session directory.

## 5. Model

[`facebook/sam3`](https://huggingface.co/facebook/sam3), run on the GPU through `transformers` in
`float16`. It takes one RGB frame at a time and tracks the prompted objects across the video,
returning each object's id, score and bounding box. Tracking starts afresh for each session, and
after a restart.

## 6. Inputs and outputs

**Inputs**, in `sessions/<id>/`:

| File | Format |
|---|---|
| `video/video.ts` | H.264 in MPEG-TS, read as it grows |
| `video/video.ts.done` | says the video is complete |

**Outputs**, in `sessions/<id>/video/`:

| File | Holds |
|---|---|
| `wounds/<seconds>.jpg` | a frame with a detection scoring at least `VIDEO_MIN_SCORE` |
| `wounds/<seconds>.box` | that frame's boxes, one `x0 y0 x1 y1` line of pixels each |
| `progress.json` | how far it got, updated every frame |
| `wounds.done` | `{"status": ...}`, written after the last frame |

`<seconds>` is the frame's position in the video, such as `000012.340`. `wounds/` is only created
with the first saved frame.

```
# wounds/000012.340.box
412 230 588 371
```

```json
{"frames": 371, "seconds": 12.333, "saved": 4, "best_score": 0.94, "best_seconds": 12.3}
```

`best_score` is `null` until something is detected. The status is `ok`, `failed` or `abandoned` (the
video was never marked complete and the session went quiet for `SESSION_ABANDON_TIMEOUT` seconds).

The service also writes a heartbeat, `STATUS_DIR/video_service.json`, every 5 seconds.
