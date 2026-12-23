# asr_service

## 1. Description

Transcribes a session's audio live and says who spoke when. It follows `audio/audio.pcm` as the
server writes it, and writes the transcript as timed, speaker-labelled words grouped into segments.
The LLM extraction service reads those segments.

A segment closes when:

- the speaker changes, once the segment is at least `ASR_SEGMENT_MIN_LENGTH` seconds long (so a
  segment can hold several speakers); with diarization off, at the next sentence end instead
- nobody has spoken for `ASR_SEGMENT_PAUSE` seconds
- the session ends

The service works on the newest session only. If it is restarted mid-session, it keeps the segments
already written and transcribes from the end of the last one. Speakers are then numbered from 0
again, so a speaker's number may change.

| File | Holds |
|---|---|
| `service.py` | the session steps, on top of `common/service.py` |
| `reader.py` | `PcmReader`, reads the audio as it grows |
| `model.py` | `Nemotron`, speech recognition and diarization |
| `segments.py` | grouping words into segments |

## 2. Setup

Needs:

- a Jetson with JetPack, and an NVIDIA GPU
- Docker with Compose v2 and the NVIDIA Container Toolkit, with `nvidia` as the default runtime
  ([how to set it](../README.md#prerequisites))
- about 33 GB of disk for the image, plus the model weights
- a Hugging Face token

The image is built on `nvcr.io/nvidia/nemo-speech:26.07.00` with `transformers==5.21.0`.

From the repository root:

```bash
cp .env.example .env      # skip if you already have one; set HF_TOKEN
mkdir -p sessions logs/tests run hf_cache
docker compose build asr_service
sudo ./start.sh asr_service              # on the whole GPU
sudo ./start.sh --mig asr_service 1g     # or on a MIG instance
docker compose logs -f asr_service       # ready at "waiting for a session"
```

Use one of the two `start.sh` lines. Start it through `start.sh` rather than `docker compose up`,
which leaves the service without a GPU. Switching between the two modes stops the other GPU
services, and `start.sh` also brings up a Wi-Fi hotspot: see the
[main README](../README.md#2-build-and-start). The first start downloads the weights to `hf_cache/`.

Settings, in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `ASR_LANGUAGE` | `en-US` | transcription language |
| `ASR_NUM_LOOKAHEAD_TOKENS` | `6` | higher is more accurate, with more latency |
| `ASR_DIARIZE` | `true` | label speakers |
| `ASR_DIARIZATION_MODE` | `low_latency` | `low_latency` (1.04 s), `very_low_latency` (0.64 s) or `ultra_low_latency` (0.32 s); lower is less accurate |
| `ASR_SEGMENT_MIN_LENGTH` | `30` (`10` in `.env.example`) | seconds a segment holds before it can close at a speaker change |
| `ASR_SEGMENT_PAUSE` | `10` | seconds of silence that close a segment |
| `ASR_POLL_INTERVAL` | `0.05` | seconds between checks for new audio |
| `SAMPLING_RATE` | `16000` | rate of the PCM; shared with the server |

Shared by the model services: `SESSION_MAX_AGE`, `SESSION_ABANDON_TIMEOUT`, `SESSIONS_DIR`,
`LOGS_DIR`, `STATUS_DIR` and `LOG_LEVEL`. Code edits need `docker compose restart asr_service`;
`.env` changes need `start.sh` again.

## 3. Running the tests

Build the tests image once: `docker compose build server_test`.

**Unit tests** (no GPU or model):

```bash
docker run --rm -v "$PWD":/repo -w /repo --entrypoint python3 jetson_model_framework-tests \
    -m pytest -p no:cacheprovider tests/unit/asr_service
```

**Integration test.** Needs the service running and idle, but not the server. It feeds audio in
real time and checks the segments against the ground truth.

```bash
docker compose run --rm asr_test
docker compose run --rm asr_test --restart-after 60   # also kill the service 60 s in, and check it resumes
```

| Option | Effect |
|---|---|
| `--audio-file <path>` | another clip, 16 kHz mono PCM; skips the ground-truth checks |
| `--segment-tolerance <s>` | how far a segment's start and end may be off (default 5) |
| `--dry-run` | print what would be fed, without running |
| `--help` | every option |

It needs `tests/integration/asr/inputs/audio.pcm` and `ground_truth/segments.json`, which are not
in git; `tests/integration/asr/main.py` says how to make the audio. The segment checks depend on
`ASR_SEGMENT_MIN_LENGTH`, so run with the value the ground truth was made for. The ground truth comes
from other models than the service's: `nvidia/parakeet-tdt-0.6b-v3` for the words and
`nvidia/diar_streaming_sortformer_4spk-v2` for the speakers. The word error rate
is reported but never fails the test. Results go to `logs/tests/`.

## 4. API

None. The service doesn't talk to clients: it reads and writes files in the session directory.

## 5. Model

| Model | Does |
|---|---|
| [`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | streaming speech recognition |
| [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization) | streaming diarization; only loaded with `ASR_DIARIZE` |

Both run on the GPU through `transformers`. Each word goes to the speaker who talks the longest
around its start, or the nearest one if nobody does.

## 6. Inputs and outputs

**Inputs**, in `sessions/<id>/`:

| File | Format |
|---|---|
| `audio/audio.pcm` | raw 16-bit little-endian mono PCM at `SAMPLING_RATE`, read as it grows |
| `audio/audio.pcm.done` | says the audio is complete |

**Outputs**, in `sessions/<id>/`:

| File | Holds |
|---|---|
| `transcript/segments.json` | every closed segment so far, replaced atomically when one closes |
| `transcript/segments.json.done` | `{"status": ...}`, written after the last segment |

```json
[
  {
    "segment_id": 1,
    "start": 0.48,
    "end": 31.2,
    "text": [
      {"word": "Blood", "start": 0.48, "end": 0.72, "speaker": 0},
      {"word": "pressure", "start": 0.72, "end": 1.2, "speaker": 0}
    ]
  }
]
```

Times are seconds from the start of the session. `speaker` counts from 0 in order of first
arrival; it is `null` if nobody was heard yet, and absent with `ASR_DIARIZE=false`. The status is
`ok`, `failed` or `abandoned` (the audio was never marked complete and the session went quiet for
`SESSION_ABANDON_TIMEOUT` seconds).

The service also writes a heartbeat, `STATUS_DIR/asr_service.json`, every 5 seconds.
