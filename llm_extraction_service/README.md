# llm_extraction_service

## 1. Description

Builds a session's electronic Patient Care Report (ePCR) from its transcript, live. Each time the
ASR service closes a segment, this service asks an LLM what the segment states in each of seven
categories, checks the answers, and adds them to the report:

`medications`, `interventions`, `vital_signs`, `mechanism_of_injury`, `demographics`,
`medical_history`, `patient_condition`

Every item must quote the transcript word for word. Quotes that aren't in the segment are dropped,
as are items left with none and items that don't fit `schema.py`. Quote times come from the
transcript, never from the model.

The service works on the newest session only. If it is restarted mid-session, it carries on after
the last segment it finished.

| File | Holds |
|---|---|
| `service.py` | the session steps, on top of `common/service.py` |
| `reader.py` | `SegmentReader`, reads new segments |
| `model.py` | `QwenExtractor`, prompting and parsing |
| `schema.py` | what each category accepts, and the merging into aggregates |
| `terminology_linker.py` | attaching ATC codes to medications |
| `prompts/separated/<category>.txt` | one prompt per category |
| `prompts/_shared.yaml` | text the prompts share |

The entities, routes and causes in `_shared.yaml` must match `schema.py`, or the service won't
start.

## 2. Setup

Needs:

- a Jetson with JetPack, and an NVIDIA GPU
- Docker with Compose v2 and the NVIDIA Container Toolkit, with `nvidia` as the default runtime
  ([how to set it](../README.md#prerequisites))
- about 35 GB of disk for the image, plus the model weights
- a Hugging Face token
- for medication codes, the ATC index: `atc.emb.npy` and `atc.codes.json` in
  `llm_extraction_service/terminology/index/`. It is not in git, so copy it in, or set
  `LLM_EXTRACTION_LINK=false`

The image is built on `nvcr.io/nvidia/pytorch:25.08-py3` with `transformers` and `accelerate`.

From the repository root:

```bash
cp .env.example .env      # skip if you already have one; set HF_TOKEN
mkdir -p sessions logs/tests run hf_cache
docker compose build llm_extraction_service
sudo ./start.sh llm_extraction_service              # on the whole GPU
sudo ./start.sh --mig llm_extraction_service 2g     # or on a MIG instance
docker compose logs -f llm_extraction_service       # ready at "waiting for a session"
```

Use one of the two `start.sh` lines. Start it through `start.sh` rather than `docker compose up`,
which leaves the service without a GPU, so it fails at startup. Switching between the two modes
stops the other GPU services, and `start.sh` also brings up a Wi-Fi hotspot: see the
[main README](../README.md#2-build-and-start). The first start downloads the weights to `hf_cache/`.

Settings, in `.env`:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_EXTRACTION_MODEL` | `Qwen/Qwen3-4B-Instruct-2507` | Hugging Face id of the model |
| `LLM_EXTRACTION_LINK` | `true` | attach ATC codes to medications |
| `LLM_EXTRACTION_POLL_INTERVAL` | `0.5` | seconds between checks for new segments |
| `LLM_EXTRACTION_DIR` | this directory | where `terminology/index/` is |
| `LLM_EXTRACTION_PROMPTS_DIR` | `<LLM_EXTRACTION_DIR>/prompts` | the prompts |

Shared by the model services: `SESSION_MAX_AGE`, `SESSION_ABANDON_TIMEOUT`, `SESSIONS_DIR`,
`LOGS_DIR`, `STATUS_DIR` and `LOG_LEVEL`. Code and prompt edits need
`docker compose restart llm_extraction_service`; `.env` changes need `start.sh` again.

## 3. Running the tests

**Unit tests** (no GPU or model). Run them on the host, with `pytest`, `numpy` and `pyyaml`
installed; the tests image doesn't have PyYAML, which some of them import.

```bash
python3 -m pytest -p no:cacheprovider tests/unit/llm_extraction_service
```

**Integration test.** Needs the service running and idle, but not the server. It feeds a transcript
one segment at a time, checks the output files, and reports a score against the ground truth. The
score never fails the test.

```bash
docker compose build server_test     # once: the tests image
docker compose run --rm llm_extraction_test
```

| Option | Effect |
|---|---|
| `--interval <s>` | seconds between segments (default 5); `0` writes them all at once |
| `--categories <list>` | only extract and score these, comma-separated |
| `--segments-file <path>` | another transcript, in the ASR's format |
| `--score /sessions/<id>` | only score an earlier session, writing `extractions/metrics.json` in it |
| `--restart-after <s>` | kill the service that far in, and check it resumes |
| `--help` | every option |

It needs `tests/integration/extraction/inputs/segments.json` and the files in `ground_truth/`,
which are not in git. Results go to `logs/tests/`.

### The extraction score

The model's extractions aren't expected to reproduce the ground truth exactly, so the score is
a report and never fails the test. It compares all the extracted items with the ground truth,
`ground_truth/<category>.json`, which holds records in the same shape as the service's output.
Demographics are the exception: they are scored on the patient as a whole, from
`ground_truth/aggregate_demographics.json` (`{"age": 22, "sex": "female", "weight": 70,
"weight_unit": "kg"}`, only the demographics known; age in years) against the service's
`aggregate_demographics.json`. A demographic both give counts as found, and agrees when the
value (and a number's unit) is the same. The mechanism of injury is scored as a whole too, from
`ground_truth/aggregate_mechanism_of_injury.json` (`{"entity": "blunt", "cause": "fall",
"details": "from a ladder of about 3 m"}`, `{}` when none is stated) against the service's
`aggregate_mechanism_of_injury.json`: one mechanism, found when both give one, agreeing on the
entity, on the cause (its value), and on the details when their words overlap as below. The
medical history is scored as a whole too, from `ground_truth/aggregate_medical_history.json`
(`[{"entity": "baseline_condition", "member": "patient", "value": "type 2 diabetes"}, {"entity":
"baseline_condition", "member": "father", "value": "diabetes"}]`, each value only the name) against the service's
`aggregate_medical_history.json`: items paired one to one across the case when their words
overlap as below, agreeing on the kind when the entity and member are the same. In the other categories,
ground-truth and extracted items are paired one to one, and only within a segment;
quotes play no part. Two items of a segment can pair when they have the same entity, or, in the
free-text categories, when their values share at least half their words or the shorter lies
mostly inside the longer (in patient condition, whose entity doesn't tell items apart, the
values must always agree that way). Among the candidates, a pair with the same entity comes first, then one with the same
value. An item reported in another segment than the ground truth's counts as a miss and an extra.
Recall is the share of ground-truth items paired, precision the share of extracted items
paired. For each category it also prints how often a pair agrees on the entity and on the
value (vital signs, demographics, the mechanism's cause) or dose (medications).

Medications are compared by administration, from `medication_administrations.json`, each counting in
the segment of its first action. The report is also written to `extractions/metrics.json` in the
session, with the service's parse failures and validation errors.

## 4. API

None. The service doesn't talk to clients: it reads and writes files in the session directory.

## 5. Model

| Model | Does |
|---|---|
| [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | extraction |
| [`cambridgeltl/SapBERT-from-PubMedBERT-fulltext`](https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext) | matching medication names to ATC codes; only loaded with `LLM_EXTRACTION_LINK` |

Both run on the GPU through `transformers`. Qwen runs in `bfloat16` with greedy decoding, once per
category for each segment, so seven calls a segment. Each call gets the category's prompt, what was
extracted for it so far, and the new segment, and returns only what the new segment states.

A medication name is first matched exactly against the ATC index, then by SapBERT similarity. A
match scoring under 0.70 is marked `"codeable": false`.

## 6. Inputs and outputs

**Inputs**, in `sessions/<id>/`:

| File | Format |
|---|---|
| `transcript/segments.json` | the [ASR service's segments](../asr_service/README.md#6-inputs-and-outputs) |
| `transcript/segments.json.done` | says the transcript is complete |
| `session.json` | an optional `"extraction_categories"` list limits the session to those categories |

**Outputs**, in `sessions/<id>/extractions/`, rewritten after each segment:

| File | Holds |
|---|---|
| `<category>.json` | a log of what each segment stated; one file per category |
| `medication_administrations.json` | each medication administration's current state and events |
| `aggregate_demographics.json` | each demographic's most-stated value, with how far the statements agree |
| `aggregate_mechanism_of_injury.json` | the mechanism as a whole; `{}` until one is stated |
| `aggregate_medical_history.json` | each history item once |
| `progress.json` | the last segment taken in: `{"segment", "start", "end"}` |
| `extractions.done` | `{"status": ...}`, written after the last segment: `ok`, `failed` or `abandoned` |

### Category files

A list of records, one per segment that stated something new. This is `vital_signs.json`:

```json
[
  {
    "segment": 1,
    "extractions": [
      {
        "entity": "blood_pressure", "systolic": 118, "diastolic": 76, "unit": "mmHg",
        "quotes": [{"text": "118 over 76", "time": 12.4}]
      }
    ]
  }
]
```

Every item has `quotes`, timed in seconds from the start of the session. Fields that weren't stated
are left out.

| Category | `entity` | Other fields |
|---|---|---|
| `vital_signs` | `blood_pressure`, `map`, `heart_rate`, `saturation`, `respiratory_rate`, `end_tidal_co2`, `peak_pressure`, `temperature`, `gcs`, `glucose` | `value` and `unit`; blood pressure has `systolic` and `diastolic` for `value`; GCS has no `unit`, but `eye`, `verbal` and `motor`. `timing` is `"earlier"` for a past reading |
| `demographics` | `age`, `sex`, `weight`, `height` | `value`, and `unit` except for sex |
| `mechanism_of_injury` | `blunt`, `penetrating`, `thermal`, `blast` | `cause` (`fall`, `vehicle_collision`, `pedestrian_struck`, `assault`, `gunshot`, `stabbing`, `cut`, `burn`, `explosion`, `crush`, `other`), `details` |
| `medical_history` | `baseline_condition`, `prior_symptom`, `surgery`, `medication`, `allergy`, `substance_use` | `member` (`patient` or a relative), `value` |
| `patient_condition` | `symptom` | `body_site`, `value` |
| `interventions` | `advanced_airway`, `mechanical_ventilation`, `oxygen_therapy`, `chest_decompression`, `ultrasound`, `cardiac_monitoring`, `electrical_therapy`, `vascular_access`, `spinal_motion_restriction`, `blood_product`, `cardiac_arrest_care` | `value`, `findings` |
| `medications` | one of the names in `Medication.ENTITIES` in `schema.py` | see below |

### Medications

`medications.json` logs actions. `given` (a bolus) and `started` (an infusion) begin an
administration and give it an `id`. `update`, `rate_changed` and `stopped` refer to one by that id,
in `ref`. `medication_administrations.json` merges them:

```json
[
  {
    "id": "ketamine-1", "type": "infusion", "entity": "ketamine",
    "dose": 20, "dose_unit": "mg", "rate": 5, "rate_unit": "mg/h", "route": "intravenous",
    "status": "stopped",
    "codes": {"atc": {"code": "N01AX03", "name": "ketamine", "match": "exact", "score": 1.0, "codeable": true, "system": "atc"}},
    "events": [
      {"segment": 1, "action": "started", "time": 12.4, "dose": 20, "dose_unit": "mg",
       "rate": 5, "rate_unit": "mg/h", "route": "intravenous",
       "quotes": [{"text": "started ketamine", "time": 12.4}]},
      {"segment": 3, "action": "stopped", "time": 95.2,
       "quotes": [{"text": "stop the ketamine", "time": 95.2}]}
    ]
  }
]
```

`status` is `given` for a bolus, and `running` or `stopped` for an infusion. Here, unlike in the
category files, details never stated are `null`. `codes` is `{}` with linking off.

### Aggregates

`aggregate_demographics.json`:

```json
[
  {
    "entity": "age", "value": 45, "unit": "years",
    "support": 2, "total": 3, "agreement": 0.67, "segments": [1, 4],
    "quotes": [{"text": "45 year old", "time": 12.4}, {"text": "he's 45", "time": 101.3}],
    "alternatives": [{"value": 54, "unit": "years", "support": 1, "segments": [2]}]
  }
]
```

`support` is how many segments gave the value, out of `total`. A tie goes to the latest.
`aggregate_mechanism_of_injury.json` is one object with `entity`, `cause`, `details` (the latest
stated) and the same agreement fields, for the cause. `aggregate_medical_history.json` is a list of
`{"entity", "member", "value", "support", "segments", "quotes"}`.

The service also writes a heartbeat, `STATUS_DIR/llm_extraction_service.json`, every 5 seconds.
