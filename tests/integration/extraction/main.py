"""Integration test for the LLM extraction service (llm_extraction_service), on its own.

Creates a session for the extraction service, then writes
extraction/inputs/segments.json into <session>/transcript/segments.json one segment
at a time, --interval seconds apart, the way the ASR service writes closed
segments (the whole list so far, replaced atomically). After the last segment
it marks the file complete (segments.json.done, as the ASR does), waits for the
service to finish (it extracts what is left, then marks extractions/extractions.done, which
must say {"status": "ok"}), and checks:

    extractions/<category>.json       one per category: its records, [{"segment",
                                      "extractions": [{...}, ...]}, ...], one per input
                                      segment that added something, in segment order,
                                      none empty; not all empty; every quote time
                                      inside its record's segment
    extractions/medications.json      its records hold actions: a new administration
                                      ("given", "started") has its own id, and an update
                                      ("update", "rate_changed", "stopped") names an
                                      administration of an earlier segment by its ref
    extractions/medication_administrations.json
                                      each administration once, merged from those actions
    extractions/aggregate_demographics.json
                                      a list, each demographic's value by majority
    extractions/aggregate_mechanism_of_injury.json
                                      an object, the mechanism of injury as a whole
    extractions/aggregate_medical_history.json
                                      a list, the medical history with each item once
    extractions/progress.json         the last input segment's id, start and end

Then it logs a score that never fails the test. It compares all the extracted items
with extraction/ground_truth/<category>.json, which holds records like the service's
(segment numbers follow inputs/segments.json), and medications by administration, from
ground_truth/medication_administrations.json, in the form the service writes them, each event
(action) with its own quotes (the ground truth has no medications.json: its administrations
are edited directly). Demographics are scored on the patient as a
whole, not per segment: ground_truth/aggregate_demographics.json, {"age": 22, "sex": "female",
"weight": 70, "weight_unit": "kg"} (the demographics known; age in years), against the
service's aggregate_demographics.json (each demographic's value by majority; without it, the
latest statement of each). A demographic both give is found and supported, and agrees on the
value when they give the same (a number's unit too). The mechanism of injury is scored as a
whole too: ground_truth/aggregate_mechanism_of_injury.json, {"entity": "blunt", "cause":
"fall", "details": "from a ladder of about 3 m"} ({} when none is stated), against the
service's aggregate_mechanism_of_injury.json (without it, the latest item): one mechanism, found
when both give one, agreeing on the kind when the entity is the same and on the value when the
cause is, and on the details ("details_agreement") when they say the same (as contents do,
below). The medical history is scored as a whole too: ground_truth/aggregate_medical_history.json,
[{"entity": "baseline_condition", "member": "patient", "value": "type 2 diabetes"}, {"entity": "baseline_condition",
"member": "father", "value": "heart attack"}, ...] (a missing member is the patient's; [] when none
is stated), against the service's aggregate_medical_history.json (without it, every item of its
records): items paired one to one when their contents say the same (as below, but across the
whole case), agreeing on the kind when the entity and the member are the same. Every other category is scored on its own, by its own rule (SCORERS). In every category, items are paired one to one, and only with an item of
the same segment (an administration's segment is its first action's): an item reported in
another segment than the ground truth's (a demographic read from another line, an intervention
labelled at its announcement rather than its completion) is a miss and an extra item. Within a
segment, two items may pair:

    medications, vital_signs
        when they are of the same kind (entity: the drug, the vital sign)
    interventions
        when they are of the same kind, or when their contents (the value) say the same
        whatever their kinds
    patient_condition (whose kind doesn't tell its items apart)
        only when their contents (the value and the body site) say the same

Contents say the same when their words overlap, Jaccard >= 0.5, or the shorter lies 80% inside
the longer. Candidates are taken best first: the same kind, then the largest overlap of
contents, then the closest quote times (the least time between a quote of each), then the
items' order. The value plays no part in the pairing: a pair is judged on it once made, so value
agreement isn't inflated by pairing a right value over a wrong one. Per category, the score
counts the ground-truth items paired (recall), the extracted items paired (precision), and how
often a pair agrees on the kind (the entity) and on the value (vital signs, demographics: their
numbers, or for sex its words; medications: each administration's dose). Empty items are
ignored. Unparseable replies
and the service's validation errors (invalid items and quotes not found in the
transcript, both dropped) are reported from its log. The score and those counts are written
to extractions/metrics.json, next to the extractions: per category and over all of them
("all"), the counts above with precision, recall, F1, and kind and value agreement, and
the service's counts under "service". --score writes it too.

With --categories, the session's session.json names only those categories
("extraction_categories"), so the service prompts for them alone: the other category files must
stay empty (in place of the check that something was extracted), and only those categories are
scored.

Every category is validated by the service (llm_extraction_service/schema.py), so every
quote is a {"text", "time"} object.

    docker compose run --rm llm_extraction_test
    docker compose run --rm llm_extraction_test --interval 0       # write all segments at once
    docker compose run --rm llm_extraction_test --categories medications   # only the medications
    docker compose run --rm llm_extraction_test --score /sessions/<id>   # only score an earlier session
    python tests/integration/extraction/main.py --dry-run

Exits non-zero if any check fails. See harness.py for how it runs.
"""

import argparse
import functools
import json
import math
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # tests/integration, for harness.py
import harness  # noqa: E402
from testlog import fail, log  # noqa: E402

SEGMENTS = HERE / "inputs" / "segments.json"
GROUND_TRUTH = HERE / "ground_truth"

# The categories the service writes a <category>.json for (llm_extraction_service/model.py);
# Each a list of items, in the service's output and in the ground truth.
CATEGORIES: tuple[str, ...] = ("medications", "interventions", "vital_signs", "mechanism_of_injury", "demographics", "medical_history",
              "patient_condition")

# Each category's scorer (SCORERS, below the helpers) says which items of a segment may pair and
# which pairs are best, and whether a pair agrees on the value. Two contents (free text) say the
# same when their words overlap at least CONTENT_MATCH (Jaccard), or when
# the shorter has at least CONTENT_CONTAINED of its words in the longer ("neck pain" and "neck
# pain, rated 9 out of 10").
CONTENT_MATCH = 0.5
CONTENT_CONTAINED = 0.8
# Contents are compared on their words without these, which say nothing of what the item is
# ("takes amiloride" and "taking amiloride", "history of hypertension" and "hypertension"), and
# with a plural or verb ending taken off (CONTENT_SUFFIXES: "compromised airway" and "airway
# compromise").
CONTENT_STOP_WORDS = frozenset(
    "a an the of and or with in on at to for from per by as is was are be been has have had "
    "takes take taking taken took uses use using used history hx patient pt".split())
CONTENT_SUFFIXES = ("ness", "ing", "ed", "es", "s")


def load_segments(path: Path) -> list[dict]:
    segments = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(segments, list) or not segments:
        fail(f"{path} has no segments")
    return sorted(segments, key=lambda s: s["segment_id"])


def segments_feed(segments: list[dict], interval: float) -> harness.Feed:
    """Writes the segments into <session>/transcript/segments.json one at a time, like the ASR."""
    def feed(session_dir: Path) -> tuple[bool, str]:
        path = session_dir / "transcript" / "segments.json"
        harness.write_json_atomic(path, [])  # the ASR writes an empty list when the session starts
        for n in range(1, len(segments) + 1):
            time.sleep(interval)
            harness.write_json_atomic(path, segments[:n])
            seg = segments[n - 1]
            log.info(f"wrote segment {seg['segment_id']} ({seg['start']:.1f}-{seg['end']:.1f}s, "
                     f"{len(seg.get('text') or [])} words)")
        harness.write_done(path)  # as the ASR does once it has written its last segment
        return True, f"wrote {len(segments)} segments to transcript/segments.json"
    return feed


def read_json(path: Path) -> Any:
    """The JSON in path; None if it is missing or not JSON."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


ADMINISTRATIONS = "medication_administrations"
AGGREGATE_DEMOGRAPHICS = "aggregate_demographics"
AGGREGATE_MECHANISM = "aggregate_mechanism_of_injury"
AGGREGATE_HISTORY = "aggregate_medical_history"
DEMOGRAPHICS = ("age", "sex", "weight", "height")
# Other spellings of a demographic's unit, taken as it ("lbs" is "lb"), as llm_extraction_service/schema.py's.
DEMOGRAPHIC_UNITS = {"lbs": "lb", "pound": "lb", "pounds": "lb", "kgs": "kg", "kilo": "kg", "kilos": "kg",
                      "kilogram": "kg", "kilograms": "kg", "year": "years", "yrs": "years", "yr": "years",
                      "y": "years", "month": "months", "mo": "months", "day": "days",
                      "centimeters": "cm", "centimetres": "cm", "inch": "in", "inches": "in",
                      "foot": "ft", "feet": "ft"}


def load_extractions(directory: Path) -> dict:
    """{category: records} from extractions/<category>.json, and the medication administrations
    and the aggregates (medication_administrations.json, aggregate_demographics.json,
    aggregate_mechanism_of_injury.json, aggregate_medical_history.json), each when there is one;
    a missing or unreadable file counts as empty."""
    out = {c: read_json(directory / f"{c}.json") or [] for c in CATEGORIES}
    for name in (ADMINISTRATIONS, AGGREGATE_DEMOGRAPHICS, AGGREGATE_MECHANISM, AGGREGATE_HISTORY):
        if (directory / f"{name}.json").is_file():
            out[name] = read_json(directory / f"{name}.json") or []
    return out


def demographic_values(extractions: dict) -> dict[str, tuple[Any, str | None]]:
    """{demographic: (value, unit)}: from aggregate_demographics, either the ground truth's
    {"age": 22, "sex": "female", "weight": 70, "weight_unit": "kg"} or the service's list of
    {"entity", "value", "unit", ...}; without it, the latest statement of each in the
    demographics records. Sex is lowercase text, the rest numbers; age's unit is "years" when
    not given, and units are lowercase, other spellings taken as one (DEMOGRAPHIC_UNITS)."""
    def entry(entity: str, value: Any, unit: Any) -> tuple[Any, str | None]:
        if entity == "sex":
            return str(value).strip().lower(), None
        try:
            number: Any = float(value)
        except (TypeError, ValueError):
            number = str(value).strip().lower()
        unit = str(unit).strip().lower() if unit else ("years" if entity == "age" else None)
        return number, DEMOGRAPHIC_UNITS.get(unit, unit) if unit else unit
    aggregate = extractions.get(AGGREGATE_DEMOGRAPHICS)
    out: dict[str, tuple[Any, str | None]] = {}
    if isinstance(aggregate, dict):
        for d in DEMOGRAPHICS:
            if aggregate.get(d) not in (None, ""):
                out[d] = entry(d, aggregate[d], aggregate.get(f"{d}_unit"))
        return out
    items = aggregate if isinstance(aggregate, list) else extracted(extractions, "demographics")
    for it in items:
        if isinstance(it, dict) and it.get("entity") in DEMOGRAPHICS and it.get("value") not in (None, ""):
            out[it["entity"]] = entry(it["entity"], it["value"], it.get("unit"))
    return out


def mechanism(extractions: dict) -> dict:
    """The mechanism of injury as a whole: aggregate_mechanism_of_injury (an object, {} when none
    is stated), or without it the latest item of the mechanism_of_injury records; {} for none."""
    aggregate = extractions.get(AGGREGATE_MECHANISM)
    if isinstance(aggregate, dict):
        return aggregate if aggregate.get("cause") else {}
    items = extracted(extractions, "mechanism_of_injury")
    return items[-1] if items and items[-1].get("cause") else {}


def score_mechanism(truth: dict, extractions: dict) -> dict:
    """The mechanism of injury's counts, on the case as a whole (mechanism()): it is found and
    supported when both give one, agrees on the kind when the entity is the same and on the value
    when the cause is; same_details counts the details saying the same (content_overlap), or
    both left out."""
    t, g = mechanism(truth), mechanism(extractions)
    found = int(bool(t) and bool(g))
    norm = lambda v: str(v or "").strip().lower()  # noqa: E731
    details = found and ((not t.get("details") and not g.get("details"))
                         or content_overlap(t, g, ("details",)) is not None)
    return {"truth": int(bool(t)), "found": found, "extracted": int(bool(g)), "supported": found,
            "same_kind": int(found and norm(t.get("entity")) == norm(g.get("entity"))),
            "same_value": int(found and norm(t.get("cause")) == norm(g.get("cause"))),
            "same_details": int(bool(details))}


def history(extractions: dict) -> list[dict]:
    """The medical history as a whole: aggregate_medical_history (a list, each item once), or
    without it every item of the medical_history records."""
    aggregate = extractions.get(AGGREGATE_HISTORY)
    items = aggregate if isinstance(aggregate, list) else extracted(extractions, "medical_history")
    return [it for it in items if isinstance(it, dict) and it.get("value")]


def score_medical_history(truth: dict, extractions: dict) -> dict:
    """The medical history's counts, on the case as a whole (history()): items paired one to one
    when their contents (the value) say the same, those of the same kind (entity and member,
    patient when left out) first, then the largest overlap; a pair agrees on the kind when the
    entity and the member are the same."""
    t, g = history(truth), history(extractions)

    def same(a: dict, b: dict) -> bool:
        return same_kind(a, b) and (a.get("member") or "patient") == (b.get("member") or "patient")

    def pair(a: dict, b: dict) -> Rank | None:
        overlap = content_overlap(a, b, ("value",))
        return None if overlap is None else (not same(a, b), -overlap)

    pairs = match([(None, it) for it in t], [(None, it) for it in g], pair)
    return {"truth": len(t), "found": len(pairs), "extracted": len(g), "supported": len(pairs),
            "same_kind": sum(same(a, b) for a, b in pairs), "same_value": None}


def score_demographics(truth: dict, extractions: dict) -> dict:
    """The demographics' counts, on the patient as a whole (demographic_values): a demographic is
    found and supported when both give it, and agrees on the value when they give the same, a
    number with the same unit (a unit given on one side only is not held against it)."""
    t, g = demographic_values(truth), demographic_values(extractions)
    both = [d for d in t if d in g]
    def same(a: tuple[Any, str | None], b: tuple[Any, str | None]) -> bool:
        return a[0] == b[0] and (a[1] is None or b[1] is None or a[1] == b[1])
    return {"truth": len(t), "found": len(both), "extracted": len(g), "supported": len(both),
            "same_kind": len(both), "same_value": sum(same(t[d], g[d]) for d in both)}


def bad_categories(extractions: Any) -> list[str]:
    """Categories missing or not a list of records, {"segment": int, "extractions": [{...}, ...]}."""
    if not isinstance(extractions, dict):
        return list(CATEGORIES)
    def is_record(r: Any) -> bool:
        return (isinstance(r, dict) and isinstance(r.get("segment"), int)
                and isinstance(r.get("extractions"), list) and all(isinstance(it, dict) for it in r["extractions"]))
    return [c for c in CATEGORIES
            if not (isinstance(extractions.get(c), list) and all(is_record(r) for r in extractions[c]))]


def administration(a: dict) -> dict:
    """An administration as an item: with "quotes", all its events' quotes in order (or, written
    before events had their own, the administration's)."""
    events = [q for e in a.get("events") or [] if isinstance(e, dict) for q in e.get("quotes") or []]
    return {**a, "quotes": events or a.get("quotes") or []}


def extracted(extractions: dict, category: str) -> list[dict]:
    """All the items of a category's records, in order. For medications, the administrations
    when there are any (each with all its actions' quotes), since the records hold actions."""
    if category == "medications" and ADMINISTRATIONS in extractions:
        return [administration(a) for a in extractions[ADMINISTRATIONS] if isinstance(a, dict)]
    return [it for r in extractions.get(category) or [] for it in r.get("extractions") or [] if isinstance(it, dict)]


def quotes(item: dict) -> list[str | None]:
    """An item's quotes as text, whether each is text or a {"text", "time"} object."""
    return [q.get("text") if isinstance(q, dict) else q for q in item.get("quotes") or []]


def item_times(item: dict) -> list:
    """An item's times: its "times", or its quotes' times."""
    if "times" in item:
        return list(item["times"] or [])
    return [q.get("time") for q in item.get("quotes") or [] if isinstance(q, dict)]


def words(text: Any) -> frozenset[str]:
    """The lowercase alphanumeric words of text, as a set."""
    return frozenset(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def segmented(extractions: dict, category: str) -> list[tuple[int | None, dict]]:
    """extracted(extractions, category), each item with its segment: its record's, or for a
    medication administration the segment of its first action (None when it has none)."""
    if category == "medications" and ADMINISTRATIONS in extractions:
        return [(min((e["segment"] for e in a.get("events") or []
                      if isinstance(e, dict) and isinstance(e.get("segment"), int)), default=None), administration(a))
                for a in extractions[ADMINISTRATIONS] if isinstance(a, dict)]
    return [(r.get("segment"), it) for r in extractions.get(category) or []
            for it in r.get("extractions") or [] if isinstance(it, dict)]


def content_overlap(a: dict, b: dict, fields: tuple[str, ...]) -> float | None:
    """How well item a's and item b's contents (their fields, in free text) say the same: the
    Jaccard overlap of their words when they do (see CONTENT_MATCH), else None."""
    wa, wb = (content_words(" ".join(str(it.get(f) or "") for f in fields)) for it in (a, b))
    if not (wa and wb):
        return None
    shared = len(wa & wb)
    jaccard = shared / len(wa | wb)
    return jaccard if jaccard >= CONTENT_MATCH or shared / min(len(wa), len(wb)) >= CONTENT_CONTAINED else None


def content_words(text: str) -> frozenset[str]:
    """The words of text that say what an item is (without CONTENT_STOP_WORDS), each without the
    first of CONTENT_SUFFIXES it ends in (keeping at least 4 letters) and a final "e"."""
    def stem(w: str) -> str:
        for suffix in CONTENT_SUFFIXES:
            if w.endswith(suffix) and len(w) - len(suffix) >= 4:
                w = w[:-len(suffix)]
                break
        return w[:-1] if w.endswith("e") and len(w) > 4 else w
    return frozenset(stem(w) for w in words(text) if w not in CONTENT_STOP_WORDS)


def kind(item: dict) -> frozenset[str]:
    """The words naming an item's kind: its entity, in every category."""
    return words(item.get("entity"))


def same_kind(a: dict, b: dict) -> bool:
    return bool(kind(a)) and kind(a) == kind(b)


def time_gap(a: dict, b: dict) -> float:
    """The least time between a quote of a and a quote of b; infinite when either has none (the
    service drops quotes it can't find in the transcript)."""
    ta, tb = ([t for t in item_times(it) if isinstance(t, (int, float))] for it in (a, b))
    return min((abs(x - y) for x in ta for y in tb), default=math.inf)


def scorable(item: dict) -> bool:
    """False for empty items, e.g. a mechanism_of_injury of {"entity": "", "cause": "", "quotes": []}."""
    return bool(kind(item) or any(words(q) for q in quotes(item)))


# A candidate pair's rank, the smaller the better; ties go to the items' order.
Rank = tuple[float | bool, ...]


@dataclass(frozen=True)
class Scorer:
    """How a category is scored. pair(truth item, extracted item), for two items of the same
    segment, ranks them as a candidate pair, or is None when they can't pair; value(a, b), for a
    category with a value, says whether a pair agrees on it. A pair is judged on its value only
    once it is made: the value plays no part in the pairing, so a wrong value is never paired
    away in favour of a right one."""
    pair: Callable[[dict, dict], Rank | None]
    value: Callable[[dict, dict], bool] | None = None


def by_kind(t: dict, e: dict) -> Rank | None:
    """Pairs items of the same kind, the closest in time first: for categories whose kind names
    the item (a vital sign, a demographic, a drug)."""
    return (time_gap(t, e),) if same_kind(t, e) else None


def by_kind_or_content(fields: tuple[str, ...]) -> Callable[[dict, dict], Rank | None]:
    """Pairs items of the same kind, or whose contents (fields) say the same whatever their
    kinds (an intervention filed under the wrong kind, a mechanism of the wrong trauma type):
    the same kind first, then the largest overlap of contents, then the closest in time."""
    def pair(t: dict, e: dict) -> Rank | None:
        same, overlap = same_kind(t, e), content_overlap(t, e, fields)
        if not same and overlap is None:
            return None
        return (not same, -(overlap or 0.0), time_gap(t, e))
    return pair


def by_content(fields: tuple[str, ...]) -> Callable[[dict, dict], Rank | None]:
    """Pairs items whose contents (fields) say the same, even of the same kind: for categories
    whose kind doesn't tell their items apart (every patient_condition is a "symptom", and a
    segment often lists several): the same kind first, then the largest overlap of contents,
    then the closest in time."""
    def pair(t: dict, e: dict) -> Rank | None:
        overlap = content_overlap(t, e, fields)
        if overlap is None:
            return None
        return (not same_kind(t, e), -overlap, time_gap(t, e))
    return pair


def agree_on(fields: tuple[str, ...]) -> Callable[[dict, dict], bool]:
    """Whether a pair agrees on fields: on their numbers when they have any ("140/89 mmHg" and
    systolic 140, diastolic 89 agree), else on their words (a sex)."""
    def value(item: dict) -> frozenset[str]:
        text = " ".join(str(item.get(f) or "") for f in fields)
        nums = frozenset(str(float(n)) for n in re.findall(r"\d+(?:\.\d+)?", text))
        return nums or words(text)
    return lambda a, b: value(a) == value(b)


SCORERS: dict[str, Scorer] = {
    # Medications are scored by administration (segmented()), on the drug and its dose.
    "medications": Scorer(by_kind, agree_on(("dose", "dose_unit"))),
    "interventions": Scorer(by_kind_or_content(("value",))),
    "vital_signs": Scorer(by_kind, agree_on(("value", "systolic", "diastolic"))),
    # The mechanism of injury is scored on the case as a whole, not per segment: see score_mechanism.
    # Demographics are scored on the patient as a whole, not per segment: see score_demographics.
    # The medical history is scored on the case as a whole, not per segment: see score_medical_history.
    "patient_condition": Scorer(by_content(("value", "body_site"))),
}


def match(truth: list[tuple[int | None, dict]], extracted: list[tuple[int | None, dict]],
          pair: Callable[[dict, dict], Rank | None]) -> list[tuple[dict, dict]]:
    """Pairs ground-truth items with extracted items, one to one: each item is in at most one
    pair, and only with an item of the same segment (both lists hold (segment, item), see
    segmented()). pair (a Scorer's) says which items of a segment may pair; the candidate pairs
    are taken best first by its rank, then by the items' order."""
    candidates = []
    for i, (st, t) in enumerate(truth):
        for j, (se, e) in enumerate(extracted):
            if st == se and (rank := pair(t, e)) is not None:
                candidates.append((rank, i, j))
    candidates.sort()
    paired: dict[int, int] = {}
    used: set[int] = set()
    for _, i, j in candidates:
        if i not in paired and j not in used:
            paired[i] = j
            used.add(j)
    return [(truth[i][1], extracted[j][1]) for i, j in sorted(paired.items())]


def score_category(truth: dict, extractions: dict, category: str) -> dict:
    """The counts of one category, scored with its Scorer: a ground-truth item is found, and an
    extracted item supported, when it is in a pair, so found and supported are the same count;
    same_kind and same_value count the pairs that agree on the kind and on the value (None for
    a category without a value)."""
    if category == "demographics":
        return score_demographics(truth, extractions)
    if category == "mechanism_of_injury":
        return score_mechanism(truth, extractions)
    if category == "medical_history":
        return score_medical_history(truth, extractions)
    scorer = SCORERS[category]
    t = [(seg, it) for seg, it in segmented(truth, category) if scorable(it)]
    g = [(seg, it) for seg, it in segmented(extractions, category) if scorable(it)]
    pairs = match(t, g, scorer.pair)
    return {
        "truth": len(t),
        "found": len(pairs),
        "extracted": len(g),
        "supported": len(pairs),
        "same_kind": sum(same_kind(a, b) for a, b in pairs),
        "same_value": None if scorer.value is None else sum(scorer.value(a, b) for a, b in pairs),
    }


def score(extractions: dict, truth_dir: Path, categories: tuple[str, ...] = CATEGORIES) -> dict | None:
    """Logs how the extracted items of categories compare with the ground truth in truth_dir
    (<category>.json each, records like the service's, and medication_administrations.json for
    medications), each category scored on its own
    (score_category), and returns it as the metrics (see metrics()); None if there is no
    ground truth."""
    if not any((truth_dir / f"{c}.json").is_file() for c in (*CATEGORIES, ADMINISTRATIONS, AGGREGATE_DEMOGRAPHICS, AGGREGATE_MECHANISM, AGGREGATE_HISTORY)):
        log.info(f"score: no ground truth in {truth_dir}")
        return None
    truth = load_extractions(truth_dir)
    counts = {c: score_category(truth, extractions, c) for c in categories}
    result = metrics(counts, truth_dir)

    fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    log.info(f"score of the extractions against {truth_dir}:")
    log.info(f"  {'category':<20} {'truth':>5} {'found':>5} {'extr':>5} {'suppd':>5} {'prec':>5} {'recall':>6} {'f1':>5} {'kind':>5} {'value':>6}")
    for c, m in [*result["categories"].items(), ("all", result["all"])]:
        log.info(f"  {c:<20} {m['truth']:>5} {m['found']:>5} {m['extracted']:>5} {m['supported']:>5}"
                 f" {fmt(m['precision']):>5} {fmt(m['recall']):>6} {fmt(m['f1']):>5}"
                 f" {fmt(m['kind_agreement']):>5} {fmt(m['value_agreement']):>6}")
    log.info("  (items are paired one to one within a segment, each category by its own rule, and demographics"
             ", the mechanism of injury and the medical history on the patient as a whole (their aggregates); found: truth items"
             " paired; extr: extracted items; suppd: extracted items paired (= found); prec: suppd / extr, recall:"
             " found / truth; kind, value: share of pairs that agree on the kind (entity)"
             " and on the value)")
    return result


COUNTS = ("truth", "found", "extracted", "supported", "same_kind", "same_value")


def metrics(counts: dict, truth_dir: Path) -> dict:
    """The score as written to metrics.json: {"ground_truth", "categories": {category: counts and
    ratios}, "all": the same over every category}. A ratio with nothing to divide by is None; the
    value agreement of "all" is over the categories that have a value (a Scorer's value)."""
    valued = [n for n in counts.values() if n["same_value"] is not None]
    total = {k: sum(n[k] for n in counts.values()) for k in COUNTS if k != "same_value"}
    total["same_value"] = sum(n["same_value"] for n in valued)
    return {
        "ground_truth": str(truth_dir),
        "categories": {c: with_ratios(n) for c, n in counts.items()},
        "all": with_ratios(total, found_with_value=sum(n["found"] for n in valued)),
    }


def with_ratios(n: dict, found_with_value: int | None = None) -> dict:
    """Counts with their precision, recall, F1, and kind and value agreement."""
    def div(a: float | None, b: float | None) -> float | None:
        return round(a / b, 4) if a is not None and b else None
    precision, recall = div(n["supported"], n["extracted"]), div(n["found"], n["truth"])
    # None only when there is nothing on either side; nothing extracted against some truth is 0.
    p, r = precision or 0.0, recall or 0.0
    f1 = None if precision is None and recall is None else round(2 * p * r / (p + r), 4) if p + r else 0.0
    return {
        **n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "kind_agreement": div(n["same_kind"], n["found"]),
        "value_agreement": div(n["same_value"], n["found"] if found_with_value is None else found_with_value),
        # The mechanism of injury's details (score_mechanism), when counted.
        **({"details_agreement": div(n["same_details"], n["found"])} if "same_details" in n else {}),
    }


def service_counts(log_file: Path, session_id: str) -> dict | None:
    """The service's own count, from its log, of the segments it extracted, the model replies it
    couldn't parse and its validation errors (invalid items, quotes not found); None if not logged."""
    for line in harness.session_log(log_file, session_id):
        m = re.search(r"extracted (\d+) segments \((\d+) unparseable replies, (\d+) validation errors\)", line)
        if m:
            return {"segments": int(m.group(1)), "unparseable_replies": int(m.group(2)),
                    "validation_errors": int(m.group(3))}
    return None


def write_metrics(directory: Path, result: dict | None, service: dict | None) -> None:
    """Writes the score and the service's counts to directory/metrics.json, next to the extractions."""
    path = directory / "metrics.json"
    harness.write_json_atomic(path, {**(result or {}), "service": service})
    log.info(f"metrics written to {path}")


def verify(session_dir: Path, session_id: str, checks: harness.Checks,
           segments: list[dict], log_file: Path, truth_dir: Path, categories: tuple[str, ...] = CATEGORIES) -> None:
    directory = session_dir / "extractions"

    # --- <category>.json: each category's records ---
    extractions = {c: read_json(directory / f"{c}.json") for c in CATEGORIES}
    administrations = read_json(directory / f"{ADMINISTRATIONS}.json")
    bad = bad_categories(extractions)
    if not checks.check(not bad, "a <category>.json of records for every category"
                        + (f" (missing or malformed: {bad})" if bad else "")):
        return
    if set(categories) == set(CATEGORIES):
        total = sum(len(extracted(extractions, c)) for c in CATEGORIES)
        checks.check(total > 0, f"something was extracted ({total} items in all)")
    else:
        # A few categories may well have nothing in a case; the others must not have been prompted.
        others = [c for c in CATEGORIES if c not in categories and extractions[c]]
        checks.check(not others, f"only {', '.join(categories)} extracted"
                     + (f" (also: {others})" if others else ""))

    by_id = {s["segment_id"]: s for s in segments}
    order = [s["segment_id"] for s in segments]
    problems = []
    for c in CATEGORIES:
        segment_ids = [r["segment"] for r in extractions[c]]
        if any(i not in by_id for i in segment_ids):
            problems.append(f"{c}: records for segments that weren't fed: {[i for i in segment_ids if i not in by_id]}")
        elif [i for i in order if i in segment_ids] != segment_ids:
            problems.append(f"{c}: records out of segment order or repeated: {segment_ids}")
        if any(not r["extractions"] for r in extractions[c]):
            problems.append(f"{c}: an empty record")
    checks.check(not problems, "every record is for an input segment, in order, and not empty"
                 + (f" ({'; '.join(problems)})" if problems else ""))

    # Quote times come from matching quotes to their segment's words, so they must fall inside it.
    outside, n = [], 0
    for c in CATEGORIES:
        for r in extractions[c]:
            seg = by_id.get(r["segment"])
            for it in r["extractions"]:
                for t in item_times(it):
                    n += 1
                    if seg is None or not (isinstance(t, (int, float)) and seg["start"] <= t <= seg["end"]):
                        outside.append((c, r["segment"], t))
    checks.check(not outside, f"every quote time ({n}) lies inside its record's segment"
                 + (f" (not: {outside[:5]})" if outside else ""))

    # --- medications: actions on administrations, and their merged state ---
    ids: set[Any] = set()
    bad_refs: list[tuple[Any, Any, Any]] = []
    repeated: list[Any] = []
    for r in extractions["medications"]:
        new_ids: set[Any] = set()
        for it in r["extractions"]:
            if it.get("action") in ("given", "started"):
                if it.get("id") in ids | new_ids:
                    repeated.append(it.get("id"))
                new_ids.add(it.get("id"))
            elif it.get("ref") not in ids:  # an update names an administration from an earlier segment
                bad_refs.append((r["segment"], it.get("action"), it.get("ref")))
        ids |= new_ids
    checks.check(not repeated and not bad_refs, f"every new medication administration has its own id ({len(ids)}),"
                 " and every update names an earlier one"
                 + (f" (repeated ids: {repeated}; bad refs: {bad_refs[:5]})" if repeated or bad_refs else ""))
    admin_ids = [a.get("id") for a in administrations] if isinstance(administrations, list) else None
    checks.check(admin_ids is not None and set(admin_ids) == ids and len(admin_ids) == len(ids),
                 f"{ADMINISTRATIONS}.json has each administration once"
                 + ("" if admin_ids is not None else " (missing or not a list)"))
    extractions[ADMINISTRATIONS] = administrations if isinstance(administrations, list) else []
    aggregate = read_json(directory / f"{AGGREGATE_DEMOGRAPHICS}.json")
    checks.check(isinstance(aggregate, list), f"{AGGREGATE_DEMOGRAPHICS}.json is a list"
                 + ("" if aggregate is not None else " (missing)"))
    extractions[AGGREGATE_DEMOGRAPHICS] = aggregate if isinstance(aggregate, list) else []
    moi = read_json(directory / f"{AGGREGATE_MECHANISM}.json")
    checks.check(isinstance(moi, dict), f"{AGGREGATE_MECHANISM}.json is an object"
                 + ("" if moi is not None else " (missing)"))
    extractions[AGGREGATE_MECHANISM] = moi if isinstance(moi, dict) else {}
    hist = read_json(directory / f"{AGGREGATE_HISTORY}.json")
    checks.check(isinstance(hist, list), f"{AGGREGATE_HISTORY}.json is a list"
                 + ("" if hist is not None else " (missing)"))
    extractions[AGGREGATE_HISTORY] = hist if isinstance(hist, list) else []

    # --- progress.json: the last segment taken in ---
    final = segments[-1]
    progress = read_json(directory / "progress.json")
    checks.check(progress == {"segment": final["segment_id"], "start": final["start"], "end": final["end"]},
                 f"progress.json names the last segment ({final['segment_id']}); got {progress}")

    # --- the model's answers, against the ground truth (a report, never a failure) ---
    result = score(extractions, truth_dir, categories)

    # --- the service's own count of model replies it couldn't parse ---
    service = service_counts(log_file, session_id)
    if service:
        log.info(f"service log: extracted {service['segments']} segments, {service['unparseable_replies']} unparseable"
                 f" model replies, {service['validation_errors']} validation errors (invalid items, quotes not found)")
    write_metrics(directory, result, service)


def parse_categories(text: str) -> tuple[str, ...]:
    """--categories: comma-separated category names, each one of CATEGORIES, kept in CATEGORIES' order."""
    names = {c.strip() for c in text.split(",") if c.strip()}
    unknown = sorted(names - set(CATEGORIES))
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"unknown categories: {', '.join(unknown) or '(none given)'}"
                                         f" (known: {', '.join(CATEGORIES)})")
    return tuple(c for c in CATEGORIES if c in names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--segments-file", type=Path, default=SEGMENTS,
                        help=f"transcript segments to feed, ASR segments.json format (default: {SEGMENTS})")
    parser.add_argument("--interval", type=float, default=5.0,
                        help="seconds between writing one segment and the next (default: 5)")
    parser.add_argument("--ground-truth", type=Path, default=GROUND_TRUTH,
                        help=f"ground truth to score against, one <category>.json of records each (default: {GROUND_TRUTH})")
    parser.add_argument("--score", type=Path, metavar="SESSION_DIR",
                        help="only score the extractions (SESSION_DIR/extractions/<category>.json) against the ground truth, "
                             "writing SESSION_DIR/extractions/metrics.json; the service isn't contacted")
    parser.add_argument("--categories", type=parse_categories, default=CATEGORIES, metavar="LIST",
                        help="comma-separated categories for the service to extract and to score, e.g. medications "
                             f"(default: all: {','.join(CATEGORIES)})")
    harness.add_common_args(parser, service="llm_extraction_service", log_name="llm_extraction", timeout=1800.0, ffmpeg=False)
    args = parser.parse_args()
    harness.setup_log("llm_extraction_service", args)

    if args.score is not None:
        directory = args.score / "extractions"
        harness.require_file(directory / "progress.json")
        result = score(load_extractions(directory), args.ground_truth, args.categories)
        write_metrics(directory, result, service_counts(args.log_file, args.score.name))
        return

    segments = load_segments(harness.require_file(args.segments_file))
    subset = set(args.categories) != set(CATEGORIES)
    dry_run = (f"write {len(segments)} segments from {args.segments_file} into "
               f"<session>/transcript/segments.json, {args.interval:g}s apart"
               + (f", extracting only {', '.join(args.categories)}" if subset else ""))
    verify_fn = functools.partial(verify, segments=segments, log_file=args.log_file, truth_dir=args.ground_truth,
                                  categories=args.categories)
    harness.run("llm_extraction_service", args, segments_feed(segments, args.interval), dry_run, verify_fn,
                "transcript/segments.json", "extractions/extractions",
                session_info={"extraction_categories": list(args.categories)} if subset else None)


if __name__ == "__main__":
    main()
