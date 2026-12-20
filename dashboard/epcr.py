"""Builds the one ePCR the page draws from a session's extractions, as the sync agent pushes them:
{<file stem>: its JSON} of the session's extractions/ directory.

The extraction service writes extractions/<category>.json, each a log of per-segment records
[{"segment", "extractions": [...]}], with every quote a {"text", "time"} object, and
extractions/medication_administrations.json, each medication administration's current state,
and extractions/aggregate_demographics.json, each demographic's value by majority of its
statements (see llm_extraction_service/schema.py). This reads them into the shape the page expects:

    {"medications": [...], "interventions": [...], "vital_signs": [...], "demographics": [...],
     "mechanism_of_injury": [...], "medical_history": [...], "patient_condition": [...]}

Quotes become their text, and an item gets "time" (its earliest quote, seconds from the start)
and "times" (all of its quotes'). Demographics come from aggregate_demographics.json, each with
"support", "total", "agreement" and "alternatives" (the other values stated, as text); without
that file, the latest statement of each. The mechanism of injury comes from
aggregate_mechanism_of_injury.json (the cause most segments give, with the latest details), or
without it its latest item. The medical history comes from aggregate_medical_history.json, each
item once however often it was stated, or without it every item of every segment. A medication is drawn from its administration: an
infusion runs from when it was started to when it was stopped, or to the last segment taken in
while it is still running, with a rate change at each new rate.
"""

from typing import Any

CATEGORIES = ("medications", "interventions", "vital_signs", "mechanism_of_injury",
              "demographics", "medical_history", "patient_condition")
HISTORY_KINDS: dict[str | None, str] = {"baseline_condition": "Baseline conditions", "prior_symptom": "Prior symptoms",
                                        "surgery": "Surgeries", "medication": "Medications",
                                        "allergy": "Allergies", "substance_use": "Substance use",
                                        "condition": "Baseline conditions"}  # sessions from before the rename
FAMILY_HISTORY = "Family history"  # the group of a relative's history (member other than the patient)
CONDITION_KINDS: dict[str | None, str] = {"symptom": "Symptom"}


def _quotes(item: dict) -> tuple[list[str], list[float]]:
    """An item's quote texts, and their times, sorted."""
    texts: list[str] = []
    times: list[float] = []
    for q in item.get("quotes") or []:
        text = q.get("text") if isinstance(q, dict) else q
        if isinstance(text, str) and text.strip():
            texts.append(text)
        t = q.get("time") if isinstance(q, dict) else None
        if isinstance(t, (int, float)):
            times.append(float(t))
    return texts, sorted(times)


def _timed(item: dict) -> dict:
    """The item with its quotes as text, and "time" and "times" from them."""
    texts, times = _quotes(item)
    return {**item, "quotes": texts, "times": times, "time": times[0] if times else None}


def _items(records: Any) -> list[dict]:
    """Every item of a category's records, in order, timed."""
    if not isinstance(records, list):
        return []
    return [_timed(it) for r in records if isinstance(r, dict)
            for it in r.get("extractions") or [] if isinstance(it, dict)]


def _number(v: Any) -> str:
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def _with_unit(value: Any, unit: Any) -> str:
    if value is None:
        return ""
    unit = (unit or "").strip()
    sep = "" if unit in ("%", "°C", "°F") else " "
    return _number(value) + (sep + unit if unit else "")


def _vital_value(v: dict) -> str:
    """A reading as the page shows it: "146/101", "9 (E2 V3 M4)", "37.2 °C"."""
    if v.get("entity") == "blood_pressure":
        if v.get("systolic") is None or v.get("diastolic") is None:
            return ""
        return f"{_number(v['systolic'])}/{_number(v['diastolic'])}" + (f" {v['unit']}" if v.get("unit") else "")
    if v.get("entity") == "gcs":
        parts = [v.get("eye"), v.get("verbal"), v.get("motor")]
        detail = f" (E{parts[0]} V{parts[1]} M{parts[2]})" if None not in parts else ""
        return _number(v.get("value")) + detail if v.get("value") is not None else ""
    return _with_unit(v.get("value"), v.get("unit"))


def _medications(administrations: Any, now: float | None) -> list[dict]:
    """Each administration as the page draws it: a bolus at the time it was given, an infusion
    from its start to its stop (or to now, while running), with its rates over time."""
    meds = []
    for a in administrations if isinstance(administrations, list) else []:
        if not isinstance(a, dict):
            continue
        events = [e for e in a.get("events") or [] if isinstance(e, dict)]
        start = next((e.get("time") for e in events if e.get("time") is not None), None)
        # Each event (action) has its own quotes; sessions from before that have them on the administration.
        texts, times = _quotes({"quotes": [q for e in events for q in e.get("quotes") or []] or a.get("quotes")})
        infusion = a.get("type") == "infusion"
        stopped = next((e.get("time") for e in events if e.get("action") == "stopped"), None)
        end = stopped if stopped is not None else (now if infusion and a.get("status") == "running" else None)
        meds.append({
            "id": a.get("id"), "entity": a.get("entity"),
            "type": "continuous" if infusion else "single", "status": a.get("status"),
            "dose": _number(a["dose"]) if a.get("dose") is not None else "", "dose_unit": a.get("dose_unit") or "",
            "route": a.get("route") or "", "rate_unit": a.get("rate_unit") or "",
            "rate_changes": [{"time": e.get("time"), "rate": _number(e["rate"])}
                             for e in events if e.get("rate") is not None and e.get("time") is not None],
            "start_time": start if start is not None else (times[0] if times else None),
            "end_time": end if infusion else None,
            "quotes": texts, "times": times, **(a.get("codes") or {}),
        })
    return sorted(meds, key=lambda m: m["start_time"] if m["start_time"] is not None else 1e12)


def _history_item(h: dict) -> dict:
    """A medical history item as the page shows it: grouped by its kind, or under family history
    when it is a relative's, whose note names the relative ("Father: heart attack at 50")."""
    note = h.get("value") or (h["quotes"] or [""])[0]
    member = h.get("member") or "patient"
    if member != "patient":
        return {**h, "note": f"{member.replace('_', ' ').capitalize()}: {note}", "kind": FAMILY_HISTORY}
    return {**h, "note": note, "kind": HISTORY_KINDS.get(h.get("entity"), h.get("entity"))}


def _demographic_value(d: dict) -> Any:
    return d.get("value") if d.get("entity") == "sex" else _with_unit(d.get("value"), d.get("unit"))


def _demographics(aggregate: Any, records: Any) -> list[dict]:
    """Each demographic as the page shows it: from aggregate_demographics.json (the value most
    statements give, with their agreement and the other values), or, without it, the latest
    statement of each."""
    if isinstance(aggregate, list):
        return [{**_timed(d), "value": _demographic_value(d),
                 "alternatives": [{**a, "value": _demographic_value({**a, "entity": d.get("entity")})}
                                  for a in d.get("alternatives") or [] if isinstance(a, dict)]}
                for d in aggregate if isinstance(d, dict)]
    latest: dict[Any, dict] = {}
    for d in _items(records):
        latest[d.get("entity")] = {**d, "value": _demographic_value(d)}
    return list(latest.values())


def build(extractions: Any) -> dict | None:
    """The session's ePCR from its extractions ({<file stem>: its JSON}, e.g. {"vital_signs": [...]}),
    or None until the extraction service has taken in a segment (progress.json)."""
    if not isinstance(extractions, dict):
        return None
    progress = extractions.get("progress")
    if not isinstance(progress, dict):
        return None
    now = progress.get("end") if isinstance(progress.get("end"), (int, float)) else None
    raw = {c: extractions.get(c) for c in CATEGORIES}

    vitals: list[dict] = []
    for v in _items(raw["vital_signs"]):
        vitals.append({**v, "value": _vital_value(v)})

    demographics = _demographics(extractions.get("aggregate_demographics"), raw["demographics"])

    # The mechanism as a whole (aggregate_mechanism_of_injury.json: the cause most segments give,
    # the latest details); without it, the latest item, whose description is the fullest.
    aggregate = extractions.get("aggregate_mechanism_of_injury")
    mechanism = ([_timed(aggregate)] if isinstance(aggregate, dict) and aggregate
                 else _items(raw["mechanism_of_injury"])[-1:])

    # The history with each item once (aggregate_medical_history.json); without it, every item.
    aggregate_history = extractions.get("aggregate_medical_history")
    history = [_history_item(h) for h in ([_timed(h) for h in aggregate_history if isinstance(h, dict)]
                                          if isinstance(aggregate_history, list)
                                          else _items(raw["medical_history"]))]

    condition = [{**c, "kind": CONDITION_KINDS.get(c.get("entity"), c.get("entity"))}
                 for c in _items(raw["patient_condition"])]

    interventions = _items(raw["interventions"])

    return {
        "medications": _medications(extractions.get("medication_administrations"), now),
        "interventions": interventions,
        "vital_signs": vitals,
        "demographics": demographics,
        "mechanism_of_injury": mechanism,
        "medical_history": history,
        "patient_condition": condition,
    }

