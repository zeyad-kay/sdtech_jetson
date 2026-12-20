"""dashboard.epcr: demographics come from aggregate_demographics.json when the extraction service
wrote one (the value most statements give, with their agreement), else the latest statement; a
relative's medical history is grouped as family history."""
from dashboard import epcr

PROGRESS = {"segment": 3, "start": 20.0, "end": 30.0}


def statement(segment: int, entity: str, value, unit=None) -> dict:
    it = {"entity": entity, "value": value, "quotes": [{"text": f"said {value}", "time": float(segment)}]}
    return {"segment": segment, "extractions": [{**it, "unit": unit} if unit else it]}


def test_demographics_come_from_the_aggregate() -> None:
    aggregate = [{"entity": "age", "value": 44, "unit": "years", "support": 2, "total": 3, "agreement": 0.67,
                  "segments": [1, 2], "quotes": [{"text": "I'm 44", "time": 5.0}, {"text": "44", "time": 9.0}],
                  "alternatives": [{"value": 45, "unit": "years", "support": 1, "segments": [3]}]}]
    records = [statement(1, "age", 44, "years"), statement(2, "age", 44, "years"), statement(3, "age", 45, "years")]
    epcr_ = epcr.build({"progress": PROGRESS, "demographics": records, "aggregate_demographics": aggregate})
    assert epcr_ is not None
    [age] = epcr_["demographics"]
    assert age["value"] == "44 years" and (age["support"], age["total"]) == (2, 3)
    assert age["alternatives"] == [{"value": "45 years", "unit": "years", "support": 1, "segments": [3]}]
    assert age["quotes"] == ["I'm 44", "44"] and age["time"] == 5.0


def test_without_the_aggregate_the_latest_statement_of_each_is_kept() -> None:
    records = [statement(1, "sex", "male"), statement(2, "age", 44, "years"), statement(3, "age", 45, "years")]
    epcr_ = epcr.build({"progress": PROGRESS, "demographics": records})
    assert epcr_ is not None
    assert {d["entity"]: d["value"] for d in epcr_["demographics"]} == {"sex": "male", "age": "45 years"}


def test_a_relatives_history_is_grouped_as_family_history() -> None:
    def history(entity: str, value: str, member=None) -> dict:
        it = {"entity": entity, "value": value, "quotes": [{"text": value, "time": 1.0}]}
        return {**it, "member": member} if member else it
    records = [{"segment": 1, "extractions": [history("baseline_condition", "diabetes", "patient"),
                                              history("baseline_condition", "heart attack at 50", "father"),
                                              history("allergy", "penicillin")]}]
    epcr_ = epcr.build({"progress": PROGRESS, "medical_history": records})
    assert epcr_ is not None
    assert [(h["kind"], h["note"]) for h in epcr_["medical_history"]] == [
        ("Baseline conditions", "diabetes"), ("Family history", "Father: heart attack at 50"), ("Allergies", "penicillin")]


def test_the_latest_mechanism_of_injury_is_kept_with_its_cause_and_details() -> None:
    def moi(segment: int, details: str) -> dict:
        return {"segment": segment, "extractions": [{"entity": "blunt", "cause": "fall", "details": details,
                                                     "quotes": [{"text": "fell", "time": float(segment)}]}]}
    epcr_ = epcr.build({"progress": PROGRESS, "mechanism_of_injury": [moi(1, "from a ladder"),
                                                                       moi(2, "from a ladder of about 3 m")]})
    assert epcr_ is not None
    [m] = epcr_["mechanism_of_injury"]
    assert (m["entity"], m["cause"], m["details"]) == ("blunt", "fall", "from a ladder of about 3 m")


def test_the_mechanism_comes_from_the_aggregate_when_there_is_one() -> None:
    aggregate = {"entity": "blunt", "cause": "fall", "details": "from a ladder", "support": 2, "total": 3,
                 "agreement": 0.67, "segments": [1, 3], "quotes": [{"text": "he fell", "time": 4.0}], "alternatives": []}
    records = [{"segment": 3, "extractions": [{"entity": "blunt", "cause": "assault",
                                               "quotes": [{"text": "punched", "time": 9.0}]}]}]
    epcr_ = epcr.build({"progress": PROGRESS, "mechanism_of_injury": records, "aggregate_mechanism_of_injury": aggregate})
    assert epcr_ is not None
    [m] = epcr_["mechanism_of_injury"]
    assert (m["cause"], m["details"], m["quotes"], m["time"]) == ("fall", "from a ladder", ["he fell"], 4.0)
    empty = epcr.build({"progress": PROGRESS, "mechanism_of_injury": records, "aggregate_mechanism_of_injury": {}})
    assert empty is not None and empty["mechanism_of_injury"][0]["cause"] == "assault"


def test_the_history_comes_from_the_aggregate_when_there_is_one() -> None:
    records = [{"segment": 2, "extractions": [{"entity": "baseline_condition", "value": "diabetes",
                                               "quotes": [{"text": "diabetic", "time": 5.0}]}]},
               {"segment": 6, "extractions": [{"entity": "baseline_condition", "value": "type 2 diabetes",
                                               "quotes": [{"text": "type 2", "time": 30.0}]}]}]
    aggregate = [{"entity": "baseline_condition", "member": "patient", "value": "type 2 diabetes", "support": 2,
                  "segments": [2, 6], "quotes": [{"text": "diabetic", "time": 5.0}, {"text": "type 2", "time": 30.0}]}]
    epcr_ = epcr.build({"progress": PROGRESS, "medical_history": records, "aggregate_medical_history": aggregate})
    assert epcr_ is not None
    [h] = epcr_["medical_history"]
    assert (h["value"], h["quotes"], h["time"], h["kind"]) == ("type 2 diabetes", ["diabetic", "type 2"], 5.0, "Baseline conditions")
    without = epcr.build({"progress": PROGRESS, "medical_history": records})
    assert without is not None and [h["value"] for h in without["medical_history"]] == ["diabetes", "type 2 diabetes"]


def test_a_medication_gets_the_quotes_of_all_its_events() -> None:
    admin = {"id": "norepinephrine-1", "type": "infusion", "entity": "norepinephrine", "rate": 8, "status": "running",
             "events": [{"segment": 1, "action": "started", "time": 10.0, "rate": 5,
                         "quotes": [{"text": "start the norad at 5", "time": 10.0}]},
                        {"segment": 2, "action": "rate_changed", "time": 22.0, "rate": 8,
                         "quotes": [{"text": "up to 8", "time": 22.0}]}]}
    epcr_ = epcr.build({"progress": PROGRESS, "medication_administrations": [admin]})
    assert epcr_ is not None
    [med] = epcr_["medications"]
    assert med["quotes"] == ["start the norad at 5", "up to 8"] and med["times"] == [10.0, 22.0]
    assert med["start_time"] == 10.0 and [r["rate"] for r in med["rate_changes"]] == ["5", "8"]
