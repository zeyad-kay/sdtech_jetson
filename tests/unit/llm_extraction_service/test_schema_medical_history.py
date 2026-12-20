"""schema.merge_medical_history: the medical history as a whole, each item once."""

from llm_extraction_service import schema


def record(segment: int, *items: dict) -> dict:
    return {"segment": segment, "extractions": list(items)}


def item(entity: str, value: str, member: str | None = None, quote: str = "q", time: float = 0.0) -> dict:
    return {"entity": entity, "value": value, **({"member": member} if member else {}),
            "quotes": [{"text": quote, "time": time}]}


def test_a_restatement_joins_its_item_with_the_fullest_value() -> None:
    merged = schema.merge_medical_history([
        record(1, item("medication", "takes metformin", quote="metformin", time=1.0)),
        record(4, item("medication", "metformin 500 mg twice daily", quote="500 twice a day", time=9.0)),
        record(6, item("medication", "metformin", quote="on metformin", time=20.0))])
    assert merged == [{"entity": "medication", "member": "patient", "value": "metformin 500 mg twice daily",
                       "support": 3, "segments": [1, 4, 6],
                       "quotes": [{"text": "metformin", "time": 1.0}, {"text": "500 twice a day", "time": 9.0},
                                  {"text": "on metformin", "time": 20.0}]}]


def test_items_are_the_same_only_when_one_names_all_the_other_does() -> None:
    merged = schema.merge_medical_history([
        record(1, item("baseline_condition", "type 1 diabetes"), item("baseline_condition", "diabetes")),
        record(2, item("baseline_condition", "type 2 diabetes"),
               item("medication", "takes lisinopril, may have missed this morning's dose"),
               item("medication", "takes atorvastatin, may have missed this morning's dose"))])
    # "diabetes" joins the first diabetes it names; the two drugs share only their circumstances.
    assert [(m["value"], m["segments"]) for m in merged] == [
        ("type 1 diabetes", [1]), ("type 2 diabetes", [2]),
        ("takes lisinopril, may have missed this morning's dose", [2]),
        ("takes atorvastatin, may have missed this morning's dose", [2])]


def test_kind_and_member_keep_items_apart() -> None:
    merged = schema.merge_medical_history([
        record(1, item("baseline_condition", "diabetes"), item("baseline_condition", "diabetes", member="father")),
        record(2, item("allergy", "allergic to penicillin"), item("medication", "penicillin"))])
    assert [(m["entity"], m["member"], m["value"]) for m in merged] == [
        ("baseline_condition", "patient", "diabetes"), ("baseline_condition", "father", "diabetes"),
        ("allergy", "patient", "allergic to penicillin"), ("medication", "patient", "penicillin")]


def test_stop_words_and_endings_do_not_tell_items_apart() -> None:
    merged = schema.merge_medical_history([
        record(1, item("allergy", "penicillin allergy")), record(3, item("allergy", "allergic to penicillin")),
        record(5, item("baseline_condition", "history of seizures")), record(6, item("baseline_condition", "seizure"))])
    assert [(m["value"], m["segments"]) for m in merged] == [
        ("allergic to penicillin", [1, 3]), ("seizure", [5, 6])]


def test_no_history_is_an_empty_list() -> None:
    assert schema.merge_medical_history([]) == []
    assert schema.merge_medical_history([record(1)]) == []
